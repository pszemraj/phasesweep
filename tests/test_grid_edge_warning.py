"""Selection advisories: a winner no trial ran beyond, and a cheaper configuration within noise."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Metric, Phase, Repeats
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Sampler,
    SearchParam,
)
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.paths import _generation_winner_path, _last_successful_generation_path
from phasesweep.engine.read import read_result, read_winners
from phasesweep.engine.repeats import ranked_group, repeat_axis
from phasesweep.engine.selection import (
    _cost_advisory,
    _inherited_advisory,
    _rank_groups,
    select_winner,
)
from phasesweep.engine.state import (
    TRIAL_OUTCOME_ATTR,
    Winner,
)
from phasesweep.evidence.models import JsonEnvelopeExtractor
from phasesweep.formats import RESULT_SNAPSHOT_SCHEMA_VERSION
from phasesweep.mcp.redaction import winners_payload
from phasesweep.mcp.snapshots import (
    INHERITED_ADVISORY_NOTE,
    RunResultSnapshot,
    capture_result_snapshot,
)
from phasesweep.runtime.json import JsonValue, json_object, json_text
from tests.conftest import (
    add_synthetic_trial,
    bounded_metric,
    invoke_cli,
    make_experiment,
    phase_study,
    phase_trials,
    trial_outcome,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id
from tests.plan_helpers import plan_lines, plan_total

Row = tuple[dict[str, JsonValue], float | str]
"""One trial: its params, and its metric or the state ``fail``, ``infeasible`` or ``interrupted``."""

_GROW_GRID = (
    "; add values beyond the bound to search_space and raise n_trials to cover the enlarged grid; "
    "the study keeps its finished trials"
)
_STANDALONE = "with no `inherits` and `p`'s other values set in `fixed_overrides`"
_INHERIT_CHOICES = f"; add a phase over values beyond the bound, {_STANDALONE}"


def _edge_warnings(
    caplog: pytest.LogCaptureFixture,
    search_space: dict[str, SearchParam],
    rows: list[Row],
    *,
    sampler_type: str = "random",
    repeats: Repeats | None = None,
    persistent: bool = True,
) -> list[str]:
    """Select a winner over ``rows`` in phase ``p`` and return its untried-beyond warnings."""
    phase = Phase(
        name="p",
        n_trials=len(rows),
        sampler=Sampler.model_validate({"type": sampler_type, "seed": 0}),
        search_space=search_space,
        repeats=repeats,
        allow_partial_grid=sampler_type == "grid" and repeats is None,
    )
    # An "infeasible" row measures 9.0, outside this bound.
    experiment = make_experiment(
        phases=[phase], storage="auto" if persistent else None, metric=bounded_metric(max=8.0)
    )
    study = optuna.create_study(direction="minimize")
    for number, (params, outcome) in enumerate(rows):
        distributions = {
            name: optuna.distributions.CategoricalDistribution([value])
            for name, value in params.items()
        }
        if isinstance(outcome, float) or outcome == "infeasible":
            value = outcome if isinstance(outcome, float) else 9.0
            add_synthetic_trial(
                study,
                value=value,
                params=params,
                distributions=distributions,
                allocated=True,
                generation_id="generation-a",
                trial_dir=f"/runs/p/trial_{number:05d}__attempt-{number}",
            )
            continue
        failure = {TRIAL_OUTCOME_ATTR: trial_outcome(number + 1, "interrupted")}
        add_synthetic_trial(
            study,
            state=optuna.trial.TrialState.FAIL,
            params=params,
            distributions=distributions,
            user_attrs=failure if outcome == "interrupted" else {},
        )
    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        select_winner(study, experiment, phase_name="p")
    return [record.getMessage() for record in caplog.records if "no trial ran" in record.message]


def test_an_edge_at_zero_says_it_may_be_the_lowest_valid_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A winner at a lower bound of 0 may sit at the parameter's own limit, which only the operator knows."""
    param = CategoricalParam(type="categorical", choices=[0, 1, 2])
    rows: list[Row] = [({"x": x}, 0.1 if x == 0 else 0.5) for x in (0, 1, 2)]
    (warning,) = _edge_warnings(caplog, {"x": param}, rows, sampler_type="grid", persistent=True)
    assert "(tried 0..2, at the configured lower bound; ignore if no value below 0 is valid)" in (
        warning
    )


@pytest.mark.parametrize(
    ("choices", "sampler_type", "persistent", "remedy"),
    [
        ([1, 2.5, 3], "grid", True, _INHERIT_CHOICES),
        (
            [1, 2, 3],
            "grid",
            False,
            "; extend search_space beyond the bound and raise n_trials to the new grid size "
            "and rerun; storage: null keeps no completed trials between runs",
        ),
        (
            [1, 2, 3],
            "tpe",
            False,
            "; extend search_space beyond the bound and rerun; "
            "storage: null keeps no completed trials between runs",
        ),
    ],
)
def test_edge_remedy_can_extend_the_axis_under_the_configured_storage(
    caplog: pytest.LogCaptureFixture,
    choices: list[int | float],
    sampler_type: str,
    persistent: bool,
    remedy: str,
) -> None:
    """Mixed numeric grid choices need a new persistent phase; volatile studies start over."""
    param = CategoricalParam(type="categorical", choices=choices)
    rows: list[Row] = [({"x": x}, 0.1 if x == 1 else 0.5) for x in choices]
    assert _edge_warnings(
        caplog, {"x": param}, rows, sampler_type=sampler_type, persistent=persistent
    ) == [
        f"[p] no trial ran below the winner's x=1 (tried 1..3, at the configured lower bound){remedy}"
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("winner_changes", "child_fixes_x"),
    [(False, False), (True, False), (True, True)],
    ids=["replay", "changed-winner", "shadowed-winner"],
)
def test_grown_parent_keeps_trials_and_checks_the_winner_before_child_work(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, winner_changes: bool, child_fixes_x: bool
) -> None:
    """A top-up replays dependents whose actual inherited values match the study."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, required=True)
        args, _ = parser.parse_known_args()
        print(f"x={{-args.x if args.x < 4 or {winner_changes!r} else 0}}")
        """,
    )
    parent = Phase(
        name="parent",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=3)},
    )
    child = Phase(
        name="child",
        inherits=["parent"],
        n_trials=1,
        gpu_policy="none",
        fixed_overrides={"x": 1} if child_fixes_x else {},
    )
    grandchild = Phase(name="grandchild", inherits=["child"], n_trials=1, gpu_policy="none")
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[parent, child, grandchild]
    )
    first = run_experiment(experiment)
    assert first["parent"].params == {"x": 3}
    published = published_generation_id(experiment)
    assert published is not None
    pointer = _last_successful_generation_path(experiment)
    before = pointer.read_bytes()
    parent_trials = phase_trials(experiment, parent.name)
    child_trials = phase_trials(experiment, child.name)
    grandchild_trials = phase_trials(experiment, grandchild.name)
    child_study = phase_study(experiment, child.name).study_name
    grandchild_study = phase_study(experiment, grandchild.name).study_name
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = invoke_cli(["show-winners", str(config)])
    assert "add values beyond the bound to search_space and raise n_trials" in " ".join(
        shown.output.split()
    )

    grown = parent.model_copy(
        update={"n_trials": 4, "search_space": {"x": IntParam(type="int", low=1, high=4)}}
    )
    edited = experiment.model_copy(update={"phases": [grown, child, grandchild]})
    with caplog.at_level(logging.INFO, logger="phasesweep.report"):
        run_experiment(edited, dry_run=True)
    # A dependent with recorded studies has no launch count until its inherited values are known.
    for phase in (child, grandchild):
        awaits = any(
            f"{phase.name}  warning: study and launch count depend on the inherited values" in line
            for line in plan_lines(caplog)
        )
        assert awaits is not child_fixes_x
    assert (
        "would launch 1 trial across 1 phase (2 other phases replay)"
        if child_fixes_x
        else "would launch 1 trial across 1 phase. Launch counts are unresolved for 2 phases"
    ) == plan_total(caplog)
    assert pointer.read_bytes() == before
    assert phase_trials(edited, parent.name) == parent_trials

    changed_inherited_value = winner_changes and not child_fixes_x
    current = run_experiment(edited)
    assert current[parent.name].params == {"x": 4 if winner_changes else 3}
    assert published_generation_id(edited) != published
    if changed_inherited_value:
        # The dependents ran again under the new value, beside the studies they had.
        assert current[child.name].source != first[child.name].source
        assert current[grandchild.name].effective_overrides == {"x": 4}
        storage = _resolve_storage(experiment.resolved_storage)
        for name, trials in ((child_study, child_trials), (grandchild_study, grandchild_trials)):
            earlier = optuna.load_study(study_name=name, storage=storage)
            assert earlier.get_trials(deepcopy=False) == trials
    else:
        assert current[child.name].source == first[child.name].source
        assert current[grandchild.name].source == first[grandchild.name].source
        assert current[grandchild.name].effective_overrides == {"x": 1 if child_fixes_x else 3}
        assert phase_trials(edited, child.name) == child_trials
        assert phase_trials(edited, grandchild.name) == grandchild_trials
        if child_fixes_x:
            skipped = run_experiment(edited, from_phase=grandchild.name)
            assert skipped[child.name].source == first[child.name].source

    topped_up = phase_trials(edited, parent.name)
    assert topped_up[:-1] == parent_trials
    assert topped_up[-1].params == {"x": 4}


@pytest.mark.parametrize(
    ("beyond", "silenced"),
    [("fail", True), ("infeasible", True), ("interrupted", False)],
)
def test_a_finished_trial_beyond_the_winner_counts_as_tried(
    caplog: pytest.LogCaptureFixture, beyond: str, silenced: bool
) -> None:
    """A diverged run above the best value is a worse value on that side; an interrupted one tried nothing."""
    param = FloatParam(type="float", low=1e-4, high=1e-1, log=True)
    rows: list[Row] = [
        ({"lr": 0.001}, 0.9),
        ({"lr": 0.002}, 0.7),
        ({"lr": 0.004}, 0.5),
        ({"lr": 0.008}, beyond),
    ]
    warnings = _edge_warnings(caplog, {"lr": param}, rows)
    assert warnings == (
        []
        if silenced
        else [
            "[p] no trial ran above the winner's lr=0.004 (tried 0.001..0.004, configured range "
            "extends to 0.1)"
        ]
    )


@pytest.mark.integration
def test_edge_advisory_is_recomputed_at_read_over_the_trials_selection_saw(
    tmp_path: Path,
) -> None:
    """show-winners and the MCP snapshot carry the edge warning, which nothing stores.

    It is judged over the finished trials the phase held at selection, so a trial a later run
    adds below the winner does not enter it, and a config that no longer matches the producing
    one leaves it unavailable.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--x', type=int)
        args, _ = parser.parse_known_args()
        print(f'x={args.x}')
    """,
    )
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[2, 3, 4])},
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    winner = run_experiment(experiment)["p"]
    expected = f"no trial ran below the winner's x=2 (tried 2..4, at the configured lower bound){_GROW_GRID}"
    path = _generation_winner_path(experiment, winner.generation_id, "p")
    assert "no trial ran" not in path.read_text(encoding="utf-8")

    _, views = read_result(experiment)
    assert (views[0].edge_advisory, views[0].edge_advisory_status) == (expected, "available")
    generation = published_generation_id(experiment)
    engine = capture_result_snapshot(
        experiment, generation_id=generation, engine_winners={"p": winner}
    )
    read = capture_result_snapshot(experiment)
    for snapshot in (engine, read):
        assert snapshot["winners"][0]["edge_advisory"] == expected
        assert snapshot["winners"][0]["edge_advisory_status"] == "available"
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = invoke_cli(["show-winners", str(config)])
    payload = yaml.safe_load(shown.output.split("=== p ===", 1)[1])
    assert (payload["edge_advisory"], payload["edge_advisory_status"]) == (expected, "available")

    add_synthetic_trial(
        phase_study(experiment),
        state=optuna.trial.TrialState.FAIL,
        params={"x": 1},
        distributions={"x": optuna.distributions.CategoricalDistribution([1])},
    )
    _, later = read_result(experiment)
    assert (later[0].edge_advisory, later[0].edge_advisory_status) == (expected, "available")

    drifted = experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"goal": "maximize"})}
    )
    _, historical = read_result(drifted)
    assert historical[0].config_matches_current is False
    assert (historical[0].edge_advisory, historical[0].edge_advisory_status) == (
        None,
        "unavailable",
    )


def _grid(key: str, choices: list[JsonValue], **fields: object) -> Phase:
    """Build a CPU grid phase over one key's choices."""
    return Phase.model_validate(
        {
            "name": key,
            "n_trials": len(choices),
            "gpu_policy": "none",
            "sampler": {"type": "grid"},
            "search_space": {key: {"type": "categorical", "choices": choices}},
            **fields,
        }
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("target", "choices", "parents", "fixed", "advises"),
    [
        (3, [1, 5], ["depth"], {}, True),
        (3, [3, 5], ["depth"], {}, True),
        (4, [4, 5], ["depth"], {}, False),
        (3, [1, 5], ["depth"], {"target": 4}, False),
        (3, [1, 5], ["depth", "width"], {}, False),
    ],
    ids=["worse", "equal", "better", "fixed-override", "unrelated-parents"],
)
def test_a_winner_no_better_than_its_inherited_configuration_is_reported(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    target: int,
    choices: list[JsonValue],
    parents: list[str],
    fixed: dict[str, JsonValue],
    advises: bool,
) -> None:
    """The run, show-winners and get_run_results report a child winner that does not beat the parent's measurement of the configuration the child started from; selection is unchanged.

    get_run_results says so without the values even under visible_params: all, because the configuration the child started from is a parent's fixed value or trainer_config's, never a sampled one.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        for name in ("out", "depth", "width", "lr", "target"):
            parser.add_argument(f"--{name}", default="0")
        args, _ = parser.parse_known_args()
        depth, width, lr, target = (float(v) for v in (args.depth, args.width, args.lr, args.target))
        print(f"x={(depth - 2) ** 2 + width ** 2 + abs(lr - target)}")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"python {trainer} {{overrides}}",
        trainer_config={"lr": 3, "target": target},
        phases=[
            _grid("depth", [1, 2]),
            _grid("width", [0, 1]),
            _grid("lr", choices, inherits=parents, fixed_overrides=fixed),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        winners = run_experiment(experiment)
    depth, lr = winners["depth"], winners["lr"]
    # A winner at the inherited lr=3 is the parent's configuration again, which leaves the
    # parent's winner no alternative to name. The child's draw of that cell is the parent's own
    # measurement, taken instead of trained again, so the advisory says the winner is that row.
    fact, keep = (
        (
            f"the winner, objective {lr.metric:g}, is depth winner trial {depth.trial_number}, "
            "taken at lr=3 instead of training it again",
            "",
        )
        if 3 in choices
        else (
            f"winner objective {lr.metric:g}, depth winner trial {depth.trial_number} measured "
            f"{depth.metric:g} at lr=3",
            "; or use `depth`'s measured winner",
        )
    )
    expected = (
        f"no trial beat the configuration it inherited: {fact}; add values "
        "to search_space and raise n_trials to cover the enlarged grid; the study keeps its "
        f"finished trials{keep}"
        if advises
        else None
    )
    logged = [r.getMessage() for r in caplog.records if "no trial beat" in r.getMessage()]
    assert logged == ([] if expected is None else [f"[lr] {expected}"])
    # The run summary repeats the fact, which is the advisory up to its remedies.
    assert lr.advisory_facts == (() if expected is None else (expected.split("; ")[0],))
    _, views = read_result(experiment)
    assert {view.phase: view.inherited_advisory for view in views}["lr"] == expected
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = yaml.safe_load(invoke_cli(["show-winners", str(config)]).output.split("=== lr ===")[1])
    assert shown["inherited_advisory"] == expected
    engine = capture_result_snapshot(
        experiment, generation_id=published_generation_id(experiment), engine_winners=winners
    )
    for captured in (engine, capture_result_snapshot(experiment)):
        snapshot = RunResultSnapshot.model_validate(captured)
        result = winners_payload(
            "t",
            snapshot.status,
            snapshot.winners,
            result_source="frozen_run_snapshot",
            run_id=None,
            visible_params="all",
        )
        phases = result["phases"]
        assert isinstance(phases, list)
        by_phase = {json_object(entry)["phase"]: json_object(entry) for entry in phases}
        assert by_phase["lr"]["inherited_advisory"] == (
            None if expected is None else INHERITED_ADVISORY_NOTE
        )
        assert "lr=3" not in json_text(snapshot.model_dump(mode="json"))


@pytest.mark.integration
def test_a_published_child_is_compared_with_the_parent_it_inherited(tmp_path: Path) -> None:
    """show-winners compares a published child with its own generation's parent, not with a newer parent winner whose child failed."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        import pathlib
        import sys
        parser = argparse.ArgumentParser()
        parser.add_argument("--depth", default="0")
        parser.add_argument("--lr", default="0")
        args, _ = parser.parse_known_args()
        root = pathlib.Path({str(tmp_path)!r})
        if float(args.lr) == 3:
            counter = root / "parent_trials"
            done = int(counter.read_text()) if counter.exists() else 0
            counter.write_text(str(done + 1))
            print(f"x={{[1.0, 0.9, -5.0][done]}}")
        elif (root / "fail_child").exists():
            sys.exit(1)
        else:
            print(f"x={{0.5 if float(args.lr) == 1 else 0.7}}")
        """,
    )
    depth = Phase(
        name="depth",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"depth": IntParam(type="int", low=1, high=1000)},
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"python {trainer} {{overrides}}",
        trainer_config={"lr": 3},
        phases=[depth, _grid("lr", [1, 5], inherits=["depth"])],
    )
    first = run_experiment(experiment)
    assert (first["depth"].metric, first["lr"].metric) == (0.9, 0.5)
    (tmp_path / "fail_child").touch()
    topped_up = experiment.model_copy(
        update={"phases": [depth.model_copy(update={"n_trials": 3}), experiment.phases[1]]}
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(topped_up)

    shown = {phase.name: phase.winner for phase in read_winners(topped_up).phases}
    parent, child = shown["depth"], shown["lr"]
    assert parent is not None and child is not None
    assert parent.metric == -5.0 and child.metric == 0.5
    assert parent.generation_id != child.generation_id
    # The child's own parent measured 0.9 at lr=3, which the child's 0.5 beat.
    assert child.inherited_advisory is None


@pytest.mark.integration
def test_inherited_advice_requires_the_same_recorded_trainer_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A carried parent's measurement from another trainer environment does not judge a child."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import os

        parser = argparse.ArgumentParser()
        parser.add_argument("--lr", type=int)
        args, _ = parser.parse_known_args()
        baseline = 0 if os.environ["TZ"] == "Europe/Berlin" else 10
        print(f"x={baseline if args.lr == 3 else args.lr}")
        """,
    )
    parent = Phase(name="parent", fixed_overrides={"depth": 2}, n_trials=1, gpu_policy="none")
    child = _grid("lr", [1, 2], inherits=["parent"])
    base = make_experiment(
        persistent=tmp_path,
        trial_command=f"python {trainer} {{overrides}}",
        trainer_config={"lr": 3},
        phases=[parent],
        execution=ExecutionContext(inherit_env=["TZ"]),
    )
    monkeypatch.setenv("TZ", "Europe/Berlin")
    assert run_experiment(base)["parent"].metric == 0.0

    experiment = base.model_copy(update={"phases": [parent, child]})
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    winners = run_experiment(experiment, from_phase="lr")
    assert winners["parent"].trainer_env_digest != winners["lr"].trainer_env_digest
    assert winners["lr"].metric == 1.0
    assert winners["lr"].advisory_facts == ()
    view = {item.phase: item for item in read_result(experiment)[1]}["lr"]
    assert view.inherited_advisory is None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("source", "placeholder", "advises"),
    [
        ("trainer_config", "{phase}", False),
        ("trainer_config", "{trial_id}", False),
        ("trainer_config", "{trial_dir}", True),
        ("trainer_config", "{run_name}", True),
        ("trial_command", "{phase}", False),
        ("trial_command", "{trial_id}", False),
        ("trial_command", "{trial_dir}", True),
        ("fixed_overrides", "{trial_dir}", True),
        ("trainer_config_key", "{trial_dir}", True),
    ],
)
def test_inherited_advice_requires_matching_resolved_training_input(
    tmp_path: Path, source: str, placeholder: str, advises: bool
) -> None:
    """A phase name or trial number can change the input; a trial's directory and run name cannot."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--lr", type=int)
        parser.add_argument("--dataset")
        args, _ = parser.parse_known_args()
        print(f"x={0 if args.lr == 3 else args.lr}")
        """,
    )
    fixed: dict[str, JsonValue] = {"dataset": placeholder} if source == "fixed_overrides" else {}
    parent = Phase(name="parent", n_trials=1, gpu_policy="none", fixed_overrides=fixed)
    child = _grid("lr", [1, 2], inherits=["parent"])
    base: dict[str, JsonValue] = {"lr": 3}
    command = f"python {trainer} {{overrides}}"
    if source == "trainer_config":
        base["dataset"] = placeholder
    elif source == "trial_command":
        command += f" --dataset {placeholder}"
    elif source == "trainer_config_key":
        base[placeholder] = "literal mapping key"
    experiment = make_experiment(
        persistent=tmp_path, trial_command=command, trainer_config=base, phases=[parent, child]
    )

    winners = run_experiment(experiment)

    assert winners["parent"].trainer_env_digest == winners["lr"].trainer_env_digest
    assert winners["parent"].metric == 0.0
    assert winners["lr"].metric == 1.0
    assert bool(winners["lr"].advisory_facts) is advises
    view = {item.phase: item for item in read_result(experiment)[1]}["lr"]
    assert bool(view.inherited_advisory) is advises


_CHECKPOINT_10 = {"type": "required_file", "path": "checkpoint-10/model.bin"}
_CONFIG_SAVED = {"type": "required_file", "path": "config.json"}


@pytest.mark.integration
def test_a_dependent_can_follow_the_measured_parent_winner_directly(tmp_path: Path) -> None:
    """Pointing a dependent at the baseline preserves old trials and addresses its new input."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--lr", type=int)
        args = parser.parse_args()
        print(f"x={args.lr}")
        """,
    )
    parent = Phase(name="parent", n_trials=1, gpu_policy="none", fixed_overrides={"lr": 1})
    child = _grid("lr", [2, 3], inherits=["parent"])
    dependent = Phase(name="dependent", n_trials=1, gpu_policy="none", inherits=["lr"])
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"python {trainer} {{overrides}}",
        phases=[parent, child, dependent],
    )
    original = run_experiment(experiment)
    assert original["dependent"].metric == 2.0
    view = {item.phase: item for item in read_result(experiment)[1]}["lr"]
    assert view.inherited_advisory is not None
    assert (
        "use `parent`'s measured winner by pointing dependents' `inherits` at `parent` "
        "instead of `lr` and checking `run --dry-run` for new work" in view.inherited_advisory
    )

    follow = Phase(name="dependent", n_trials=1, gpu_policy="none", inherits=["parent"])
    updated = make_experiment(
        persistent=tmp_path,
        trial_command=experiment.trial_command,
        phases=[parent, follow],
    )
    run_experiment(updated, dry_run=True)
    winners = run_experiment(updated)
    assert winners["dependent"].metric == 1.0
    assert winners["dependent"].study_name != original["dependent"].study_name
    assert winners["parent"].attempt_id == original["parent"].attempt_id
    assert len(phase_trials(experiment, "lr")) == 2
    assert winners["dependent"].completion["finished_trials"] == 1


def _inherited_text(
    child: dict[str, object],
    *,
    parent: dict[str, object] | None = None,
    params: dict[str, JsonValue] | None = None,
) -> str | None:
    """Judge a winner at 0.6 and ``params`` in ``child``, which inherits a parent whose winner measured 0.5 at the child's start; ``parent`` sets the parent phase's other fields."""
    measuring = _grid("lr", [1, 2], **(parent or {}))
    phase = Phase.model_validate(
        {"name": "save", "inherits": ["lr"], "n_trials": 2, "gpu_policy": "none", **child}
    )
    experiment = make_experiment(
        storage="auto",
        trainer_config={"lr": 1, "save_steps": 20, "tag": "a", "resume": True},
        phases=[measuring, phase],
    )
    measured = Winner(
        trial_number=0,
        params={"lr": 1},
        effective_overrides={"lr": 1},
        metric=0.5,
        trainer_env_digest="a" * 64,
    )
    selected = Winner(
        trial_number=0,
        params=params or {},
        effective_overrides={},
        metric=0.6,
        trainer_env_digest=measured.trainer_env_digest,
    )
    advisory = _inherited_advisory(experiment, phase, selected, {"lr": measured})
    return None if advisory is None else advisory.text


def test_a_winner_at_1_is_not_the_boolean_configuration_it_inherited() -> None:
    """A winner trained with the integer 1 where the phase inherited ``true`` is another configuration, so the parent's winner stays on offer; the inherited value itself is that configuration again."""
    child = _save_grid(resume=[True, False])
    other = _inherited_text(child, params={"resume": 1})
    again = _inherited_text(child, params={"resume": True})
    assert other is not None and again is not None
    assert "measured again" not in other and "or use `lr`'s measured winner" in other
    assert "measured again" in again and "or use" not in again


def test_a_parent_at_the_trainers_own_default_is_the_inherited_configuration() -> None:
    """A searched key no config layer sets ran at the trainer's default in the parent, so a winner no better than the parent's is reported with the key named and the parent's winner on offer."""
    text = _inherited_text(_save_grid(warmup=[10, 20]), params={"warmup": 10})
    assert text is not None
    assert "measured 0.5 with warmup left to the trainer's defaults" in text
    assert "measured again" not in text and "or use `lr`'s measured winner" in text


def _save_grid(**space: list[JsonValue]) -> dict[str, object]:
    """Build a grid search space of categorical choices."""
    return {
        "sampler": {"type": "grid"},
        "search_space": {
            key: {"type": "categorical", "choices": choices} for key, choices in space.items()
        },
    }


@pytest.mark.parametrize(
    ("child_gates", "parent_gates", "advises"),
    [
        ([_CHECKPOINT_10], [], False),
        ([_CHECKPOINT_10, _CONFIG_SAVED], [_CONFIG_SAVED, _CHECKPOINT_10], True),
        ([], [], True),
    ],
    ids=["child-gate", "same-gates-reordered", "no-gates"],
)
def test_a_parent_judged_by_other_gates_measured_nothing_for_the_child(
    child_gates: list[dict[str, str]], parent_gates: list[dict[str, str]], advises: bool
) -> None:
    """A parent's winner passed only the parent's gates, so a child that gates its trials differently is not compared with it."""
    text = _inherited_text(
        {**_save_grid(save_steps=[10, 20]), "gates": child_gates}, parent={"gates": parent_gates}
    )
    assert (text is not None) is advises


@pytest.mark.parametrize(
    ("child_devices", "parent_devices", "advises"),
    [
        (
            {"gpu_policy": "single_per_trial"},
            {"gpu_policy": "whole_node", "gpu_ids": [0, 1]},
            False,
        ),
        (
            {"gpu_policy": "whole_node", "gpu_ids": [0]},
            {"gpu_policy": "whole_node", "gpu_ids": [0, 1]},
            False,
        ),
        (
            {"gpu_policy": "whole_node", "gpu_ids": [2, 3]},
            {"gpu_policy": "whole_node", "gpu_ids": [0, 1]},
            True,
        ),
        ({"gpu_policy": "single_per_trial"}, {"gpu_policy": "single_per_trial"}, True),
    ],
    ids=["whole-node-parent", "fewer-devices", "other-devices-same-count", "both-single"],
)
def test_a_parent_trained_on_other_devices_measured_nothing_for_the_child(
    child_devices: dict[str, object], parent_devices: dict[str, object], advises: bool
) -> None:
    """A whole-node trainer spread over two GPUs trains differently from one on a single leased GPU, so only a parent on the child's devices is compared."""
    text = _inherited_text(
        {**_save_grid(save_steps=[10, 20]), **child_devices}, parent=parent_devices
    )
    assert (text is not None) is advises


_STANDALONE_SAVE = "with no `inherits` and `save`'s other values set in `fixed_overrides`"
_MORE_TRIALS = "raise n_trials to search further; the study keeps its finished trials"


@pytest.mark.parametrize(
    ("child", "remedy"),
    [
        (
            _save_grid(save_steps=[10, 20]),
            "add values to search_space and raise n_trials to cover the enlarged grid; "
            "the study keeps its finished trials",
        ),
        (_save_grid(tag=["a", "b"]), f"add a phase over other values, {_STANDALONE_SAVE}"),
        (
            {**_save_grid(save_steps=[10, 20], tag=["a", "b"]), "n_trials": 4},
            "add values of save_steps to search_space and raise n_trials to cover the enlarged "
            "grid; the study keeps its finished trials; or add a phase over other values of tag, "
            f"{_STANDALONE_SAVE}",
        ),
        (
            {**_save_grid(tag=["a", "b", "c"]), "allow_partial_grid": True},
            _MORE_TRIALS,
        ),
        (
            {
                "sampler": {"type": "random", "seed": 0},
                "search_space": {"save_steps": {"type": "int", "low": 10, "high": 30}},
            },
            _MORE_TRIALS,
        ),
    ],
    ids=["growable-grid", "choices-grid", "mixed-grid", "partial-grid", "random"],
)
def test_the_inherited_advisory_names_only_extensions_optuna_accepts(
    child: dict[str, object], remedy: str
) -> None:
    """New choices for a categorical grid axis need a phase of their own, as the edge advisory says, and a partial grid still has cells for more trials."""
    space = json_object(child["search_space"])
    start = " ".join(f"{key}={20 if key == 'save_steps' else 'a'}" for key in space)
    assert _inherited_text(child) == (
        "no trial beat the configuration it inherited: winner objective 0.6, lr winner trial 0 "
        f"measured 0.5 at {start}; {remedy}; or use `lr`'s measured winner"
    )


@pytest.mark.parametrize(
    ("gap", "half_range", "standard_error"),
    [(0.005, 0.02, "0.02"), (0.025, 0.02, None), (0.05, 0.1, "0.072111")],
)
def test_cost_advisory_uses_the_pooled_standard_error_and_keeps_the_winner(
    gap: float, half_range: float, standard_error: str | None
) -> None:
    """The window is the phase's pooled sd over the root of the winner's group size.

    Both groups' spread sets it, as it sets the tie band: variances 0.0008 and 0.0008 pool to
    sd 0.0282843 and a window of 0.02, while a candidate with variance 0.02 widens the pool to
    sd 0.10198 and the window to 0.072111.
    """
    phase = Phase(
        name="epochs",
        n_trials=4,
        repeats=Repeats(key="seed", values=[1, 2]),
        cost_key="epochs",
        sampler=Sampler(type="grid"),
        search_space={"epochs": CategoricalParam(type="categorical", choices=[8, 16])},
    )
    winner = ranked_group([(0, 0.48), (1, 0.52)], {"epochs": 16}, "mean")
    cheaper = ranked_group(
        [(2, 0.5 - half_range + gap), (3, 0.5 + half_range + gap)], {"epochs": 8}, "mean"
    )
    advisory = _cost_advisory(phase, winner, [winner, cheaper], goal="minimize")
    assert winner.params == {"epochs": 16}
    assert winner.aggregate == 0.5
    if standard_error is None:
        assert advisory is None
    else:
        assert advisory.text == (
            "cost advisory: epochs=8 is cheaper than the winner's epochs=16, with a mean within "
            f"one standard error of the winner's (gap {gap:g}, standard error {standard_error}); "
            "the selected winner is unchanged"
        )


@pytest.mark.parametrize("maximize", [False, True])
def test_cost_advisory_breaks_cost_ties_by_objective_then_trial_order(maximize: bool) -> None:
    """Equally cheap alternatives prefer better objectives before their trial numbers."""
    phase = Phase(
        name="epochs",
        n_trials=8,
        repeats=Repeats(key="seed", values=[1, 2]),
        cost_key="epochs",
        sampler=Sampler(type="grid"),
        search_space={
            "epochs": CategoricalParam(type="categorical", choices=[8, 16]),
            "lr": CategoricalParam(type="categorical", choices=[0.1, 0.2, 0.3]),
        },
    )
    winner = ranked_group([(0, 0.48), (1, 0.52)], {"epochs": 16, "lr": 0.1}, "mean")
    sign = -1 if maximize else 1
    groups = [winner]
    for number, lr, gap in [(2, 0.1, 0.015), (4, 0.2, 0.005), (6, 0.3, 0.005)]:
        groups.append(
            ranked_group(
                [(number, 0.48 + sign * gap), (number + 1, 0.52 + sign * gap)],
                {"epochs": 8, "lr": lr},
                "mean",
            )
        )
    advisory = _cost_advisory(phase, winner, groups, goal="maximize" if maximize else "minimize")
    assert advisory is not None
    assert advisory.text.startswith("cost advisory: epochs=8 lr=0.2 is cheaper than")
    assert (
        _cost_advisory(phase.model_copy(update={"cost_key": None}), winner, groups, goal="minimize")
        is None
    )


@pytest.mark.integration
@pytest.mark.parametrize("configured", [False, True])
def test_cost_key_added_after_publication_is_visible_on_reads_and_replay(
    tmp_path: Path, configured: bool
) -> None:
    """Read-time advice uses retained groups without replacing the scientific winner."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--epochs', type=int)
        parser.add_argument('--seed', type=int)
        args, _ = parser.parse_known_args()
        value = (0.48 if args.seed == 1 else 0.52) + (0.005 if args.epochs == 8 else 0)
        print(f'x={value}')
    """,
    )
    phase = Phase(
        name="epochs",
        n_trials=4,
        gpu_policy="none",
        repeats=Repeats(key="seed", values=[1, 2]),
        sampler=Sampler(type="grid", seed=0),
        search_space={"epochs": CategoricalParam(type="categorical", choices=[8, 16])},
        cost_key="epochs" if configured else None,
    )
    original = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    winner = run_experiment(original)["epochs"]
    generation = published_generation_id(original)
    assert generation is not None
    path = _generation_winner_path(original, generation, "epochs")
    saved = path.read_bytes()
    _, initial_views = read_result(original)
    assert initial_views[0].cost_advisory_status == (
        "available" if configured else "not_configured"
    )
    changed = original.model_copy(
        update={"phases": [phase.model_copy(update={"cost_key": "epochs"})]}
    )
    _, views = read_result(changed)
    assert views[0].cost_advisory is not None
    assert "epochs=8" in views[0].cost_advisory
    assert views[0].cost_advisory_status == "available"
    comparisons = views[0].tie_groups
    assert comparisons is not None and len(comparisons) == 1
    assert comparisons[0]["params"] == {"epochs": 8}
    assert comparisons[0]["gap"] == pytest.approx(0.005)
    # Two groups of two seeds pool to df 2, whose two-sided 5% t value is 4.302653.
    assert comparisons[0]["threshold"] == pytest.approx(4.302653 * comparisons[0]["combined_se"])
    drifted = changed.model_copy(
        update={"metric": changed.metric.model_copy(update={"goal": "maximize"})}
    )
    _, historical = read_result(drifted)
    assert historical[0].config_matches_current is False
    assert historical[0].cost_advisory is None
    assert historical[0].cost_advisory_status == "unavailable"
    removed_key = drifted.model_copy(
        update={"phases": [phase.model_copy(update={"cost_key": None})]}
    )
    _, removed_views = read_result(removed_key)
    assert removed_views[0].cost_advisory_status == (
        "unavailable" if configured else "not_configured"
    )
    config_path = tmp_path / "experiment.yaml"
    write_experiment_config(config_path, changed)
    displayed = invoke_cli(["show-winners", str(config_path)])
    shown = yaml.safe_load(displayed.output.split("=== epochs ===", 1)[1])
    assert shown["cost_advisory"].startswith(
        "cost advisory: epochs=8 is cheaper than the winner's epochs=16"
    )
    assert "tie_groups:" in displayed.output
    assert "cost_advisory_status: available" in displayed.output
    replayed = run_experiment(changed)["epochs"]
    assert replayed.params == winner.params and replayed.metric == winner.metric
    snapshot = capture_result_snapshot(
        changed, generation_id=generation, engine_winners={"epochs": replayed}
    )
    assert "epochs=8" in snapshot["winners"][0]["cost_advisory"]
    assert snapshot["schema_version"] == RESULT_SNAPSHOT_SCHEMA_VERSION
    assert snapshot["winners"][0]["tie_groups"][0]["params"] == {"epochs": 8}
    assert snapshot["winners"][0]["cost_advisory_status"] == "available"
    assert path.read_bytes() == saved


@pytest.mark.integration
def test_repeat_advisories_keep_the_selected_population_after_failed_top_up(tmp_path: Path) -> None:
    """A new cheap group in an aborted generation cannot enter a published comparison."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument('--width', type=int)
        parser.add_argument('--seed', type=int)
        args, _ = parser.parse_known_args()
        counter = Path(__file__).with_suffix('.count')
        if counter.exists():
            count = int(counter.read_text())
            counter.write_text(str(count + 1))
            if count >= 3:
                sys.exit('injected failure')
        values = {
            1: (0.515, 0.525, 0.535), 3: (0.50, 0.52, 0.54),
            5: (0.53, 0.55, 0.57),
        }
        print(f'x={values.get(args.width, (0.60, 0.62, 0.64))[args.seed-1]}')
        """,
    )
    phase = Phase(
        name="p1",
        n_trials=6,
        gpu_policy="none",
        repeats=Repeats(key="seed", values=[1, 2, 3]),
        sampler=Sampler(type="random", seed=0),
        search_space={"width": CategoricalParam(type="categorical", choices=[1, 2, 3, 4, 5, 6])},
        cost_key="width",
    )
    original = make_experiment(
        experiment="x8", persistent=tmp_path, trainer=trainer, phases=[phase]
    )
    run_experiment(original)
    generation = published_generation_id(original)
    assert generation is not None
    _, before = read_result(original)
    assert before[0].params == {"width": 3}
    assert before[0].cost_advisory_status == "no_cheaper_configuration"
    trainer.with_suffix(".count").write_text("0", encoding="utf-8")
    extended = original.model_copy(
        update={
            "phases": [phase.model_copy(update={"n_trials": 30, "max_consecutive_failures": 2})]
        }
    )
    with pytest.raises(NoFeasibleTrialError, match="aborted"):
        run_experiment(extended)
    trials = phase_trials(extended, "p1")
    assert [
        trial.params["width"]
        for trial in trials[6:]
        if trial.state == optuna.trial.TrialState.COMPLETE
    ] == [1, 1, 1]
    axis = repeat_axis(phase.repeats, phase.sampler.type)
    assert axis is not None
    live_groups = _rank_groups(trials, extended, axis).groups
    represented = next(group for group in live_groups if dict(group.params) == {"width": 3})
    live_advice = _cost_advisory(phase, represented, live_groups, goal="minimize")
    assert live_advice is not None and "width=1" in live_advice.text
    _, historical = read_result(extended)
    assert historical[0].cost_advisory is None
    assert historical[0].cost_advisory_status == "no_cheaper_configuration"
    assert historical[0].tie_groups == before[0].tie_groups
    snapshot = capture_result_snapshot(extended, generation_id=generation)
    assert snapshot["winners"][0]["cost_advisory"] is None
    assert snapshot["winners"][0]["tie_groups"] == before[0].tie_groups


@pytest.mark.integration
def test_overlap_warning_keeps_threshold_with_groups_and_leaves_the_remedy_to_show_winners(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The pooled threshold stays beside the group's gap, and the evaluation guidance is in show-winners.

    Both groups have sd 0.02 over three seeds, so the band is sd 0.02 on 4 df and the threshold
    2.776445 * 0.02 * sqrt(2/3) = 0.0453392 holds the 0.03 gap.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        from phasesweep.reporting import report_objective
        parser = argparse.ArgumentParser()
        parser.add_argument('--epochs', type=int)
        parser.add_argument('--seed', type=int)
        args, _ = parser.parse_known_args()
        value = (0.50, 0.52, 0.54)[args.seed-1] + (0.03 if args.epochs == 8 else 0)
        report_objective(value, name='x', split='validation', policy='synthetic',
                         checkpoint='test', step=args.epochs)
        """,
    )
    phase = Phase(
        name="epochs",
        n_trials=6,
        gpu_policy="none",
        repeats=Repeats(key="seed", values=[1, 2, 3]),
        sampler=Sampler(type="grid", seed=0),
        search_space={"epochs": CategoricalParam(type="categorical", choices=[8, 16])},
        cost_key="epochs",
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[phase],
        metric=Metric(
            name="x",
            goal="minimize",
            extractor=JsonEnvelopeExtractor(
                type="json_envelope",
                path="r.json",
                objective_name="x",
                split="validation",
                policy="synthetic",
                checkpoint="test",
            ),
        ),
    )
    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        run_experiment(experiment)
    warning = next(
        record.getMessage() for record in caplog.records if "tie: " in record.getMessage()
    )
    assert re.search(
        r"tie: 1 group is within noise of the winner, threshold 0\.0453392 \(sd 0\.02 pooled "
        r"over 2 configurations, df 4\): group \d+ at gap 0\.03$",
        warning,
    )
    assert "report progress=" not in warning
    _, views = read_result(experiment)
    assert views[0].cost_advisory_status == "no_cheaper_configuration"
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    result = invoke_cli(["show-winners", str(config)])
    payload = yaml.safe_load(result.output.split("=== epochs ===", 1)[1])
    assert payload["repeats"]["sd"] == 0.02
    assert payload["tie_groups"][0]["gap"] == 0.03
    assert payload["confound"]["evaluation_point"]["remedy"].startswith(
        "For a phase that searches training length, report progress="
    )
