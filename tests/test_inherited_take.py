"""A child draw that would train its inherited winner's configuration again takes the winner's measurement instead."""

from __future__ import annotations

import csv
import itertools
import json
import logging
import math
import signal
from contextlib import AbstractContextManager
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    ReplayWithoutFeasibleTrialError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase, validate_ledger
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import inspect_status, read_result
from phasesweep.engine.state import ATTEMPT_ID_ATTR, GATES_ATTR, TRIAL_DIR_ATTR
from phasesweep.errors import PhaseSweepError
from phasesweep.mcp.redaction import status_payload
from phasesweep.mcp.snapshots import run_result_snapshot
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    console_script,
    count_launches,
    held_run,
    invoke_cli,
    invoke_cli_boundary,
    json_key_metric,
    make_experiment,
    parent_child_phases,
    phase_trials,
    write_counting_trainer,
    write_experiment_config,
    write_launching_trainer,
)
from tests.conftest import parent_child_experiment as _experiment
from tests.conftest import write_xy_trainer as _trainer
from tests.plan_helpers import most_launches, plan_lines, plan_total

pytestmark = pytest.mark.integration

#: Repeats shared by a parent and a child, so the child's start is the parent's measurement.
_REPEATS: JsonObject = {"repeats": {"key": "seed", "values": [1, 2]}}
#: Gates every launch of the xy trainer passes.
_FILE: JsonObject = {"type": "required_file", "path": "r.json"}
_BOUND: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 100.0}
#: A range that holds the parent's ``y`` among endless others.
_ENDLESS: JsonObject = {"y": {"type": "float", "low": 0.0, "high": 1.0}}


def _studies(experiment: Experiment, phase: str = "c") -> tuple[optuna.Study, ...]:
    """Read every study of a phase from the experiment's ledger, oldest first."""
    storage = _resolve_storage(experiment.resolved_storage)
    return studies_of_phase(storage, experiment.experiment, phase)


def _taken(study: optuna.Study, lender: str = "p") -> list[optuna.trial.FrozenTrial]:
    """Return a study's rows whose directory is under the lending phase."""
    return [
        row
        for row in study.get_trials(deepcopy=False)
        if Path(str(row.user_attrs.get(TRIAL_DIR_ATTR))).parent.name == lender
    ]


def _grid(*cells: int, **fields: JsonValue) -> JsonObject:
    """Search ``y`` over the given cells, one trial each unless ``fields`` say otherwise."""
    space: JsonObject = {"y": {"type": "categorical", "choices": [*cells]}}
    return {"n_trials": len(cells), "search_space": space, **fields}


def _stop_at_take(number: int) -> AbstractContextManager[object]:
    """Shut the run down as it is about to write its ``number``-th take to the ledger, counted from one."""
    write = reread_ops._write_adopted
    calls = itertools.count(1)

    def stop(study: optuna.Study, step: reread_ops.Adopt) -> None:
        if step.candidate.lent and next(calls) == number:
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        write(study, step)

    return patch.object(reread_ops, "_write_adopted", stop)


def test_the_starter_trains_three_trials_and_takes_the_depth_winner_at_its_base_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The packaged starter trains two depths and one learning rate; its base rate's row is the depth winner's."""
    config = tmp_path / "starter.yaml"
    assert invoke_cli_boundary(["init", "-o", str(config)], monkeypatch) == 0
    text = config.read_text(encoding="utf-8")
    trainer = str(console_script("phasesweep-fake-train"))
    config.write_text(text.replace("phasesweep-fake-train", trainer), encoding="utf-8")
    experiment = load_experiment(config)

    depth = run_experiment(experiment)["depth"]

    assert len(list(_experiment_dir(experiment).glob("*/trial_*"))) == 3
    (taken,) = _taken(_studies(experiment, "learning_rate")[0], "depth")
    assert taken.params == {"optimizer.lr": 0.0001}
    assert (taken.value, taken.user_attrs[ATTEMPT_ID_ATTR]) == (depth.metric, depth.attempt_id)


@pytest.mark.parametrize("sampler", ["grid", "tpe", "random"])
def test_a_taken_cell_is_the_first_row_and_wins_publishes_and_carries(
    tmp_path: Path, sampler: str
) -> None:
    """A gated parent lends to a child with only some of its gates: under every sampler the taken row is the child's first and trains nothing, it wins with the child's own gate verdicts, and a run from the child verifies it."""
    trainer, launches = _trainer(tmp_path)
    child: JsonObject = {"gates": [_BOUND], "sampler": {"type": sampler, "seed": 1}}
    experiment = _experiment(tmp_path, trainer, parent={"gates": [_FILE, _BOUND]}, child=child)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    winners = run_experiment(experiment)

    assert count_launches(launches) == 4
    (study,) = _studies(experiment)
    assert [row.params for row in study.get_trials(deepcopy=False)] == [{"y": 0}, {"y": 1}]
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id == winners["c"].attempt_id
    assert winners["c"].gates == json.loads(str(taken.user_attrs[GATES_ATTR]))
    assert [verdict["type"] for verdict in winners["c"].gates] == ["json_scalar_bound"]
    shown = invoke_cli(["show-winners", str(config)]).output
    assert str(_experiment_dir(experiment) / str(winners["p"].trial_dir)) in shown
    carried = run_experiment(experiment, from_phase="c")
    assert carried["c"].attempt_id == winners["c"].attempt_id
    assert count_launches(launches) == 4


def test_a_take_reads_as_a_take_on_every_surface_and_a_phase_without_one_does_not(
    tmp_path: Path,
) -> None:
    """The trial table, ``trials.csv`` and the MCP status say which trial a parent's winner filled and count it apart from this run's launches; the parent, which took nothing, shows none of it."""
    trainer, _ = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    run_experiment(experiment)

    shown = invoke_cli(["status", str(config), "--trials"]).output
    assert shown.count("p trial 1") == 1
    assert "c: 2 of 2 trials (1 taken from p)" in shown
    root = _experiment_dir(experiment)
    taken = list(csv.DictReader((root / "c" / "trials.csv").open(encoding="utf-8")))
    assert {row["number"]: row["taken_from"] for row in taken} == {"0": "p trial 1", "1": ""}
    assert "taken_from" not in (root / "p" / "trials.csv").read_text(encoding="utf-8")
    status = run_result_snapshot(
        read_result(experiment)[0], [], represented_config_fingerprint=None
    ).status
    phases = status_payload(
        "srv",
        status,
        {"run_id": "run-1"},
        tracking_delivery=None,
        result_source="current_shared_study",
        elapsed_seconds=None,
    )["phases"]
    assert isinstance(phases, list)
    counts = ("taken_trials", "attempts_this_run", "finished_trials_this_run")
    assert [
        [item[key] for key in (*counts, "finished_trials_before_run")]
        for item in phases
        if isinstance(item, dict)
    ] == [[0, 3, 3, 0], [1, 1, 1, 0]]


def test_a_stopped_take_of_a_repeat_group_ends_with_each_member_in_its_own_slot(
    tmp_path: Path,
) -> None:
    """A shutdown between the two members of the parent's winning group keeps the first, and the next run takes the second; each sits at its own repeat value although the child lists the values in another order."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(
        tmp_path,
        trainer,
        trainer_config={"y": 0, "seed": "{trial_id}"},
        parent={**_REPEATS, "n_trials": 6},
        child={"repeats": {"key": "seed", "values": [2, 1]}, "n_trials": 4},
    )
    with _stop_at_take(2), pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment)
    assert len(_taken(_studies(experiment)[0])) == 1

    winner = run_experiment(experiment)["p"]

    assert winner.repeats is not None
    lent = {member["attempt_id"]: member["repeat"] for member in winner.repeats["members"]}
    rows = phase_trials(experiment, "c")
    taken = _taken(_studies(experiment)[0])
    assert {row.user_attrs[ATTEMPT_ID_ATTR]: row.params["seed"] for row in taken} == lent
    assert len(rows) == 4 and all(row.params["y"] == 0 for row in taken)
    assert count_launches(launches) == 6 + 4 - 2


@pytest.mark.parametrize(
    ("child", "counted"),
    [
        ({}, 1),
        (_grid(0), 0),
        ({"sampler": {"type": "tpe", "seed": 0}}, 1),
        ({"sampler": {"type": "tpe", "seed": 0}, "search_space": _ENDLESS}, 1),
        ({"fixed_overrides": {"x": 2}}, 1),
    ],
    ids=["grid", "only-the-take", "tpe", "endless", "fixes-the-parents-key"],
)
def test_a_dry_run_before_the_parent_runs_counts_the_takes_to_come(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, child: JsonObject, counted: int
) -> None:
    """A child takes the configuration the parent will select, or the value the child fixes and the parent trains in any case."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, child=child)
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)

    assert most_launches(caplog, "c") == counted
    assert plan_total(caplog).endswith(" and take 1 from p")
    run_experiment(experiment)
    assert count_launches(launches) - 3 == counted


@pytest.mark.parametrize(
    ("seed", "source"),
    [(0, "p"), (None, "p"), (0, "sibling")],
    ids=["seeded", "unseeded", "sibling"],
)
def test_a_continuous_search_can_pass_on_its_inherited_winner(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, seed: int | None, source: str
) -> None:
    """A continuous search counts the inherited point once and passes it on when no new draw beats it."""
    trainer, launches = _trainer(tmp_path)
    space: JsonObject = {"y": {"type": "float", "low": 0.05, "high": 0.2, "log": True}}
    child: JsonObject = {"search_space": space, "sampler": {"type": "random", "seed": seed}}
    phases = []
    if source == "sibling":
        child["fixed_overrides"] = {"seed": 1}
        phases.append(
            Phase(
                name="sibling", n_trials=1, gpu_policy="none", fixed_overrides={"x": 2, "seed": 1}
            )
        )
    phases.extend(parent_child_phases(None, child))
    phases.append(Phase(name="g", n_trials=1, gpu_policy="none", inherits=["c"]))
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        persistent=tmp_path if seed is not None else None,
        trainer=trainer,
        trainer_config={"y": 0.05},
        metric=json_key_metric("loss"),
        phases=phases,
    )
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    winners = run_experiment(experiment)

    assert count_launches(launches) == 4 + (source == "sibling")
    if source == "sibling":
        assert any(line.startswith("c  would launch 1 to 2 trials") for line in plan_lines(caplog))
    else:
        assert most_launches(caplog, "c") == 1
    assert most_launches(caplog, "g") == 0
    assert winners["c"].params == {"y": 0.05}
    assert winners["c"].metric == winners[source].metric
    assert winners["g"].attempt_id == winners["c"].attempt_id == winners[source].attempt_id


@pytest.mark.parametrize(
    ("baseline", "draw"),
    [(0, 0.0), (0.3, 0.3), (0.1 + 0.2, None), (math.nextafter(0.4, 1), None), (0.3001, None)],
    ids=["integer-zero", "exact", "arithmetic", "above-endpoint", "off-grid"],
)
def test_an_inherited_float_matches_its_stepped_draw(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, baseline: float, draw: float | None
) -> None:
    """A stepped search can take a parent's exact draw. An explicit nearby value was a different training input."""
    trainer, launches = _trainer(tmp_path)
    low, high = (0.0, 0.2) if baseline == 0 else (0.2, 0.4)
    space: JsonObject = {"y": {"type": "float", "low": low, "high": high, "step": 0.1}}
    experiment = _experiment(
        tmp_path,
        trainer,
        trainer_config={"y": baseline},
        child={"n_trials": 3, "search_space": space},
    )
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    run_experiment(experiment)

    assert count_launches(launches) - 3 == most_launches(caplog, "c") == (3 if draw is None else 2)
    taken = [row.params["y"] for row in _taken(_studies(experiment)[0])]
    assert taken == ([] if draw is None else [draw])
    assert all(isinstance(value, float) for value in taken)


@pytest.mark.parametrize(
    ("passthrough", "key"),
    [(False, "loss"), (True, "loss"), (False, "loss2")],
    ids=["tracked", "passed-through", "tracked-and-re-read"],
)
def test_a_changed_environment_between_stages_trains_the_cell_without_refusing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    passthrough: bool,
    key: str,
) -> None:
    """A tracked variable that changed since the parent trained makes the child train its starting cell, as the dry run counts, also before a changed metric re-reads the parent, with no refusal; a change to a passed-through variable still takes."""
    trainer, launches = _trainer(tmp_path)
    execution = ExecutionContext.model_validate(
        {"passthrough_env" if passthrough else "inherit_env": ["TAKE_PROBE"]}
    )
    monkeypatch.setenv("TAKE_PROBE", "a")
    run_experiment(_experiment(tmp_path, trainer, parent_only=True, execution=execution))
    monkeypatch.setenv("TAKE_PROBE", "b")
    experiment = _experiment(tmp_path, trainer, key=key, execution=execution)
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    counted = most_launches(caplog, "c")
    run_experiment(experiment)

    assert len(_taken(_studies(experiment)[0])) == passthrough
    assert count_launches(launches) - 3 == counted == (1 if passthrough else 2)


def test_a_dry_run_carries_a_known_take_into_the_next_phase(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After a run of the parent alone, the child's take is known and hands the next phase its winner, so the preview counts that phase's take too and the run launches nothing."""
    trainer, launches = _trainer(tmp_path)
    base: JsonObject = {"y": 0, "z": 0}
    parent = run_experiment(_experiment(tmp_path, trainer, trainer_config=base, parent_only=True))[
        "p"
    ]
    chain = _experiment(tmp_path, trainer, trainer_config=base, child=_grid(0))
    grandchild = Phase.model_validate(
        {
            **chain.phase("c").model_dump(),
            "name": "g",
            "inherits": ["c"],
            "allow_partial_grid": True,
            "search_space": {"z": {"type": "categorical", "choices": [0, 1]}},
        }
    )
    chain = chain.model_copy(update={"phases": [*chain.phases, grandchild]})
    caplog.set_level(logging.INFO)

    run_experiment(chain, dry_run=True)

    assert (most_launches(caplog, "c"), most_launches(caplog, "g")) == (0, 0)
    assert not _studies(chain)
    assert run_experiment(chain)["g"].attempt_id == parent.attempt_id
    assert count_launches(launches) == 3


def test_an_interrupted_child_launch_reruns_beside_the_take(tmp_path: Path) -> None:
    """``status`` reads the running child with its take. SIGINT then keeps the take, and the next run launches only the interrupted cell and one its grid gained."""
    trainer, launches = _trainer(tmp_path, hold_y=1.0)
    config = write_experiment_config(tmp_path / "exp.yaml", _experiment(tmp_path, trainer))
    with held_run(tmp_path, config):
        shown = invoke_cli(["status", str(config), "--trials"]).output
    assert "c: 1 of 2 trials (1 taken from p, 1 running)" in shown
    assert count_launches(launches) == 3 + 1
    grown = _experiment(tmp_path, trainer, child=_grid(0, 1, 2))

    winners = run_experiment(grown)

    launched = [line.split()[1] for line in launches.read_text().splitlines()[4:]]
    assert sorted(launched) == ["1.0", "2.0"]
    (taken,) = _taken(_studies(grown)[0])
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id


def test_a_take_due_after_the_first_launch_is_taken(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A run stops in the first launch of the child's repeat groups, and its grid then gains the cell its parent measured. The groups it had started train first, and the run still takes the parent's two members, as the dry run says."""
    trainer, launches = _trainer(tmp_path, hold_y=1.0)

    def experiment(*cells: int) -> Experiment:
        child = _grid(*cells, **_REPEATS, n_trials=2 * len(cells))
        return _experiment(tmp_path, trainer, parent={**_REPEATS, "n_trials": 6}, child=child)

    config = write_experiment_config(tmp_path / "exp.yaml", experiment(1))
    with held_run(tmp_path, config):
        pass
    before = count_launches(launches)
    grown = experiment(1, 2, 0)
    caplog.set_level(logging.INFO)

    run_experiment(grown, dry_run=True)
    winners = run_experiment(grown)

    assert count_launches(launches) - before == 4 == most_launches(caplog, "c")
    assert winners["c"].params == {"y": 0}


@pytest.mark.parametrize("sampler", ["tpe", "grid"])
def test_a_top_up_draws_the_changed_parent_value_in_the_same_study(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str
) -> None:
    """A parent edit changes the next free draw without displacing the child's earlier measurements."""
    trainer, launches = _trainer(tmp_path)

    def sweep(y: float, target: int) -> Experiment:
        child: JsonObject = {
            "sampler": {"type": sampler, "seed": 2},
            "n_trials": target,
            "search_space": _ENDLESS,
        }
        if sampler == "grid":
            child["search_space"] = {"y": {"type": "float", "low": 0.0, "high": 1.0, "step": 0.01}}
            child["allow_partial_grid"] = True
        return _experiment(
            tmp_path,
            trainer,
            parent={"n_trials": 1, "search_space": {}, "fixed_overrides": {"x": 2, "y": y}},
            child=child,
        )

    run_experiment(sweep(0.8, 1))
    enlarged = sweep(0.01, 2)
    with caplog.at_level(logging.INFO):
        run_experiment(enlarged, dry_run=True)
    winners = run_experiment(enlarged)

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert [row.params["y"] for row in phase_trials(enlarged, "c")] == [0.8, 0.01]
    assert most_launches(caplog, "c") == 0
    assert count_launches(launches) == 2


def test_a_partial_grid_draws_the_cell_it_inherits_next(tmp_path: Path) -> None:
    """When a partial grid gains its starting cell among others, its one more trial is the take, so nothing launches."""
    trainer, launches = _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, child=_grid(1, 2)))
    child = _grid(1, 2, 0, 3, 4, n_trials=3, allow_partial_grid=True)

    winners = run_experiment(_experiment(tmp_path, trainer, child=child))

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert count_launches(launches) == 3 + 2


@pytest.mark.parametrize(
    ("child", "tag_phase"),
    [
        ({}, True),
        ({"fixed_overrides": {"z": 1}}, False),
        ({**_REPEATS, "n_trials": 4}, False),
        (
            {
                "sampler": {"type": "random", "seed": 0},
                "search_space": {"y": {"type": "float", "low": 0.1, "high": 1.0}},
            },
            False,
        ),
    ],
    ids=["phase-in-command", "fixed-override", "repeats", "outside-range"],
)
def test_no_take_when_the_child_differs_or_its_search_excludes_the_baseline(
    tmp_path: Path, child: JsonObject, tag_phase: bool
) -> None:
    """A command reading the phase, a fixed override that changes the input, different repeats or a range excluding the baseline leave the child training every trial."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, child=child, tag_phase=tag_phase)

    run_experiment(experiment)

    assert not _taken(_studies(experiment)[0])
    assert count_launches(launches) == 3 + experiment.phase("c").n_trials


def test_a_changed_metric_takes_the_parents_winner_as_the_parent_re_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A changed metric key re-reads the parent and gives the child the winner again under it, also from a shell where a tracked variable has another value, since nothing launches. The earlier study keeps the value it took."""
    trainer, launches = _trainer(tmp_path)
    tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])
    monkeypatch.setenv("TAKE_PROBE", "a")
    first = run_experiment(_experiment(tmp_path, trainer, execution=tracked))
    monkeypatch.setenv("TAKE_PROBE", "b")
    changed = _experiment(tmp_path, trainer, key="loss2", execution=tracked)
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)
    winners = run_experiment(changed)

    assert count_launches(launches) == 4
    rows = [row for study in _studies(changed) for row in _taken(study)]
    assert [row.value for row in rows] == [0.25, 0.5]
    assert {row.user_attrs[ATTEMPT_ID_ATTR] for row in rows} == {winners["p"].attempt_id}
    assert winners["p"].attempt_id == first["p"].attempt_id


def test_a_gate_only_the_child_gains_is_read_from_the_parents_directory(tmp_path: Path) -> None:
    """The parent never tested the gate, so the child's new study reads it for the parent's trial as for its own and launches nothing. Dropping the gate returns to the study that took the result as the parent read it."""
    trainer, launches = _trainer(tmp_path)
    plain = _experiment(tmp_path, trainer, child=_grid(1, 2, 0))
    first = run_experiment(plain)
    gated = _experiment(tmp_path, trainer, child=_grid(1, 2, 0, gates=[_FILE]))

    winners = run_experiment(gated)

    assert [len(_taken(study)) for study in _studies(gated)] == [1, 1]
    assert winners["c"].attempt_id == first["c"].attempt_id == winners["p"].attempt_id
    assert [(gate["type"], gate["passed"]) for gate in winners["c"].gates] == [
        ("required_file", True)
    ]
    assert run_experiment(plain)["c"].gates == first["c"].gates == []
    assert count_launches(launches) == 5


def test_only_the_repeat_that_crashed_is_trained_when_a_parent_is_added(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A phase trained at a fixed x, where one repeat of its first configuration crashed. A parent that searches that x takes the other repeat from it and trains the crashed one, which the phase, now its child, takes in place of the crash. The dry run counts that one launch."""
    _trainer(tmp_path, fail_y=0)
    trainer = tmp_path / "trainer.py"
    crash = trainer.read_text().replace("args.y == 0", "(args.y, args.seed) == (0, 1)")
    trainer.write_text(crash)
    repeats: JsonObject = {"repeats": {"key": "seed", "values": [2, 1]}}
    child: JsonObject = {**repeats, "n_trials": 4}
    both = _experiment(
        tmp_path,
        trainer,
        parent={
            **repeats,
            "n_trials": 2,
            "search_space": {"x": {"type": "categorical", "choices": [2]}},
        },
        child=child,
    )
    alone = both.phase("c").model_copy(update={"inherits": [], "fixed_overrides": {"x": 2}})
    before = both.model_copy(update={"phases": [alone]})
    assert run_experiment(before)["c"].params == {"y": 1}
    own = {row.params["seed"]: row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(before, "c")}
    _, launches = _trainer(tmp_path)
    caplog.set_level(logging.INFO)

    run_experiment(both, dry_run=True)
    winners = run_experiment(both)

    assert plan_total(caplog).startswith("would launch 1 trial ")
    assert count_launches(launches) == 4 + 1
    grouped = [winners[phase].repeats for phase in ("p", "c")]
    assert grouped[0] is not None and grouped[1] is not None
    first, second = (
        {member["repeat"]: member["attempt_id"] for member in group["members"]}
        for group in grouped
        if group is not None
    )
    assert first == second and first[1] not in own.values()
    assert winners["c"].params == {"y": 0}


def test_a_take_alone_is_no_partial_result_and_the_rerun_searches_the_phase(tmp_path: Path) -> None:
    """A phase deadline cuts the first trial of a child that holds only its take. Even with ``allow_incomplete_on_timeout`` the run stops as a timeout, and a rerun with more time trains the rest of the grid."""
    trainer, launches = _trainer(tmp_path, hold_y=2)
    child = _grid(0, 1, 2, 3, sampler={"type": "grid", "seed": 0}, allow_incomplete_on_timeout=True)

    with pytest.raises(PhaseTimeoutError):
        cut: JsonObject = {**child, "timeout_seconds_per_phase": 3.0}
        run_experiment(_experiment(tmp_path, trainer, child=cut))

    assert count_launches(launches) == 4
    more_time: JsonObject = {**child, "timeout_seconds_per_phase": 600.0}
    completion = run_experiment(_experiment(tmp_path, trainer, child=more_time))["c"].completion
    assert count_launches(launches) == 4 + 3
    assert (completion["finished_trials"], completion["incomplete"]) == (4, False)


def test_a_child_whose_every_trainer_crashed_stops_the_sweep(tmp_path: Path) -> None:
    """When the only new value crashes, the taken result does not stand for the phase: the run and the same command again stop there. Both ways out that the error names work: without the value the phase goes on with the result it took, and the named target trains that value alone after the fix."""
    trainer, launches = _trainer(tmp_path, fail_y=1)
    named = (
        r"without their values it goes on with the result it took\. phases\[c\]\.n_trials=3 runs"
    )
    for _ in range(2):
        with pytest.raises(PhaseSweepError, match=named):
            run_experiment(_experiment(tmp_path, trainer))
    dropped = run_experiment(_experiment(tmp_path, trainer, child=_grid(0)))
    assert dropped["c"].attempt_id == dropped["p"].attempt_id
    assert count_launches(launches) == 4
    _trainer(tmp_path)

    winners = run_experiment(_experiment(tmp_path, trainer, child={"n_trials": 3}))

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert count_launches(launches) == 4 + 1


def test_a_continuous_child_counts_its_inherited_result_toward_recovery(tmp_path: Path) -> None:
    """One inherited result, a timeout and four crashes leave five results to collect before choosing a winner."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if args.y and not saves:
            if launch == 4:
                time.sleep(30)
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": -args.y}))
        """,
    )
    child: JsonObject = {
        "search_space": _ENDLESS,
        "sampler": {"type": "random", "seed": 0},
        "n_trials": 6,
        "timeout_seconds_per_trial": 0.5,
    }
    experiment = _experiment(tmp_path, trainer, child=child)
    with pytest.raises(PhaseTrialsFailedError) as stopped:
        run_experiment(experiment)
    assert str(stopped.value).endswith(
        "1 of 5 failed trials timed out. Raise timeout_seconds_per_trial too. "
        "phases[c].n_trials=11 runs the 5 missing results."
    )
    assert len(_taken(_studies(experiment)[0])) == 1
    assert count_launches(launches) == 3 + 5

    (tmp_path / "saves").touch()
    child.update(n_trials=11, timeout_seconds_per_trial=5.0)
    raised = _experiment(tmp_path, trainer, child=child)
    winner = run_experiment(raised)["c"]
    trials = phase_trials(raised, "c")
    assert count_launches(launches) == 3 + 5 + 5
    assert sum(row.state.name == "COMPLETE" for row in trials) == 6
    assert trials[6].params == trials[1].params
    assert winner.metric == min(row.value for row in trials if row.value is not None)


def test_a_refused_environment_adds_no_take_to_the_childs_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child trained under another value of a tracked variable than its parent, and its grid then gains the cell the parent measured. A run under the parent's value is refused before it takes that result, and the child's value still continues its study."""
    trainer, launches = _trainer(tmp_path)

    def run(shell: str, *cells: int, parent_only: bool = False) -> Experiment:
        monkeypatch.setenv("TAKE_PROBE", shell)
        experiment = _experiment(
            tmp_path,
            trainer,
            child=_grid(*cells),
            parent_only=parent_only,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )
        run_experiment(experiment)
        return experiment

    run("parent", 1, parent_only=True)
    child = run("child", 1)
    before = phase_trials(child, "c")

    with pytest.raises(StudyFingerprintMismatchError):
        run("parent", 1, 0)

    assert [row for study in _studies(child) for row in study.get_trials()] == before
    run("child", 1, 0)
    assert count_launches(launches) == 3 + 2


def test_status_judges_a_phase_with_what_another_phase_trained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase trained one of two values and another phase the other one. A raise to both from a shell where a tracked variable differs launches nothing, so ``status`` does not ask for the old value."""
    trainer, launches = _trainer(tmp_path)
    execution = ExecutionContext(inherit_env=["TAKE_PROBE"])

    def search(n_trials: int, other: int | None = None) -> Experiment:
        cell = _grid(1, 2, n_trials=n_trials, allow_partial_grid=True)
        both = _experiment(tmp_path, trainer, child={"inherits": [], **cell}, execution=execution)
        fixed = {"name": "q", "n_trials": 1, "gpu_policy": "none", "fixed_overrides": {"y": other}}
        added = [] if other is None else [Phase.model_validate(fixed)]
        return both.model_copy(update={"phases": [both.phase("c"), *added]})

    monkeypatch.setenv("TAKE_PROBE", "first")
    run_experiment(search(1))
    other = 3 - phase_trials(search(1), "c")[0].params["y"]
    run_experiment(search(1, other))
    monkeypatch.setenv("TAKE_PROBE", "second")
    raised = search(2, other)

    assert not inspect_status(raised, validate_ledger(raised)).refusals
    run_experiment(raised)

    assert count_launches(launches) == 2


def test_a_phase_of_one_value_wins_with_the_result_it_took(tmp_path: Path) -> None:
    """An added phase measures the only value that crashed. The original phase takes its result even before a raise."""
    trainer, launches = _trainer(tmp_path, fail_y=1)
    alone = _experiment(tmp_path, trainer, child={"inherits": [], **_grid(1)})
    child = alone.phase("c")
    with pytest.raises(PhaseSweepError):
        run_experiment(alone.model_copy(update={"phases": [child]}))
    _trainer(tmp_path)
    earlier = child.model_copy(update={"name": "a"})

    def both(target: int) -> Experiment:
        raised = child.model_copy(update={"n_trials": target})
        return alone.model_copy(update={"phases": [earlier, raised]})

    for target in (1, 2):
        winners = run_experiment(both(target))
        assert winners["c"].attempt_id == winners["a"].attempt_id
    assert count_launches(launches) == 1 + 1


@pytest.mark.parametrize("case", ["may-draw-it", "tries-it-again", "cannot"])
def test_a_value_without_a_result_waits_for_the_search_of_an_earlier_phase(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    """A scheduled retry supplies the child if it measures. A possible draw leaves the count open, and a search that excludes the input leaves the failure final."""
    retried = case == "tries-it-again"

    def earlier(*cells: int, n_trials: int) -> Phase:
        sampler: JsonObject = {"type": "grid"} if retried else {"type": "tpe", "seed": 0}
        search = _grid(*cells, n_trials=n_trials, sampler=sampler)
        return Phase.model_validate({**search, "name": "a", "gpu_policy": "none"})

    trainer, launches = _trainer(tmp_path, fail_y=None if retried else 1)
    if retried:
        trainer.write_text(trainer.read_text().replace('"loss"', '"lost"'))
    alone = _experiment(tmp_path, trainer, child={"inherits": [], **_grid(1)})
    child = alone.phase("c")
    before = [earlier(1, n_trials=1), child] if retried else [child]
    with pytest.raises(PhaseSweepError):
        run_experiment(alone.model_copy(update={"phases": before}))
    _trainer(tmp_path)
    space = Phase.model_validate({**_grid(1, 2, 3), "name": "c"}).search_space
    wider = child.model_copy(update={"search_space": space, "allow_partial_grid": True})
    phases = {
        "may-draw-it": [earlier(1, 2, 3, n_trials=2), wider],
        "tries-it-again": [earlier(1, n_trials=2), child],
        "cannot": [earlier(2, 4, n_trials=1), wider],
    }[case]
    both = alone.model_copy(update={"phases": phases})
    caplog.set_level(logging.INFO)

    if case == "cannot":
        with pytest.raises(ReplayWithoutFeasibleTrialError):
            run_experiment(both, dry_run=True)
        return
    run_experiment(both, dry_run=True)
    winners = run_experiment(both)

    if retried:
        assert "c  would take 1 trial from a and launch none" in plan_lines(caplog)
        assert winners["c"].attempt_id == winners["a"].attempt_id
    else:
        assert "c  launch count unresolved until the results it waits for are in" in plan_lines(
            caplog
        )
    assert winners["c"].params == {"y": 1}
    assert count_launches(launches) == (1 + 1 if retried else 1 + 2)


def test_a_taken_trial_that_runs_again_is_counted_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupted trial's rerun left nothing to score, and the search that ran it moves on to another value. A later phase takes both values, and the measurement of one makes it run the other again. The dry run and the run's own line count that trial as the launch, not as a take too."""
    _trainer(tmp_path, hold_y=1)
    trainer = tmp_path / "trainer.py"

    def both(cell: int) -> Experiment:
        experiment = _experiment(tmp_path, trainer, child={"inherits": [], **_grid(1, 2)})
        search = {**_grid(cell, sampler={"type": "grid"}), "name": "a", "gpu_policy": "none"}
        phases = [Phase.model_validate(search), experiment.phase("c")]
        return experiment.model_copy(update={"phases": phases})

    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", both(1))):
        pass
    trainer.write_text(trainer.read_text().replace("Path(args.out).write_text", "str"))
    with pytest.raises(PhaseSweepError, match="'a' has no winner"):
        run_experiment(both(1))
    _trainer(tmp_path)
    caplog.set_level(logging.INFO)

    run_experiment(both(2), dry_run=True)
    assert "c  would launch 1 trial, 1 of them a rerun, and take 1 from a" in plan_lines(caplog)
    caplog.clear()
    run_experiment(both(2))

    assert "1 trial to run, 1 of them a rerun, 1 at a time, 1 taken from a" in caplog.text
    assert "already finished" not in caplog.text


def test_a_parents_retry_leaves_the_directory_its_child_took_alone(tmp_path: Path) -> None:
    """When a new parent gate retries the parent's trial, the child keeps the result it took and the retry writes its checkpoint elsewhere. After a metric change the child takes the parent's current winner, and nothing trains again."""
    trainer, launches = write_counting_trainer(tmp_path)
    model: JsonObject = {"type": "required_file", "path": "model.bin"}

    def experiment(*gates: JsonObject, key: str = "loss") -> Experiment:
        parent: JsonObject = {
            "search_space": {"x": {"type": "categorical", "choices": [2]}},
            "n_trials": 1 + len(gates),
            "gates": list(gates),
        }
        return _experiment(tmp_path, trainer, parent=parent, key=key)

    first = run_experiment(experiment())
    (tmp_path / "saves").touch()
    retried = run_experiment(experiment(model))

    assert count_launches(launches) == 2 + 1
    assert retried["c"].attempt_id == first["p"].attempt_id != retried["p"].attempt_id
    root = _experiment_dir(experiment())
    assert not (root / retried["c"].trial_dir / "model.bin").exists()

    winners = run_experiment(experiment(model, key="loss2"))

    assert count_launches(launches) == 2 + 1
    assert winners["c"].attempt_id == winners["p"].attempt_id != first["p"].attempt_id
