"""Selection advisories: a winner no trial ran beyond, and a cheaper configuration within noise."""

from __future__ import annotations

import logging
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import Phase, Repeats
from phasesweep.config.search import (
    CategoricalParam,
    IntParam,
    Sampler,
    SearchParam,
)
from phasesweep.engine.paths import _generation_winner_path
from phasesweep.engine.read import read_result
from phasesweep.engine.repeats import ranked_group
from phasesweep.engine.selection import (
    _cost_advisory,
    select_winner,
)
from phasesweep.engine.state import (
    TRIAL_OUTCOME_ATTR,
)
from phasesweep.mcp.redaction import winners_payload
from phasesweep.mcp.snapshots import (
    INHERITED_ADVISORY_NOTE,
    RunResultSnapshot,
    capture_result_snapshot,
)
from phasesweep.runtime.json import JsonValue, json_object, json_text
from tests.conftest import (
    add_synthetic_trial,
    invoke_cli,
    make_experiment,
    phase_study,
    trial_outcome,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id

Row = tuple[dict[str, JsonValue], float | str]
"""One trial: its params, and its metric or the state ``fail`` or ``interrupted``."""


def _edge_warnings(
    caplog: pytest.LogCaptureFixture,
    search_space: dict[str, SearchParam],
    rows: list[Row],
) -> list[str]:
    """Select a winner over ``rows`` in phase ``p`` and return its untried-beyond warnings."""
    phase = Phase(
        name="p",
        n_trials=len(rows),
        sampler=Sampler(type="random", seed=0),
        search_space=search_space,
    )
    experiment = make_experiment(phases=[phase], storage="auto")
    study = optuna.create_study(direction="minimize")
    for number, (params, outcome) in enumerate(rows):
        distributions = {
            name: optuna.distributions.CategoricalDistribution([value])
            for name, value in params.items()
        }
        if isinstance(outcome, float):
            add_synthetic_trial(
                study,
                value=outcome,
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


@pytest.mark.parametrize(
    ("low", "rows", "warning"),
    [
        (1, [(1, 0.1), (2, 0.5), (3, 0.6)], "ran below the winner's x=1 (tried 1..3, at the"),
        (0, [(0, 0.1), (2, 0.5), (3, 0.6)], None),
        (1, [(1, 0.6), (2, 0.5), (3, 0.1), (4, "fail")], None),
        (1, [(1, 0.6), (2, 0.5), (3, 0.1), (4, "interrupted")], "ran above the winner's x=3"),
    ],
    ids=["at-the-bound", "zero-bound", "failed-beyond", "interrupted-beyond"],
)
def test_a_winner_with_nothing_tried_beyond_it_is_reported(
    caplog: pytest.LogCaptureFixture,
    low: int,
    rows: list[tuple[int, float | str]],
    warning: str | None,
) -> None:
    """The warning names the side nothing ran on. Weight decay, dropout and the like stop at 0, so a lower bound of 0 is no warning; a failed trial tried its value and an interrupted one did not."""
    space: dict[str, SearchParam] = {"x": IntParam(type="int", low=low, high=8)}
    warnings = _edge_warnings(caplog, space, [({"x": x}, outcome) for x, outcome in rows])
    if warning is None:
        assert warnings == []
    else:
        (shown,) = warnings
        assert warning in shown


@pytest.mark.integration
def test_edge_advisory_is_recomputed_at_read_over_the_trials_selection_saw(
    tmp_path: Path,
) -> None:
    """show-winners and the MCP snapshot carry the edge warning, judged over the finished trials the phase held at selection; a config that no longer matches the producing one leaves it unavailable."""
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
    expected = "no trial ran below the winner's x=2 (tried 2..4, at the configured lower bound)"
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
    ("target", "choices", "advises"),
    [(3, [1, 5], True), (4, [4, 5], False)],
    ids=["worse", "better"],
)
def test_a_winner_no_better_than_its_inherited_configuration_is_reported(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    target: int,
    choices: list[JsonValue],
    advises: bool,
) -> None:
    """The run, show-winners and get_run_results report a child winner that does not beat the parent's measurement of the configuration the child started from. get_run_results leaves out the inherited values even under ``visible_params: all``."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        for name in ("depth", "lr", "target"):
            parser.add_argument(f"--{name}", type=float)
        args, _ = parser.parse_known_args()
        print(f"x={(args.depth - 2) ** 2 + abs(args.lr - args.target)}")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"python {trainer} {{overrides}}",
        trainer_config={"lr": 3, "target": target},
        phases=[
            _grid("depth", [1, 2]),
            _grid("lr", choices, inherits=["depth"]),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        winners = run_experiment(experiment)
    depth, lr = winners["depth"], winners["lr"]
    expected = (
        f"no trial beat the inherited lr=3 (objective {depth.metric:g}, depth trial "
        f"{depth.trial_number})"
        if advises
        else None
    )
    logged = [r.getMessage() for r in caplog.records if "no trial beat" in r.getMessage()]
    assert logged == ([] if expected is None else [f"[lr] {expected}"])
    assert lr.advisory_facts == (() if expected is None else (expected,))
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = yaml.safe_load(invoke_cli(["show-winners", str(config)]).output.split("=== lr ===")[1])
    assert shown["inherited_advisory"] == expected
    relabeled = invoke_cli(["show-winners", str(config), "--set", "metric.name=renamed"])
    recorded = yaml.safe_load(relabeled.output.split("=== lr ===")[1])
    assert recorded["metric"] == shown["metric"]
    assert recorded["inherited_advisory"] == expected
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


@pytest.mark.parametrize(
    ("gap", "half_range", "standard_error"),
    [(0.025, 0.02, None), (0.05, 0.1, "0.072111")],
)
def test_cost_advisory_uses_the_pooled_standard_error_and_keeps_the_winner(
    gap: float, half_range: float, standard_error: str | None
) -> None:
    """The window is the phase's pooled sd over the root of the winner's group size: variances 0.0008 and 0.0008 pool to a window of 0.02, and 0.0008 and 0.02 to one of 0.072111."""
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
        assert advisory == (
            "epochs=8 is cheaper than the winner's epochs=16, with a mean within one standard "
            f"error of the winner's (gap {gap:g}, standard error {standard_error})"
        )


def test_cost_advisory_breaks_cost_ties_by_objective_then_trial_order() -> None:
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
    groups = [winner]
    for number, lr, gap in [(2, 0.1, 0.015), (4, 0.2, 0.005), (6, 0.3, 0.005)]:
        groups.append(
            ranked_group(
                [(number, 0.48 - gap), (number + 1, 0.52 - gap)],
                {"epochs": 8, "lr": lr},
                "mean",
            )
        )
    advisory = _cost_advisory(phase, winner, groups, goal="maximize")
    assert advisory is not None
    assert advisory.startswith("epochs=8 lr=0.2 is cheaper than")


@pytest.mark.integration
def test_cost_key_added_after_publication_is_visible_on_reads_and_replay(tmp_path: Path) -> None:
    """Read-time advice uses retained groups without replacing the scientific winner, and goes once the config no longer matches the one that produced it."""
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
    )
    original = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    winner = run_experiment(original)["epochs"]
    generation = published_generation_id(original)
    assert generation is not None
    path = _generation_winner_path(original, generation, "epochs")
    saved = path.read_bytes()
    assert read_result(original)[1][0].cost_advisory_status == "not_configured"
    changed = original.model_copy(
        update={"phases": [phase.model_copy(update={"cost_key": "epochs"})]}
    )
    _, views = read_result(changed)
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
    config_path = write_experiment_config(tmp_path / "experiment.yaml", changed)
    displayed = invoke_cli(["show-winners", str(config_path)])
    shown = yaml.safe_load(displayed.output.split("=== epochs ===", 1)[1])
    assert shown["cost_advisory"].startswith("epochs=8 is cheaper than the winner's epochs=16")
    assert "tie_groups:" in displayed.output
    replayed = run_experiment(changed)["epochs"]
    assert replayed.params == winner.params and replayed.metric == winner.metric
    snapshot = capture_result_snapshot(
        changed, generation_id=generation, engine_winners={"epochs": replayed}
    )
    assert "epochs=8" in snapshot["winners"][0]["cost_advisory"]
    assert path.read_bytes() == saved
