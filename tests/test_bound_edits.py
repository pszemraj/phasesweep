"""Correcting a metric or constraint bound, or a repeat reducer, re-judges a study's recorded trials without retraining."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import optuna
import pytest
from optuna.samplers._base import _CONSTRAINTS_KEY
from optuna.samplers._tpe.sampler import _split_trials

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Phase
from phasesweep.config.search import CategoricalParam, Repeats, Sampler
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    PhaseTrialsInfeasibleError,
    ResumeSelectionChangedError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.optuna import _suggest_all
from phasesweep.engine.paths import _experiment_dir, _generations_dir
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.read import inspect_status, read_trial_tables
from phasesweep.engine.reread import mirror_study
from phasesweep.evidence.models import LogRegexExtractor
from tests.conftest import (
    addressed_phase_study,
    bounded_metric,
    make_experiment,
    phase_trials,
    write_param_echo_trainer,
    write_trainer,
)

# Trial 0 measures x=1.0, trial 1 x=0.3, trial 2 x=1.1 and trial 3 x=1.2; each also prints its memory use.
_TRAINER = """
import os
from pathlib import Path
trial = os.environ["PHASESWEEP_TRIAL_ID"]
with Path({launches!r}).open("a") as log:
    log.write(trial + "\\n")
print("x=" + {{"0": "1.0", "1": "0.3", "2": "1.1", "3": "1.2"}}[trial])
print("mem=" + {{"0": "10", "1": "30", "2": "20", "3": "20"}}[trial])
"""


def _experiment(
    tmp_path: Path,
    *,
    memory_max: float | None = None,
    n_trials: int = 3,
    limit: int = 3,
    **metric_bounds: float,
) -> Experiment:
    """Build the same persistent study under the given bounds.

    :param Path tmp_path: Directory holding the trainer, its launch log, the ledger and runs.
    :param float | None memory_max: Bound of a ``memory`` constraint, defaults to no constraint.
    :param int n_trials: Target of at most four trials, defaults to three.
    :param int limit: ``max_consecutive_failures``, defaults to 3.
    :param float metric_bounds: ``metric.min`` and ``metric.max``, each unbounded by default.
    :return Experiment: The experiment.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py", _TRAINER.format(launches=str(tmp_path / "launches"))
    )
    constraints = (
        []
        if memory_max is None
        else [
            Constraint(
                name="memory",
                extractor=LogRegexExtractor(type="log_regex", pattern=r"mem=(?P<value>[0-9.]+)"),
                max=memory_max,
            )
        ]
    )
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=bounded_metric(**metric_bounds),
        constraints=constraints,
        n_trials=n_trials,
        max_consecutive_failures=limit,
    )


def _launches(tmp_path: Path) -> int:
    """Count the trainer launches so far.

    :param Path tmp_path: Directory holding the launch log.
    :return int: Number of launches.
    """
    return len((tmp_path / "launches").read_text().splitlines())


@pytest.mark.integration
def test_loosening_a_bound_publishes_from_the_recorded_trials_and_clears_the_streak_abort(
    tmp_path: Path,
) -> None:
    """Three trials outside metric.max trip the streak abort; a loosened bound re-judges them, clears the abort and publishes a winner with no launch, and tightening it again restores the abort."""
    tight = _experiment(tmp_path, max=0.0001)
    with pytest.raises(PhaseTrialsInfeasibleError, match="stopped after 3 of 3 trials"):
        run_experiment(tight)
    assert _launches(tmp_path) == 3

    loose = _experiment(tmp_path, max=10.0)
    winner = run_experiment(loose)["p"]

    assert (winner.trial_number, winner.metric) == (1, 0.3)
    assert _launches(tmp_path) == 3
    (table,) = read_trial_tables(loose).phases
    assert [row["state"] for row in table.rows] == ["COMPLETE"] * 3
    assert "reason" not in table.columns

    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(tight)
    assert str(refused.value) == (
        "Phase 'p' stopped in an earlier run after 3 of 3 trials: 3 consecutive trials failed or "
        "were outside the bounds (max_consecutive_failures=3). All of them were outside the "
        "bounds; a corrected bound judges them again without retraining."
    )
    assert _launches(tmp_path) == 3
    (table,) = read_trial_tables(tight).phases
    assert [row["state"] for row in table.rows] == ["INFEASIBLE"] * 3
    assert all(
        str(row["reason"]).startswith("outside the metric bounds or constraints: metric")
        for row in table.rows
    )


@pytest.mark.integration
def test_status_reports_a_finished_phase_without_a_winner_as_the_run_did(tmp_path: Path) -> None:
    """A phase that spent its target without a winner ends every later run, so status gives that run's text. A corrected bound or a raised target clears it."""
    tight = _experiment(tmp_path, max=0.0001)
    (phase,) = tight.phases
    tight = tight.model_copy(
        update={"phases": [phase.model_copy(update={"max_consecutive_failures": 9})]}
    )
    with pytest.raises(PhaseTrialsInfeasibleError, match="has no winner") as failed:
        run_experiment(tight)

    def reported(experiment: Experiment) -> dict[str, str]:
        """Read what ``status`` says about each phase that would refuse a run."""
        refusals = inspect_status(experiment, validate_ledger(experiment)).refusals
        return {name: str(refusal) for name, refusal in refusals.items()}

    assert reported(tight) == {"p": str(failed.value)}
    assert reported(tight.model_copy(update={"metric": bounded_metric(max=10.0)})) == {}
    raised = tight.phases[0].model_copy(update={"n_trials": 4})
    assert reported(tight.model_copy(update={"phases": [raised]})) == {}
    assert _launches(tmp_path) == 3


def _pruned(experiment: Experiment) -> dict[int, str | None]:
    """Carry out a confirmed prune.

    :param Experiment experiment: The experiment.
    :return dict[int, str | None]: Why each trial's directory was kept, ``None`` for a deleted one.
    """
    plan = prune_trial_directories(
        experiment, planned=lambda plan: None, deleted=lambda path, size: None
    )
    return {entry.trial: entry.kept for entry in plan.phases[0].entries}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("n_trials", "limit", "bounds", "inside"),
    [
        pytest.param(3, 9, {"max": 0.0001}, {}, id="target-met"),
        pytest.param(3, 3, {"max": 0.0001}, {}, id="streak"),
        pytest.param(
            4, 2, {"min": 0.5, "max": 1.05}, {0: "current winner"}, id="streak-after-a-trial-inside"
        ),
    ],
)
def test_prune_keeps_the_trials_a_corrected_bound_judges_again(
    tmp_path: Path, n_trials: int, limit: int, bounds: dict[str, float], inside: dict[int, str]
) -> None:
    """A phase without a winner keeps the directory of each trial outside its bounds, so after a prune the corrected bound still selects one of them and trains none again."""
    tight = _experiment(tmp_path, n_trials=n_trials, limit=limit, **bounds)
    with pytest.raises(PhaseTrialsInfeasibleError):
        run_experiment(tight)
    assert _launches(tmp_path) == 3

    reason = "INFEASIBLE: a corrected bound judges it again"
    assert _pruned(tight) == {**dict.fromkeys(range(3), reason), **inside}

    winner = run_experiment(_experiment(tmp_path, n_trials=n_trials, limit=limit))["p"]
    assert (winner.trial_number, winner.metric) == (1, 0.3)
    assert _launches(tmp_path) == n_trials


@pytest.mark.integration
@pytest.mark.parametrize("limit", [9, 2], ids=["target-met", "retries-ended"])
def test_prune_deletes_the_trials_outside_the_bounds_of_a_phase_with_a_winner(
    tmp_path: Path, limit: int
) -> None:
    """Once a phase publishes a winner, a trial outside its bounds is a loser like any other, also where the failure limit ended the phase's retries."""
    experiment = _experiment(tmp_path, limit=limit, min=0.5, max=1.05)
    assert run_experiment(experiment)["p"].trial_number == 0

    assert _pruned(experiment) == {0: "current winner", 1: None, 2: None}


@pytest.mark.integration
def test_prune_keeps_the_members_outside_the_bounds_of_a_group_that_lacks_a_result(
    tmp_path: Path,
) -> None:
    """Beside a winner, a configuration whose first repeat fell outside a bound and whose second crashed keeps the first one's directory, so once the bound is corrected the retry completes a group that can still be selected."""
    fixed = tmp_path / "fixed"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--arm", type=float)
        parser.add_argument("--seed", type=int)
        args, _ = parser.parse_known_args()
        with Path({str(tmp_path / "launches")!r}).open("a") as log:
            log.write(f"{{args.arm}} {{args.seed}}\\n")
        if (args.arm, args.seed) == (1.0, 2) and not Path({str(fixed)!r}).exists():
            raise SystemExit(1)
        print(f"x={{args.arm}}")
        """,
    )

    def experiment(n_trials: int, **bounds: float) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=n_trials,
            sampler=Sampler(type="grid"),
            search_space={"arm": CategoricalParam(type="categorical", choices=[1.0, 3.0])},
            repeats=Repeats(key="seed", values=[1, 2]),
            gpu_policy="none",
        )
        return make_experiment(
            persistent=tmp_path, trainer=trainer, metric=bounded_metric(**bounds), phases=[phase]
        )

    assert run_experiment(experiment(4, min=2.0))["p"].params == {"arm": 3.0}
    _pruned(experiment(4, min=2.0))

    fixed.touch()
    assert run_experiment(experiment(5))["p"].params == {"arm": 1.0}
    assert _launches(tmp_path) == 5


@pytest.mark.integration
@pytest.mark.parametrize("bound", ["metric", "constraint"])
def test_tightening_a_bound_replaces_a_winner_it_rules_out_without_retraining(
    tmp_path: Path, bound: str
) -> None:
    """A published winner a tightened bound makes infeasible is not replayed: selection reruns over the recorded values and publishes the best trial still inside, with no launch."""
    loose = _experiment(tmp_path, **({} if bound == "metric" else {"memory_max": 100.0}))
    assert run_experiment(loose)["p"].trial_number == 1
    assert _launches(tmp_path) == 3

    # Trial 1 measured x=0.3 and memory 30; only trials 0 and 2 stay inside these bounds.
    tightened = (
        _experiment(tmp_path, min=0.5)
        if bound == "metric"
        else _experiment(tmp_path, memory_max=25.0)
    )
    winner = run_experiment(tightened)["p"]

    assert (winner.trial_number, winner.metric) == (0, 1.0)
    assert _launches(tmp_path) == 3
    rows = read_trial_tables(tightened).phases[0].rows
    assert {row["trial"]: row["state"] for row in rows} == {
        0: "COMPLETE",
        1: "INFEASIBLE",
        2: "COMPLETE",
    }
    assert [trial.number for trial in phase_trials(tightened)] == [0, 1, 2]


@pytest.mark.integration
@pytest.mark.parametrize("bound", ["metric", "constraint"])
@pytest.mark.parametrize("tighten", [True, False], ids=["tighten", "loosen"])
def test_from_phase_requires_reselection_when_bounds_change(
    tmp_path: Path, bound: str, tighten: bool
) -> None:
    """A skipped selection cannot be carried after either direction of a bound edit.

    :param Path tmp_path: Scratch trainer, journal and artifacts.
    :param str bound: Whether the objective or a constraint provides the bound.
    :param bool tighten: Tighten the bounds if true, otherwise loosen them.
    """
    loose = _experiment(tmp_path, **({} if bound == "metric" else {"memory_max": 100.0}))
    tight = (
        _experiment(tmp_path, min=0.5)
        if bound == "metric"
        else _experiment(tmp_path, memory_max=25.0)
    )
    child = Phase(name="q", n_trials=1, inherits=["p"], fixed_overrides={"x": 0}, gpu_policy="none")
    previous, current = (loose, tight) if tighten else (tight, loose)
    previous = previous.model_copy(update={"phases": [*previous.phases, child]})
    current = current.model_copy(update={"phases": [*current.phases, child]})
    original = run_experiment(previous)
    assert original["p"].metric == (0.3 if tighten else 1.0)
    assert _launches(tmp_path) == 4
    generations = _generations_dir(_experiment_dir(previous))
    before = set(generations.iterdir())

    for dry_run in (True, False):
        with pytest.raises(
            ResumeSelectionChangedError, match="Skipped phase 'p' was selected under different"
        ) as refused:
            run_experiment(current, from_phase="q", dry_run=dry_run)
        assert refused.value.remediation == "Run with `--from-phase p`."
    assert _launches(tmp_path) == 4
    assert set(generations.iterdir()) == before

    replay = run_experiment(current, from_phase="p")
    assert replay["p"].metric == (1.0 if tighten else 0.3)
    assert replay["p"].generation_id == original["p"].generation_id
    assert _launches(tmp_path) == 4
    assert run_experiment(current, from_phase="q")["p"] == replay["p"]
    assert _launches(tmp_path) == 4


@pytest.mark.integration
def test_reselecting_a_phase_without_a_ledger_says_that_it_trains_again(tmp_path: Path) -> None:
    """With ``storage: null`` no trial is left to select from, so the step that only reselects in a journal says what it costs here."""
    child = Phase(name="q", n_trials=1, inherits=["p"], fixed_overrides={"x": 0}, gpu_policy="none")

    def experiment(**bounds: float) -> Experiment:
        built = _experiment(tmp_path, **bounds)
        return built.model_copy(update={"storage": None, "phases": [*built.phases, child]})

    run_experiment(experiment())
    assert _launches(tmp_path) == 4

    for dry_run in (True, False):
        with pytest.raises(ResumeSelectionChangedError) as refused:
            run_experiment(experiment(min=0.5), from_phase="q", dry_run=dry_run)
        assert refused.value.remediation == (
            "Run with `--from-phase p`; with `storage: null` it trains again."
        )
    assert run_experiment(experiment(min=0.5), from_phase="p")["p"].metric == 1.0
    assert _launches(tmp_path) == 4 + 4


# Arm a measures 1, 1 and 10 over seeds 1 to 3 and arm b 3 each time: the mean prefers b and
# the median a. Each launch logs its arm and seed.
_REPEATS_TRAINER = """
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--arm", default="a")
parser.add_argument("--seed", type=int, default=0)
args, _ = parser.parse_known_args()
with open({launches!r}, "a") as log:
    log.write(f"{{args.arm}} {{args.seed}}\\n")
print("x=" + str({{"a": {{1: 1, 2: 1, 3: 10}}, "b": {{1: 3, 2: 3, 3: 3}}}}[args.arm].get(args.seed, 0)))
"""


@pytest.mark.integration
def test_a_changed_reducer_reselects_the_recorded_groups_without_retraining(
    tmp_path: Path,
) -> None:
    """``repeats.reduce`` only ranks complete groups, as bounds do: a changed reducer continues the study and publishes the group it ranks first with no launch, and a skipped phase selected under the other reducer must be reselected."""
    trainer = write_trainer(
        tmp_path / "trainer.py", _REPEATS_TRAINER.format(launches=str(tmp_path / "launches"))
    )

    def experiment(reduce: Literal["mean", "median"]) -> Experiment:
        phases = [
            Phase(
                name="p",
                n_trials=6,
                sampler=Sampler(type="grid"),
                search_space={"arm": CategoricalParam(type="categorical", choices=["a", "b"])},
                repeats=Repeats(key="seed", values=[1, 2, 3], reduce=reduce),
                gpu_policy="none",
            ),
            Phase(
                name="q", n_trials=1, inherits=["p"], fixed_overrides={"x": 0}, gpu_policy="none"
            ),
        ]
        return make_experiment(
            persistent=tmp_path, trainer=trainer, metric=bounded_metric(), phases=phases
        )

    assert run_experiment(experiment("mean"))["p"].params == {"arm": "b"}
    assert _launches(tmp_path) == 7

    median = experiment("median")
    with pytest.raises(ResumeSelectionChangedError) as refused:
        run_experiment(median, from_phase="q")
    assert str(refused.value) == (
        "Skipped phase 'p' was selected under repeats.reduce 'mean', not the configured 'median'."
    )
    assert refused.value.remediation == "Run with `--from-phase p`."

    winner = run_experiment(median)["p"]
    assert (winner.params, winner.metric) == ({"arm": "a"}, 1.0)
    assert winner.repeats is not None and winner.repeats["reduce"] == "median"
    # Only q, now inheriting arm a, launched.
    assert _launches(tmp_path) == 8
    assert len(phase_trials(median)) == 6


@pytest.mark.integration
def test_tpe_ranks_trials_outside_the_bounds_behind_every_trial_inside(tmp_path: Path) -> None:
    """TPE keeps each trial's verdict at measurement and leaves the best raw metrics, which break a constraint, out of its good group; a replay of the ledger draws the same next trial."""
    metric = bounded_metric()
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_param_echo_trainer(tmp_path),
        metric=metric,
        constraints=[Constraint(name="floor", extractor=metric.extractor, min=5)],
        n_trials=8,
        max_consecutive_failures=8,
        sampler=Sampler(type="tpe", seed=0, n_startup_trials=4),
    )
    run_experiment(experiment)

    study = addressed_phase_study(experiment)
    measured = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    verdicts = [tuple(trial.system_attrs[_CONSTRAINTS_KEY]) for trial in measured]
    assert verdicts == [(0.0,) if trial.params["x"] >= 5 else (1.0,) for trial in measured]
    feasible = [trial.number for trial in measured if trial.params["x"] >= 5]
    assert 0 < len(feasible) < len(measured)
    below, _ = _split_trials(study, measured, len(feasible), True)
    assert [trial.number for trial in below] == feasible

    phase = experiment.phases[0]
    draws = []
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*does not have constraint values")
        for _ in range(2):
            mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
            draws.append(_suggest_all(mirror.ask(), phase))
    assert draws[0] == draws[1]
