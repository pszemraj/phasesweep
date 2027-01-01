"""Correcting a metric or constraint bound, or a repeat reducer, re-judges a study's recorded trials without retraining."""

from __future__ import annotations

import logging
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
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsInfeasibleError,
    ResumeSelectionChangedError,
)
from phasesweep.engine.optuna import _suggest_all
from phasesweep.engine.paths import _experiment_dir, _generations_dir
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.reread import mirror_study
from phasesweep.evidence.models import LogRegexExtractor
from tests.conftest import (
    addressed_phase_study,
    bounded_metric,
    count_launches,
    make_experiment,
    phase_trials,
    write_param_echo_trainer,
    write_trainer,
)

# Trial 0 measures x=1.0, trial 1 x=0.3 and trial 2 x=1.1; each also prints its memory use.
_TRAINER = """
import os
from pathlib import Path
trial = os.environ["PHASESWEEP_TRIAL_ID"]
with Path({launches!r}).open("a") as log:
    log.write(trial + "\\n")
print("x=" + {{"0": "1.0", "1": "0.3", "2": "1.1"}}[trial])
print("mem=" + {{"0": "10", "1": "30", "2": "20"}}[trial])
"""


def _experiment(
    tmp_path: Path, *, memory_max: float = 100.0, metric_max: float | None = None
) -> Experiment:
    """Build the same persistent three-trial study under the given bounds.

    :param Path tmp_path: Directory holding the trainer, its launch log, the ledger and runs.
    :param float memory_max: Bound of the ``memory`` constraint, defaults to one every trial meets.
    :param float | None metric_max: ``metric.max``, defaults to none.
    :return Experiment: The experiment.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py", _TRAINER.format(launches=str(tmp_path / "launches"))
    )
    memory = Constraint(
        name="memory",
        extractor=LogRegexExtractor(type="log_regex", pattern=r"mem=(?P<value>[0-9.]+)"),
        max=memory_max,
    )
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=bounded_metric(max=metric_max),
        constraints=[memory],
        n_trials=3,
        max_consecutive_failures=3,
    )


def _prune(experiment: Experiment) -> None:
    """Carry out a confirmed prune.

    :param Experiment experiment: The experiment.
    """
    prune_trial_directories(experiment, planned=lambda plan: None, deleted=lambda path, size: None)


@pytest.mark.integration
def test_loosening_a_bound_publishes_from_the_recorded_trials_and_clears_the_streak_abort(
    tmp_path: Path,
) -> None:
    """Three trials outside metric.max trip the streak abort and a confirmed prune keeps their directories while the phase has no winner; a loosened bound re-judges them, clears the abort and publishes a winner with no launch, and tightening it again restores the abort."""
    launches = tmp_path / "launches"
    tight = _experiment(tmp_path, metric_max=0.0001)
    with pytest.raises(PhaseTrialsInfeasibleError):
        run_experiment(tight)
    assert count_launches(launches) == 3

    pruned = prune_trial_directories(
        tight, planned=lambda plan: None, deleted=lambda path, size: None
    )
    assert [entry.trial for entry in pruned.phases[0].entries if entry.kept] == [0, 1, 2]

    loose = _experiment(tmp_path, metric_max=10.0)
    winner = run_experiment(loose)["p"]
    assert (winner.trial_number, winner.metric) == (1, 0.3)

    with pytest.raises(PhaseAbortRefusedError):
        run_experiment(tight)
    for experiment, state in ((loose, "COMPLETE"), (tight, "INFEASIBLE")):
        rows = read_trial_tables(experiment).phases[0].rows
        assert [row["state"] for row in rows] == [state] * 3
    assert count_launches(launches) == 3


@pytest.mark.integration
def test_prune_keeps_a_parents_trials_outside_the_bounds_while_a_child_awaits_a_corrected_one(
    tmp_path: Path,
) -> None:
    """The bounds are the experiment's, so the one corrected for a child without a winner can give its parent another winner, whose directory a prune in between must have kept."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--arm", type=float)
        parser.add_argument("--scale", type=float, default=1.0)
        args, _ = parser.parse_known_args()
        with Path({str(tmp_path / "launches")!r}).open("a") as log:
            log.write(f"{{args.arm}} {{args.scale}}\\n")
        print(f"x={{args.arm * args.scale}}")
        """,
    )

    def phase(name: str, key: str, choices: list[float], inherits: list[str]) -> Phase:
        return Phase(
            name=name,
            n_trials=2,
            sampler=Sampler(type="grid"),
            search_space={key: CategoricalParam(type="categorical", choices=choices)},
            inherits=inherits,
            gpu_policy="none",
        )

    def experiment(**bounds: float) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            metric=bounded_metric(**bounds),
            phases=[
                phase("parent", "arm", [1.0, 4.0], []),
                phase("child", "scale", [0.25, 0.125], ["parent"]),
            ],
        )

    with pytest.raises(PhaseTrialsInfeasibleError):
        run_experiment(experiment(min=2.0))
    _prune(experiment(min=2.0))

    assert run_experiment(experiment())["parent"].params == {"arm": 1.0}
    # The parent's two trials, and the child's two under each parent winner.
    assert count_launches(tmp_path / "launches") == 6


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
    _prune(experiment(4, min=2.0))

    fixed.touch()
    assert run_experiment(experiment(5))["p"].params == {"arm": 1.0}
    assert count_launches(tmp_path / "launches") == 5


@pytest.mark.integration
def test_tightening_a_bound_replaces_a_winner_it_rules_out_without_retraining(
    tmp_path: Path,
) -> None:
    """A published winner a tightened constraint makes infeasible is not replayed: selection reruns over the recorded values and publishes the best trial still inside, with no launch."""
    launches = tmp_path / "launches"
    assert run_experiment(_experiment(tmp_path))["p"].trial_number == 1

    # Trial 1 used memory 30; only trials 0 and 2 stay inside this bound.
    tightened = _experiment(tmp_path, memory_max=25.0)
    winner = run_experiment(tightened)["p"]

    assert (winner.trial_number, winner.metric) == (0, 1.0)
    assert count_launches(launches) == 3
    rows = read_trial_tables(tightened).phases[0].rows
    assert {row["trial"]: row["state"] for row in rows} == {
        0: "COMPLETE",
        1: "INFEASIBLE",
        2: "COMPLETE",
    }


@pytest.mark.integration
def test_from_phase_requires_reselection_when_bounds_change(tmp_path: Path) -> None:
    """A skipped phase whose bound changed is refused before anything is written, and the named run reselects it without retraining."""
    launches = tmp_path / "launches"
    child = Phase(name="q", n_trials=1, inherits=["p"], fixed_overrides={"x": 0}, gpu_policy="none")

    def chained(memory_max: float) -> Experiment:
        built = _experiment(tmp_path, memory_max=memory_max)
        return built.model_copy(update={"phases": [*built.phases, child]})

    original = run_experiment(chained(100.0))
    generations = _generations_dir(_experiment_dir(chained(100.0)))
    before = set(generations.iterdir())
    current = chained(25.0)

    for dry_run in (True, False):
        with pytest.raises(ResumeSelectionChangedError) as refused:
            run_experiment(current, from_phase="q", dry_run=dry_run)
        assert refused.value.remediation == "Run with `--from-phase p`."
    assert set(generations.iterdir()) == before

    reselected = run_experiment(current, from_phase="p")
    assert (original["p"].metric, reselected["p"].metric) == (0.3, 1.0)
    assert run_experiment(current, from_phase="q")["p"] == reselected["p"]
    assert count_launches(launches) == 4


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
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py", _REPEATS_TRAINER.format(launches=str(launches))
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
    assert count_launches(launches) == 7

    median = experiment("median")
    with pytest.raises(ResumeSelectionChangedError, match="repeats.reduce 'mean'"):
        run_experiment(median, from_phase="q")

    winner = run_experiment(median)["p"]
    assert (winner.params, winner.metric) == ({"arm": "a"}, 1.0)
    # Only q, now inheriting arm a, launched.
    assert count_launches(launches) == 8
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


@pytest.mark.integration
def test_a_removed_constraint_counts_no_changed_outcomes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Its bound is recorded nowhere, so the re-read cannot tell which trials it had rejected."""
    run_experiment(_experiment(tmp_path, memory_max=15))
    caplog.set_level(logging.INFO)

    unconstrained = _experiment(tmp_path).model_copy(update={"constraints": []})
    assert run_experiment(unconstrained)["p"].metric == 0.3

    (line,) = (each for each in caplog.messages if "re-read 3 finished trials" in each)
    assert "changed outcome" not in line


@pytest.mark.integration
def test_a_phase_whose_best_trial_only_breaks_a_constraint_names_that_constraint(
    tmp_path: Path,
) -> None:
    """The best value is inside the metric bound, so naming that bound would send the reader to the wrong one."""
    experiment = _experiment(tmp_path, memory_max=5, metric_max=2.0)
    patient = experiment.phases[0].model_copy(update={"max_consecutive_failures": 9})
    with pytest.raises(NoFeasibleTrialError) as refused:
        run_experiment(experiment.model_copy(update={"phases": [patient]}))

    assert "(best trial 1: constraint 'memory'=30.0 > max=5.0)" in str(refused.value)
