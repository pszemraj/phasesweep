"""A stopped ``phasesweep run`` resumes to what an uninterrupted control run evaluates and publishes.

The interrupted copy runs in a subprocess whose trainer holds a chosen trial in flight until the test sends SIGINT to the run's process group, or SIGKILL to the runner alone, which leaves the trainer for the next run to wait for.
"""

from __future__ import annotations

import logging
import signal
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Repeats, Sampler
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.optuna import _draw_positions
from phasesweep.engine.read import read_result
from phasesweep.engine.state import (
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    _finished_trials,
    _trial_interrupted,
)
from phasesweep.engine.study_policy import _load_phase_policy_state
from tests.conftest import (
    addressed_phase_study,
    cut_trial_at_phase_deadline,
    invoke_cli,
    killed_while_training,
    phase_trials,
)
from tests.plan_helpers import most_launches
from tests.recovery_helpers import RerunHarness

pytestmark = pytest.mark.integration

_LR = FloatParam(type="float", low=1e-5, high=1e-2, log=True)
_WEIGHT_DECAY = FloatParam(type="float", low=0.0, high=0.3)
_DROPOUT = FloatParam(type="float", low=0.0, high=0.3)


def _finished_draws(trials: list[optuna.trial.FrozenTrial]) -> dict[int, dict[str, object]]:
    """Map each draw position to the params its COMPLETE trial evaluated."""
    positions = _draw_positions(trials)
    return {
        positions[t.number]: t.params for t in trials if t.state == optuna.trial.TrialState.COMPLETE
    }


def _assert_matches_control(
    harness: RerunHarness, experiment: Experiment, phase: Phase
) -> list[int]:
    """Require the resumed experiment to have evaluated and published what one uninterrupted run does.

    Every interrupted trial has exactly one rerun, in its own directory, and counts as no failure.

    :return list[int]: The interrupted trial numbers.
    """
    harness.release()
    control = harness.experiment("control", phase)
    run_experiment(control)
    trials, controls = phase_trials(experiment), phase_trials(control)
    assert _finished_draws(trials) == _finished_draws(controls)
    interrupted = [t.number for t in trials if _trial_interrupted(t)]
    sources = {
        t.number: t.user_attrs[RERUN_OF_ATTR] for t in trials if RERUN_OF_ATTR in t.user_attrs
    }
    assert sorted(sources.values()) == interrupted
    for rerun, source in sources.items():
        assert trials[rerun].user_attrs[TRIAL_DIR_ATTR] == trials[source].user_attrs[TRIAL_DIR_ATTR]
    assert "WAITING" not in {t.state.name for t in trials}
    assert len(_finished_trials(trials)) == phase.n_trials
    study = addressed_phase_study(experiment)
    assert _load_phase_policy_state(study, experiment).consecutive_failures == 0
    _, (winner,) = read_result(experiment)
    _, (expected,) = read_result(control)
    assert winner is not None and expected is not None
    repeat_key = None if phase.repeats is None else phase.repeats.key
    assert {k: v for k, v in winner.params.items() if k != repeat_key} == {
        k: v for k, v in expected.params.items() if k != repeat_key
    }
    assert winner.metric == expected.metric
    assert winner.incomplete is False
    return interrupted


def test_grid_reruns_points_interrupted_by_sigint_and_sigkill(harness: RerunHarness) -> None:
    """A parallel grid stopped by SIGINT, then by SIGKILL, covers every point once, as one uninterrupted run does."""
    phase = Phase(
        name="p",
        n_trials=6,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        sampler=Sampler(type="grid", seed=0),
        search_space={
            "model.n_layers": CategoricalParam(type="categorical", choices=[4, 8]),
            "optimizer.lr": CategoricalParam(type="categorical", choices=[1e-4, 3e-4, 1e-3]),
        },
    )
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)

    # The gate counts launches. One trial finishes before the first signal, which stops two others.
    # Their reruns hold both slots at the second and finish after their run is killed.
    for launches, sig in ((1, 2), signal.SIGINT), ((3, 4), signal.SIGKILL):
        for launch in launches:
            (harness.gate / f"hold-{launch}").touch()
        reached = [harness.gate / f"reached-{launch}" for launch in launches]
        harness.interrupt_when(
            config,
            lambda paths=reached: all(path.exists() for path in paths),
            sig,
            waiting_for=f"launches {launches} started",
        )
    harness.release()
    harness.complete(config)

    interrupted = _assert_matches_control(harness, experiment, phase)
    assert len(interrupted) == 2 and max(interrupted) == 2
    done = [t.params for t in phase_trials(experiment) if t.state.name == "COMPLETE"]
    assert len(done) == len({tuple(sorted(params.items())) for params in done}) == 6


def test_seeded_random_repeats_rerun_a_chain_of_interruptions(harness: RerunHarness) -> None:
    """A rerun interrupted again gets its own rerun, and every repeat group completes as in the control."""
    phase = Phase(
        name="p",
        n_trials=6,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=4),
        search_space={"optimizer.lr": _LR},
        repeats=Repeats(key="seed", values=[0, 1]),
    )
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)

    harness.interrupt(config, 2, signal.SIGINT)
    harness.interrupt(config, 3, signal.SIGTERM)
    harness.complete(config)

    assert _assert_matches_control(harness, experiment, phase) == [2, 3]


@pytest.mark.parametrize(
    ("sampler", "space", "topped", "n_trials", "first", "second"),
    [
        # Trial 1 is inside the three startup draws; trial 5 is position 4, after them.
        pytest.param(
            Sampler(type="tpe", seed=3, n_startup_trials=3),
            {"optimizer.lr": _LR, "optimizer.weight_decay": _WEIGHT_DECAY},
            4,
            8,
            1,
            5,
            id="tpe",
        ),
        # Two floats give popsize 6: trial 3 is mid-generation 0, and trial 8 is
        # position 7, the trial that tells generation 0.
        pytest.param(
            Sampler(type="cmaes", seed=3),
            {"optimizer.weight_decay": _WEIGHT_DECAY, "model.dropout": _DROPOUT},
            6,
            10,
            3,
            8,
            id="cmaes",
        ),
    ],
)
def test_model_samplers_resume_real_runs_exactly(
    harness: RerunHarness,
    sampler: Sampler,
    space: dict[str, FloatParam],
    topped: int,
    n_trials: int,
    first: int,
    second: int,
) -> None:
    """TPE and CMA-ES stopped by SIGINT, finished, given a higher target and stopped by SIGKILL draw and publish what one uninterrupted run of that target does."""
    phase = Phase(
        name="p", n_trials=n_trials, gpu_policy="none", sampler=sampler, search_space=space
    )
    short = harness.experiment("interrupted", phase.model_copy(update={"n_trials": topped}))
    harness.interrupt(harness.config(short), first, signal.SIGINT)
    harness.complete(harness.config(short))
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)
    harness.interrupt(config, second, signal.SIGKILL)
    harness.release()
    harness.complete(config)

    assert _assert_matches_control(harness, experiment, phase) == [first]


def test_phase_deadline_interrupts_a_trial_that_reruns_once_the_phase_continues(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trial the phase deadline cut reruns first when the phase continues, and an accepted partial result replays until its target is raised."""
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        timeout_seconds_per_phase=600.0,
        sampler=Sampler(type="random", seed=5),
        search_space={"optimizer.lr": _LR},
    )
    reached = harness.gate / "reached-1"

    refused = harness.experiment("refused", phase)
    (harness.gate / "hold-1").touch()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=reached)
    with pytest.raises(TimeoutError):
        run_experiment(refused)
    assert killed_while_training(cut)
    harness.release()
    run_experiment(refused)
    assert _assert_matches_control(harness, refused, phase) == [1]

    partial = phase.model_copy(update={"allow_incomplete_on_timeout": True})
    accepted = harness.experiment("accepted", partial)
    (harness.gate / "hold-1").touch()
    reached.unlink()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=reached)
    assert run_experiment(accepted)["p"].completion["incomplete"] is True
    assert killed_while_training(cut)
    harness.release()
    # The same target replays the accepted partial and schedules nothing.
    run_experiment(accepted)
    assert len(phase_trials(accepted)) == 2
    raised = harness.experiment("accepted", partial.model_copy(update={"n_trials": 4}))
    run_experiment(raised)
    assert phase_trials(raised)[2].user_attrs[RERUN_OF_ATTR] == 1
    assert len(_finished_trials(phase_trials(raised))) == 4


def test_a_lowered_target_counts_only_the_reruns_it_launches(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """Two parallel trials stopped by SIGINT under a target then lowered to one: the preview counts the one rerun the run launches, and the other trial keeps its queued rerun and its directory for a raised target."""
    phase = Phase(
        name="p",
        n_trials=4,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        sampler=Sampler(type="random", seed=0),
        search_space={"optimizer.lr": _LR},
    )
    experiment = harness.experiment("lowered", phase)
    config = harness.config(experiment)
    reached = [harness.gate / f"reached-{trial}" for trial in (0, 1)]
    for trial in (0, 1):
        (harness.gate / f"hold-{trial}").touch()
    harness.interrupt_when(
        config,
        lambda: all(path.exists() for path in reached),
        signal.SIGINT,
        waiting_for="trials 0 and 1 started",
    )
    harness.release()
    lowered = harness.experiment("lowered", phase.model_copy(update={"n_trials": 1}))
    caplog.set_level(logging.INFO)

    run_experiment(lowered, dry_run=True)
    assert most_launches(caplog, "p") == 1
    run_experiment(lowered)

    trials = phase_trials(lowered)
    assert [(t.state.name, t.user_attrs.get(RERUN_OF_ATTR)) for t in trials] == [
        ("FAIL", None),
        ("FAIL", None),
        ("COMPLETE", 0),
        ("WAITING", 1),
    ]
    assert Path(trials[1].user_attrs[TRIAL_DIR_ATTR]).is_dir()


def test_status_tells_a_killed_run_from_a_live_one(harness: RerunHarness) -> None:
    """Status says that no run is active after a killed run, that one is while another process holds the lock, and neither once a run recovered."""
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"model.n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
    )
    experiment = harness.experiment("killed", phase)
    config = harness.config(experiment)

    harness.interrupt(config, 0, signal.SIGKILL)

    assert [t.state.name for t in phase_trials(experiment)] == ["RUNNING"]
    # A changed reading setting has a pending re-read to announce as well.
    command = ["status", str(config), "--set", 'metric.extractor.split="test"']
    killed = invoke_cli(command).output
    with _experiment_lock(experiment):
        live = invoke_cli(command).output
    harness.release()
    harness.complete(config)
    recovered = invoke_cli(command).output

    views = (killed, live, recovered)
    assert ["No run is active" in view for view in views] == [True, False, False]
    assert ["Another phasesweep process" in view for view in views] == [False, True, False]
    # The re-read's command would start a second run beside the active one.
    assert "phasesweep run" not in live
