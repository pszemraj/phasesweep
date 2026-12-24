"""A run waits for the trainers a killed run left running and keeps what they measure."""

from __future__ import annotations

import signal

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import FloatParam, Sampler
from phasesweep.engine.errors import PhaseTimeoutError
from phasesweep.engine.optuna import _trial_run_state
from tests.conftest import phase_trials
from tests.recovery_helpers import RerunHarness

pytestmark = pytest.mark.integration

_WAITING = "left by an earlier run; waiting for its result"
_PHASE = Phase(
    name="p",
    n_trials=2,
    gpu_policy="none",
    sampler=Sampler(type="random", seed=0),
    search_space={"optimizer.lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
)


def _launches(harness: RerunHarness) -> int:
    """Count the trainings started so far."""
    return len(list((harness.gate / "launches").glob("*/*")))


def test_two_live_trainers_are_waited_for_and_scored(harness: RerunHarness) -> None:
    """Two parallel trainers that outlived their killed run finish under the next one, which names each and trains only what is left."""
    phase = _PHASE.model_copy(update={"n_trials": 3, "n_jobs": 2, "allow_no_gpu_isolation": True})
    experiment = harness.experiment("killed", phase)
    config = harness.config(experiment)
    reached = [harness.gate / f"reached-{trial}" for trial in (0, 1)]
    for trial in (0, 1):
        (harness.gate / f"hold-{trial}").touch()
    harness.interrupt_when(
        config,
        lambda: all(path.exists() for path in reached),
        signal.SIGKILL,
        waiting_for="trials 0 and 1 started",
    )

    run = harness.spawn(config)
    while harness.log.read_text().count(_WAITING) < 2:
        assert run.poll() is None, harness.log.read_text()
    harness.release()

    assert run.wait(timeout=60) == 0, harness.log.read_text()
    assert [_trial_run_state(trial) for trial in phase_trials(experiment)] == ["COMPLETE"] * 3
    assert _launches(harness) == 3


def test_a_ctrl_c_during_the_wait_stops_the_trainer_and_the_trial_reruns(
    harness: RerunHarness,
) -> None:
    """Ctrl-C while a run waits stops the trainer and records its trial at once, and the next run reruns it."""
    experiment = harness.experiment("killed", _PHASE)
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)

    harness.interrupt_when(
        config,
        lambda: _WAITING in harness.log.read_text(),
        signal.SIGINT,
        waiting_for="the wait for trial 0",
    )

    log = harness.log.read_text()
    assert "Interrupted (SIGINT): no trial of this run is running." in log
    assert "was stopped" in log
    assert [_trial_run_state(trial) for trial in phase_trials(experiment)] == ["INTERRUPTED"]
    harness.complete(config)
    assert _launches(harness) == 3


@pytest.mark.parametrize("budget", ["timeout_seconds_per_trial", "timeout_seconds_per_run"])
def test_the_wait_ends_at_the_trials_timeout_or_the_runs_deadline(
    harness: RerunHarness, budget: str
) -> None:
    """A trainer that hangs does not hold the next run past its trial's timeout, which nothing enforced since the kill, or past the run's deadline."""
    experiment = harness.experiment("killed", _PHASE)
    harness.interrupt(harness.config(experiment), 0, signal.SIGKILL)

    if budget == "timeout_seconds_per_run":
        with pytest.raises(PhaseTimeoutError, match=budget):
            run_experiment(experiment.model_copy(update={budget: 2.0}))
        run_experiment(experiment)
    else:
        phase = _PHASE.model_copy(update={budget: 5.0})
        harness.complete(harness.config(harness.experiment("killed", phase)))

    states = [_trial_run_state(trial) for trial in phase_trials(experiment)]
    assert states == ["INTERRUPTED", "COMPLETE", "COMPLETE"]
    assert _launches(harness) == 3


def test_a_trainer_past_a_lowered_target_is_stopped(harness: RerunHarness) -> None:
    """The run does not wait for a trial the lowered target has no slot for, and publishes the winner it has."""
    config = harness.config(harness.experiment("killed", _PHASE))
    harness.interrupt(config, 1, signal.SIGKILL)
    lowered = harness.experiment("killed", _PHASE.model_copy(update={"n_trials": 1}))

    assert run_experiment(lowered)["p"].trial_number == 0

    assert _trial_run_state(phase_trials(lowered)[1]) == "INTERRUPTED"
    assert _launches(harness) == 2
