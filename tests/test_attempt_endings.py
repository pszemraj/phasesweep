"""How an attempt ended decides whether its trial is scored, failed or trained again."""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine import phase as phase_module
from phasesweep.engine.cleanup import _recover_study_trials
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    DURATION_ATTR,
    RERUN_OF_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_attempt_dir,
)
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime.process import read_attempt_lifecycle, write_attempt_lifecycle
from phasesweep.runtime.reaper import read_proc_starttime
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from tests.conftest import (
    count_launches,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_trainer,
)
from tests.recovery_helpers import (
    fabricate_stale_trial,
    runner_once,
    write_trial_identity,
)


def _exec_trainer(tmp_path: Path, body: str, **phase: object) -> Experiment:
    """Build a persistent experiment whose trainer replaces its shell, so a signal's sender and target are the trainer's own."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_trainer(tmp_path / "trainer.py", body), **phase
    )
    return experiment.model_copy(update={"trial_command": "exec " + experiment.trial_command})


@pytest.mark.parametrize(
    ("first_launch", "states", "launched"),
    [
        pytest.param("print('x=0.5')", ["COMPLETE"], 1, id="finished"),
        pytest.param("os.kill(os.getpid(), signal.SIGKILL)", ["FAIL", "COMPLETE"], 2, id="oom"),
        pytest.param(
            "os.kill(os.getppid(), signal.SIGTERM); time.sleep(30)",
            ["INTERRUPTED", "COMPLETE"],
            2,
            id="cancelled",
        ),
    ],
)
@pytest.mark.integration
def test_a_shutdown_as_the_trainer_ends_scores_fails_or_reruns_it_by_its_own_ending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_launch: str,
    states: list[str],
    launched: int,
) -> None:
    """A Ctrl-C that meets a trainer as it ends keeps a finished result for the next run, counts another sender's SIGKILL as a failure, and reruns in place only what the shutdown itself stopped."""
    launches = tmp_path / "launches"
    experiment = _exec_trainer(
        tmp_path,
        f"""
        import os, signal, time
        with open({str(launches)!r}, "a") as log:
            log.write("run\\n")
        if len(open({str(launches)!r}).readlines()) == 1:
            {first_launch}
        else:
            print("x=0.5")
        """,
        n_trials=1,
        max_consecutive_failures=5,
    )
    with monkeypatch.context() as shutting_down:
        shutting_down.setattr(
            phase_module,
            "servicing_shutdown_signal",
            lambda: signal.SIGINT if launches.exists() else None,
        )
        with pytest.raises((PhaseSweepShutdown, RuntimeError, PhaseSweepError)):
            run_experiment(experiment)

    if states[0] == "FAIL":
        # A failed random draw runs no second time, so its phase needs a raised target.
        raised = experiment.phases[0].model_copy(update={"n_trials": 2})
        experiment = experiment.model_copy(update={"phases": [raised]})
    assert run_experiment(experiment)["p"].metric == 0.5

    trials = phase_trials(experiment)
    assert [_trial_run_state(trial) for trial in trials] == states
    assert count_launches(launches) == launched
    assert (trials[-1].user_attrs.get(RERUN_OF_ATTR) == 0) is (states[0] == "INTERRUPTED")


@pytest.mark.integration
def test_a_crash_whose_runner_was_killed_is_recovered_as_a_failure_that_trips_the_streak(
    tmp_path: Path,
) -> None:
    """A trainer that exited 1 while its runner was SIGKILLed is recovered as that failure with its trainer time, and ``max_consecutive_failures: 1`` aborts instead of rerunning it."""
    exited = tmp_path / "exited"
    experiment = _exec_trainer(
        tmp_path,
        f"""
        import subprocess, sys
        from pathlib import Path
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
        print("assertion failed in data loader", file=sys.stderr, flush=True)
        Path({str(exited)!r}).touch()
        sys.exit(1)
        """,
        n_trials=3,
        max_consecutive_failures=1,
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    with runner_once(config, exited, timeout=15):
        pass  # killed: the guardian, in a session of its own, still records the exit
    (stale,) = phase_trials(experiment)
    attempt_dir = _trial_attempt_dir(stale, _experiment_dir(experiment))
    assert attempt_dir is not None
    deadline = time.monotonic() + 15
    while (
        lifecycle := read_attempt_lifecycle(
            attempt_dir, expected_attempt_id=stale.user_attrs[ATTEMPT_ID_ATTR]
        )
    ) is None or lifecycle.state != "exited":
        assert time.monotonic() < deadline, "the guardian never recorded the exit"
        time.sleep(0.05)
    assert stale.state.name == "RUNNING" and TRIAL_OUTCOME_ATTR not in stale.user_attrs

    with pytest.raises(PhaseSweepError, match="max_consecutive_failures"):
        run_experiment(experiment)

    (trial,) = phase_trials(experiment)
    assert _trial_run_state(trial) == "FAIL"
    assert trial.user_attrs[TRIAL_OUTCOME_ATTR]["cause"] == (
        "non-zero exit code 1; stderr: assertion failed in data loader"
    )
    assert trial.user_attrs[DURATION_ATTR] == lifecycle.duration_seconds


def test_a_reboot_leaves_its_launching_attempt_interrupted(tmp_path: Path) -> None:
    """An attempt a reboot cut off, still ``launching`` with an identity from another boot, reruns as interrupted, and the live process that now holds its pid and start time is left alone."""
    experiment = make_experiment(persistent=tmp_path, n_trials=1)
    stale = fabricate_stale_trial(experiment, "p", attempt_id="rebooted")
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="rebooted", state="launching")
    # Only the boot id tells this process from the trainer the identity names.
    holder = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        write_trial_identity(
            stale.attempt_dir,
            attempt_id="rebooted",
            pid=holder.pid,
            starttime=read_proc_starttime(holder.pid),
            boot_id="previous-boot",
        )

        _recover_study_trials(stale.study, experiment, "p", confirm=True)

        assert holder.poll() is None
    finally:
        holder.kill()
        holder.wait(timeout=5)
    assert _trial_run_state(stale.study.get_trials(deepcopy=False)[stale.number]) == "INTERRUPTED"
    lifecycle = read_attempt_lifecycle(stale.attempt_dir, expected_attempt_id="rebooted")
    assert lifecycle is not None and lifecycle.ended_by == "cancelled"
