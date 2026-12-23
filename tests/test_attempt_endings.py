"""How an attempt ended, as its lifecycle record says, and the verdict each ending earns."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import NoReturn

import optuna
import pytest
from optuna.trial import FrozenTrial

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine import phase as phase_module
from phasesweep.engine.attempts import _stale_trial_settlement
from phasesweep.engine.cleanup import _recover_study_trials
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import inspect_status
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    TRIAL_OUTCOME_ATTR,
    RecoveredTrialState,
    _parsed_trial_outcome,
    _trial_attempt_dir,
)
from phasesweep.engine.study_policy import _record_reruns
from phasesweep.engine.trial import TrialExecutionError
from phasesweep.errors import PhaseSweepError, ProcessCleanupUncertainError
from phasesweep.evidence.baseline import EVIDENCE_BASELINE_FILE
from phasesweep.runtime.process import (
    ATTEMPT_LIFECYCLE_FILE,
    AttemptEnd,
    read_attempt_lifecycle,
    run_supervised,
    write_attempt_lifecycle,
)
from phasesweep.runtime.reaper import read_proc_starttime
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    make_experiment,
    phase_study,
    phase_trials,
    write_experiment_config,
    write_trainer,
)
from tests.recovery_helpers import (
    fabricate_stale_trial,
    runner_once,
    write_trial_identity,
)


def _outcome(trial: FrozenTrial) -> tuple[str, str | None]:
    """Return a finished trial's count state and recorded cause.

    :param FrozenTrial trial: The trial.
    :return tuple[str, str | None]: ``(state, cause)``.
    """
    parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    return _trial_run_state(trial), None if parsed is None else parsed.cause


def _exec_trainer(tmp_path: Path, body: str, **phase: object) -> Experiment:
    """Build a one-trial persistent experiment whose trainer replaces its shell.

    :param Path tmp_path: Scratch directory.
    :param str body: Trainer script body.
    :param object phase: Default-phase overrides.
    :return Experiment: The experiment.
    """
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_trainer(tmp_path / "trainer.py", body), **phase
    )
    return experiment.model_copy(update={"trial_command": "exec " + experiment.trial_command})


@pytest.mark.parametrize(
    ("command", "env_extra", "cwd", "timeout", "cap", "ending", "return_code"),
    [
        pytest.param("exit 3", {}, None, None, False, "trainer", 3, id="nonzero-exit"),
        pytest.param("exit 75", {}, None, None, False, "trainer", 75, id="trainer-exits-75"),
        pytest.param("kill -9 $$", {}, None, None, False, "trainer", -9, id="own-sigkill"),
        pytest.param("true", {}, "/nonexistent", None, False, "not_started", None, id="bad-cwd"),
        # Exceed the host's aggregate exec limit so the trainer's execve fails with E2BIG.
        pytest.param(
            "true",
            {"BIG": "x" * (os.sysconf("SC_ARG_MAX") + 1)},
            None,
            None,
            False,
            "not_started",
            None,
            id="execve",
        ),
        pytest.param("exec sleep 30", {}, None, 0.5, False, "timed_out", None, id="timeout"),
        pytest.param("exec sleep 30", {}, None, 0.5, True, "cancelled", None, id="deadline-cap"),
        pytest.param(
            "kill -9 $PPID; exec sleep 30", {}, None, None, False, "guardian_lost", None, id="lost"
        ),
    ],
)
def test_each_ending_leaves_its_own_record(
    tmp_path: Path,
    command: str,
    env_extra: dict[str, str],
    cwd: str | None,
    timeout: float | None,
    cap: bool,
    ending: AttemptEnd,
    return_code: int | None,
) -> None:
    """The record names how the attempt ended, and only a trainer's own ending carries a code."""
    with (tmp_path / "stdout.log").open("w") as out, (tmp_path / "stderr.log").open("w") as err:
        run_supervised(
            command,
            env={**os.environ, **env_extra},
            stdout=out,
            stderr=err,
            timeout=None if cap else timeout,
            wallclock_deadline=time.monotonic() + timeout if cap and timeout else None,
            attempt_dir=tmp_path,
            attempt_id="attempt",
            cwd=cwd,
        )
    lifecycle = read_attempt_lifecycle(tmp_path, expected_attempt_id="attempt")
    assert lifecycle is not None
    assert (lifecycle.state, lifecycle.cleanup_confirmed) == ("exited", True)
    assert (lifecycle.ended_by, lifecycle.return_code) == (ending, return_code)


_FINISHED = """
import sys
open(sys.argv[-1], "w").close()
print("x=0.5")
"""
_FAILED = """
import sys
open(sys.argv[-1], "w").close()
sys.exit(1)
"""
_CANCELLED = """
import os, signal, sys, time
open(sys.argv[-1], "w").close()
os.kill(os.getppid(), signal.SIGTERM)
time.sleep(30)
"""
_KILLED = """
import os, signal, sys
open(sys.argv[-1], "w").close()
os.kill(os.getpid(), signal.SIGKILL)
"""


@pytest.mark.parametrize(
    ("body", "damaged", "verdict"),
    [
        pytest.param(_FINISHED, None, "EVIDENCE_PENDING", id="finished-with-baseline"),
        pytest.param(
            _FINISHED, EVIDENCE_BASELINE_FILE, "INTERRUPTED", id="finished-without-baseline"
        ),
        pytest.param(
            _FINISHED,
            ATTEMPT_LIFECYCLE_FILE,
            None,
            id="finished-with-an-unreadable-lifecycle",
        ),
        pytest.param(_FAILED, None, "FAIL", id="failed"),
        pytest.param(_FAILED, ATTEMPT_LIFECYCLE_FILE, None, id="failed-unreadable-lifecycle"),
        pytest.param(_CANCELLED, None, "INTERRUPTED", id="killed-by-its-guardian"),
        pytest.param(_KILLED, None, "FAIL", id="killed-by-another-sender"),
    ],
)
def test_a_shutdown_after_the_trainer_exits_settles_the_trial_as_recovery_would(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    damaged: str | None,
    verdict: RecoveredTrialState | None,
) -> None:
    """Live shutdown and recovery agree on the verdict, or both defer it if the lifecycle cannot be read."""
    started = tmp_path / "started"
    experiment = _exec_trainer(tmp_path, body, n_trials=1, max_consecutive_failures=5)
    experiment = experiment.model_copy(
        update={"trial_command": f"{experiment.trial_command} {started}"}
    )

    def servicing() -> int | None:
        if not started.exists():
            return None
        if damaged is not None:
            for record in tmp_path.rglob(damaged):
                record.write_text("{")
        return signal.SIGINT

    monkeypatch.setattr(phase_module, "servicing_shutdown_signal", servicing)
    execute = phase_module._execute_objective
    verdicts: list[tuple[RecoveredTrialState | None, RecoveredTrialState | None]] = []

    def record_verdicts(run: phase_module._PhaseExecution, trial: optuna.Trial) -> float:
        try:
            return execute(run, trial)
        except (PhaseSweepShutdown, TrialExecutionError) as exc:
            live: RecoveredTrialState | None = (
                None
                if isinstance(exc.__cause__, ProcessCleanupUncertainError)
                else "EVIDENCE_PENDING"
                if isinstance(exc, PhaseSweepShutdown)
                else "INTERRUPTED"
                if isinstance(exc, phase_module._InterruptedTrialError)
                else "FAIL"
            )
            recorded = run.study._storage.get_trial(trial._trial_id)
            projected: RecoveredTrialState | None
            try:
                projected = _stale_trial_settlement(
                    recorded, None, _experiment_dir(run.experiment)
                ).state
            except ProcessCleanupUncertainError:
                projected = None
            verdicts.append((live, projected))
            raise

    monkeypatch.setattr(phase_module, "_execute_objective", record_verdicts)
    with pytest.raises((PhaseSweepShutdown, RuntimeError, PhaseSweepError)):
        run_experiment(experiment)
    assert verdicts == [(verdict, verdict)]

    if body in (_CANCELLED, _KILLED):
        (trial,) = phase_trials(experiment)
        cause = (
            "orchestrator interrupted by SIGINT"
            if body == _CANCELLED
            else "killed by signal 9 (SIGKILL); the kernel's out-of-memory killer is a common sender"
        )
        assert _outcome(trial) == (verdict, cause)

    if damaged == ATTEMPT_LIFECYCLE_FILE:
        with pytest.raises(ProcessCleanupUncertainError, match="Attempt lifecycle record"):
            run_experiment(experiment, dry_run=True)
        with pytest.raises(ProcessCleanupUncertainError, match="attempt lifecycle record"):
            run_experiment(experiment)
        assert phase_trials(experiment)[0].state == optuna.trial.TrialState.RUNNING
        status = inspect_status(experiment, validate_ledger(experiment))
        assert status.unsettled_trials == 1
        assert isinstance(status.refusals["p"], ProcessCleanupUncertainError)


class _Landing:
    """A shutdown raised into a running objective, and the trial its handler left behind."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.live: tuple[phase_module._PhaseExecution, optuna.Trial] | None = None
        self.settled: RecoveredTrialState | None = None
        self.left: FrozenTrial | None = None
        objective = phase_module._objective

        def watched(run: phase_module._PhaseExecution, trial: optuna.Trial) -> float:
            self.live = (run, trial)
            try:
                return objective(run, trial)
            except PhaseSweepShutdown:
                self.left = run.study._storage.get_trial(trial._trial_id)
                raise

        monkeypatch.setattr(phase_module, "_objective", watched)

    def shut_down(self) -> NoReturn:
        """Raise a shutdown here, after noting how recovery would settle the trial's records."""
        assert self.live is not None
        run, trial = self.live
        recorded = run.study._storage.get_trial(trial._trial_id)
        try:
            self.settled = _stale_trial_settlement(
                recorded, None, _experiment_dir(run.experiment)
            ).state
        except ProcessCleanupUncertainError:
            self.settled = None
        raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))

    def outcome(self) -> tuple[str | None, bool]:
        """Return the outcome the handler left recorded, and whether a failure reason is set."""
        assert self.left is not None
        parsed = _parsed_trial_outcome(self.left.user_attrs.get(TRIAL_OUTCOME_ATTR))
        return (
            None if parsed is None else parsed.outcome,
            FAILURE_REASON_ATTR in self.left.user_attrs,
        )


def _training_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings that say what becomes of a trial's finished training."""
    return [
        record.getMessage()
        for record in caplog.records
        if "finished training" in record.getMessage()
        or "cannot be recovered as finished" in record.getMessage()
    ]


@pytest.mark.parametrize("damaged", [None, EVIDENCE_BASELINE_FILE], ids=["baseline", "no-baseline"])
@pytest.mark.parametrize("persistent", [True, False], ids=["persistent", "storage-null"])
def test_a_shutdown_after_a_recorded_success_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    persistent: bool,
    damaged: str | None,
) -> None:
    """A shutdown that lands once a success is recorded leaves that outcome and its reasons alone; only an in-memory study says its result is lost."""
    started = tmp_path / "started"
    if persistent:
        experiment = _exec_trainer(tmp_path, _FINISHED, n_trials=1)
    else:
        experiment = make_experiment(
            workdir=tmp_path / "runs",
            trainer=write_trainer(tmp_path / "trainer.py", _FINISHED),
            n_trials=1,
        )
    experiment = experiment.model_copy(
        update={"trial_command": f"{experiment.trial_command} {started}"}
    )
    landing = _Landing(monkeypatch)
    set_attr = optuna.Trial.set_user_attr

    def record_then_shut_down(trial: optuna.Trial, key: str, value: object) -> None:
        set_attr(trial, key, value)
        outcome = _parsed_trial_outcome(value) if key == TRIAL_OUTCOME_ATTR else None
        if outcome is None or outcome.outcome != "success":
            return
        if damaged is not None:
            for baseline in tmp_path.rglob(damaged):
                baseline.write_text("{")
        # The study has the outcome, but _record_outcome has yet to advance the live phase.
        landing.shut_down()

    monkeypatch.setattr(optuna.Trial, "set_user_attr", record_then_shut_down)
    with pytest.raises((PhaseSweepShutdown, RuntimeError, PhaseSweepError)):
        run_experiment(experiment)
    assert landing.outcome() == ("success", False)
    warnings = _training_warnings(caplog)
    assert [warning for warning in warnings if "cannot be recovered" in warning] == []
    assert any("is lost" in warning for warning in warnings) is not persistent
    assert not any("result is retained" in warning for warning in warnings)


@pytest.mark.integration
def test_a_crash_whose_runner_was_killed_is_recovered_as_a_failure_that_trips_the_streak(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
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
    attempt = stale.user_attrs[ATTEMPT_ID_ATTR]
    attempt_dir = _trial_attempt_dir(stale, _experiment_dir(experiment))
    assert attempt_dir is not None
    deadline = time.monotonic() + 15
    while (
        lifecycle := read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt)
    ) is None or lifecycle.state != "exited":
        assert time.monotonic() < deadline, "the guardian never recorded the exit"
        time.sleep(0.05)
    assert stale.state.name == "RUNNING" and TRIAL_OUTCOME_ATTR not in stale.user_attrs
    # Status shows the unsettled trial and no abort: recovery has yet to record one.
    idle = inspect_status(experiment, validate_ledger(experiment))
    assert idle.unsettled_trials == 1 and "p" not in idle.refusals

    with (
        caplog.at_level(logging.INFO, logger="phasesweep"),
        pytest.raises(PhaseSweepError, match="max_consecutive_failures"),
    ):
        run_experiment(experiment)

    settled = inspect_status(experiment, validate_ledger(experiment))
    assert "previously aborted" in str(settled.refusals["p"])
    (trial,) = phase_trials(experiment)
    assert _outcome(trial) == (
        "FAIL",
        "non-zero exit code 1; stderr: assertion failed in data loader",
    )
    # The trainer's time comes from its lifecycle record, as a recovered success's does.
    assert trial.user_attrs[DURATION_ATTR] == lifecycle.duration_seconds
    # Recovery reports the crash as the trial's own line, noted recovered, not as a warning.
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("p  trial 0")]
    assert line.startswith("p  trial 0  FAIL  ")
    assert line.endswith(
        "  recovered  reason: non-zero exit code 1; stderr: assertion failed in data loader"
    )
    assert all(r.levelno < logging.WARNING for r in caplog.records if "trial 0" in r.getMessage())
    parsed = _parsed_trial_outcome(trial.user_attrs[TRIAL_OUTCOME_ATTR])
    assert parsed is not None and parsed.abort is not None
    assert _record_reruns(phase_study(experiment), None, 5) == []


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
    trial = stale.study.get_trials(deepcopy=False)[stale.number]
    assert _outcome(trial)[0] == "INTERRUPTED"
    lifecycle = read_attempt_lifecycle(stale.attempt_dir, expected_attempt_id="rebooted")
    assert lifecycle is not None and lifecycle.ended_by == "cancelled"
