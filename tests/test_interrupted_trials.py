"""Interrupted trials: the one outcome label, what stale recovery records, how they are counted, and their reruns."""

from __future__ import annotations

import csv
import errno
import fcntl
import logging
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import optuna
import pytest
from optuna.distributions import IntDistribution

import phasesweep.engine.attempts as attempts_module
import phasesweep.runtime.reaper as reaper
from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine import phase as phase_module
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _PreflightCleanupReport,
    _record_stale_trial_outcome,
    _stale_trial_settlement,
)
from phasesweep.engine.cleanup import RecoveryPass
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
)
from phasesweep.engine.optuna import (
    _trial_run_state,
)
from phasesweep.engine.paths import (
    _attempts_dir,
    _experiment_dir,
    _last_successful_generation_path,
    _phase_dir,
    _trial_dir_for,
)
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.run import TerminalReport
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
    _trial_attempt_dir,
    _trial_interrupted,
)
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.process import read_attempt_lifecycle, write_attempt_lifecycle
from phasesweep.runtime.reaper import read_boot_id
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from phasesweep.runtime.terminal import REPORT_LOGGER
from tests.conftest import (
    add_synthetic_trial,
    addressed_phase_study,
    make_experiment,
    phase_trials,
    trial_outcome,
    use_guardian_timing,
    write_experiment_config,
    write_trainer,
)
from tests.recovery_helpers import write_trial_identity
from tests.tracking_helpers import (
    SwitchableWandb,
    remote_mlflow_example,
    switchable_wandb,
    wandb_objective_experiment,
)


def _abort(sequence: int) -> JsonObject:
    """Build a well-formed abort record for the outcome at ``sequence``.

    :param int sequence: Completion sequence of the outcome that trips it.
    :return JsonObject: The abort record.
    """
    return {
        "schema_version": 1,
        "completion_sequence": sequence,
        "trial_target": 4,
        "policy": "max_consecutive_failures",
        "cause": "two consecutive failures",
    }


def _running_trial(study: optuna.Study, outcome: JsonObject | None) -> optuna.trial.FrozenTrial:
    """Leave one RUNNING trial in ``study``, optionally with an outcome its objective recorded.

    :param optuna.Study study: Study to add the trial to.
    :param JsonObject | None outcome: Recorded outcome, or ``None`` for none.
    :return optuna.trial.FrozenTrial: The RUNNING trial.
    """
    trial = study.ask()
    if outcome is not None:
        trial.set_user_attr(TRIAL_OUTCOME_ATTR, outcome)
    return study._storage.get_trial(trial._trial_id)


def _finished(study: optuna.Study, sequence: int, outcome: str) -> None:
    """Add a terminal trial carrying ``outcome`` at ``sequence``.

    :param optuna.Study study: Study to add the trial to.
    :param int sequence: Completion sequence.
    :param str outcome: Outcome label.
    """
    state = (
        optuna.trial.TrialState.COMPLETE if outcome == "success" else optuna.trial.TrialState.FAIL
    )
    add_synthetic_trial(
        study,
        state=state,
        value=0.0 if outcome == "success" else None,
        user_attrs={TRIAL_OUTCOME_ATTR: trial_outcome(sequence, outcome)},
    )


@pytest.mark.parametrize("holder", ["peer", "itself"])
def test_recovery_refuses_duplicate_sequences_without_erasing_outcomes(holder: str) -> None:
    """Disputed completion order leaves both saved measurements and aborts intact."""
    experiment = make_experiment(max_consecutive_failures=2)
    study = optuna.create_study(study_name="example::p")
    _finished(study, 1, "failure")
    failed = _running_trial(study, trial_outcome(2, "failure", cause="exit 1", abort=_abort(2)))
    succeeded = _running_trial(study, trial_outcome(2, "success", metric=4.0))
    pending = _running_trial(study, None) if holder == "peer" else failed
    before = [trial.user_attrs for trial in study.get_trials()]
    with pytest.raises(
        StudySchemaMismatchError,
        match="Study 'example::p' holds records this PhaseSweep cannot use",
    ):
        _record_stale_trial_outcome(
            study,
            pending,
            "failure",
            cause="crashed",
            policy=(experiment.phases[0], experiment),
        )
    assert [trial.user_attrs for trial in study.get_trials()] == before
    assert all(trial.state == optuna.trial.TrialState.RUNNING for trial in (failed, succeeded))


def _interrupted(number_of_params: int = 0) -> optuna.trial.FrozenTrial:
    """Build an interrupted trial template, as stale recovery leaves one.

    :param int number_of_params: How many of the params ``a``, ``b`` it recorded.
    :return optuna.trial.FrozenTrial: A FAIL trial whose outcome is ``interrupted``.
    """
    names = ["a", "b"][:number_of_params]
    return optuna.trial.create_trial(
        state=optuna.trial.TrialState.FAIL,
        params={name: 1 for name in names},
        distributions={name: IntDistribution(0, 3) for name in names},
        system_attrs={"grid_id": 4},
        user_attrs={TRIAL_OUTCOME_ATTR: trial_outcome(1, "interrupted")},
    )


_SIGINT_CAUSE = "stopped by SIGINT"


def _cause(trial: optuna.trial.FrozenTrial) -> str | None:
    """Return the cause a trial's outcome record carries.

    :param optuna.trial.FrozenTrial trial: Trial whose record is read.
    :return str | None: The recorded cause, or ``None`` without a record.
    """
    parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    return None if parsed is None else parsed.cause


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_parallel_shutdown_returns_control_to_the_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scheduler can release its locks after SIGINT and workers stop the batch before launch."""
    experiment = make_experiment(
        persistent=tmp_path, n_jobs=2, n_trials=10, gpu_policy="none", allow_no_gpu_isolation=True
    )
    optimize = optuna.Study.optimize
    handler_returned = False

    def interrupt_scheduler(
        study: optuna.Study, objective: Callable[[optuna.Trial], float], **options: object
    ) -> None:
        # Model a signal inside the scheduler without holding real future locks
        # that would strand the test process if the handler unwound this frame.
        nonlocal handler_returned
        os.kill(os.getpid(), signal.SIGINT)
        handler_returned = True
        optimize(study, objective, **options)

    monkeypatch.setattr(optuna.Study, "optimize", interrupt_scheduler)
    with pytest.raises(PhaseSweepShutdown) as stopped:
        run_experiment(experiment)
    assert handler_returned
    assert stopped.value.code == 130
    assert stopped.value.report.cleanup_confirmed and not stopped.value.report.child_pgids
    trials = phase_trials(experiment)
    assert len(trials) < 10
    assert all(_cause(trial) == _SIGINT_CAUSE for trial in trials)
    assert all(ATTEMPT_ID_ATTR not in trial.user_attrs for trial in trials)


@pytest.mark.integration
@pytest.mark.signals_own_pid
@pytest.mark.parametrize("trainer_return_code", [0, 1])
def test_a_shutdown_waits_for_parallel_workers_to_record_their_own_trials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    trainer_return_code: int,
) -> None:
    """A signal during Optuna's final join lets each worker record its interruption before reconciliation reaps."""
    reached = tmp_path / "reached"
    reached.mkdir()
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, signal, sys, time
        from pathlib import Path
        signal.signal(signal.SIGTERM, lambda *_: sys.exit({trainer_return_code}))
        print("x=0.25", flush=True)
        Path({str(reached)!r}, os.environ["PHASESWEEP_TRIAL_ID"]).touch()
        time.sleep(60)
        """,
    )
    exp = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        timeout_seconds_per_trial=60.0,
    )
    exp = exp.model_copy(update={"trial_command": "exec " + exp.trial_command})
    record_outcome = phase_module._record_outcome

    def slow_interruption(
        run: phase_module._PhaseExecution,
        trial: optuna.Trial,
        outcome: str,
        *,
        cause: str | None = None,
        fatal_policy: str | None = None,
    ) -> None:
        # Holds each worker past the moment a reconciliation that did not wait would reap.
        if outcome == "interrupted":
            time.sleep(1.0)
        record_outcome(run, trial, outcome, cause=cause, fatal_policy=fatal_policy)

    monkeypatch.setattr(phase_module, "_record_outcome", slow_interruption)

    def interrupt_once_both_trainers_run() -> None:
        deadline = time.monotonic() + 30.0
        while len(list(reached.iterdir())) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=interrupt_once_both_trainers_run, daemon=True)
    caplog.set_level(logging.INFO, logger="phasesweep")
    sender.start()
    with pytest.raises(PhaseSweepShutdown) as stopped:
        run_experiment(exp)
    sender.join(timeout=5.0)

    assert stopped.value.report.cleanup_confirmed
    assert len(stopped.value.report.child_pgids) == 2
    trials = phase_trials(exp)
    assert [_trial_run_state(trial) for trial in trials] == ["INTERRUPTED", "INTERRUPTED"]
    assert [_cause(trial) for trial in trials] == [_SIGINT_CAUSE, _SIGINT_CAUSE]
    with (_phase_dir(exp, "p") / "trials.csv").open(newline="") as handle:
        assert [row[f"user_attr:{FAILURE_REASON_ATTR}"] for row in csv.DictReader(handle)] == [
            _SIGINT_CAUSE,
            _SIGINT_CAUSE,
        ]
    (table,) = read_trial_tables(exp).phases
    assert [row["reason"] for row in table.rows] == [_SIGINT_CAUSE, _SIGINT_CAUSE]
    assert "the trainer received only" not in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize(
    "cancellation",
    ["intent-write-fails", "completed-before-cancellation", "handles-term", "ignores-term"],
)
@pytest.mark.parametrize("procfs_available", [True, False], ids=["procfs", "no-procfs"])
def test_guardian_cancellation_preserves_evidence_and_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancellation: str,
    procfs_available: bool,
) -> None:
    """Guardians reap cancelled children without procfs and retain leases when intent cannot persist."""
    from phasesweep.runtime import process

    trainer_completed = cancellation == "completed-before-cancellation"
    intent_write_fails = cancellation == "intent-write-fails"
    cancelled = cancellation in {"handles-term", "ignores-term"}
    started, release, failed, signalled = (
        tmp_path / name for name in ("started", "release", "failed", "signalled")
    )
    publish = tmp_path / "publish"
    publication_timer: threading.Timer | None = None
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import signal, time
        from pathlib import Path
        def terminate(*_):
            Path({str(signalled)!r}).touch()
            if {cancelled!r}:
                raise SystemExit(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN if {cancellation == "ignores-term"!r} else terminate)
        Path({str(started)!r}).touch()
        while not Path({str(release)!r}).exists():
            time.sleep(0.01)
        """,
    )
    use_guardian_timing(
        monkeypatch,
        tmp_path,
        settle_seconds=0.2,
        term_grace_seconds=0.2,
        patch=f"""
        import time
        from pathlib import Path
        original = guardian.write_lifecycle_record
        def fail_intent(path: Path, *, schema_version: int, attempt_id: str, state: str, ended_by: str | None, return_code: int | None, cleanup_confirmed: bool | None, duration_seconds: float | None) -> None:
            if state == "terminating" and {intent_write_fails!r}:
                Path({str(failed)!r}).touch()
                raise OSError("intent write unavailable")
            if state == "exited" and {trainer_completed!r}:
                Path({str(failed)!r}).touch()
                while not Path({str(publish)!r}).exists():
                    time.sleep(0.01)
            original(path, schema_version=schema_version, attempt_id=attempt_id, state=state, ended_by=ended_by, return_code=return_code, cleanup_confirmed=cleanup_confirmed, duration_seconds=duration_seconds)
        guardian.write_lifecycle_record = fail_intent
        if not {procfs_available!r}:
            def no_procfs(path):
                raise FileNotFoundError(path)
            guardian.os.scandir = no_procfs
        """,
    )
    process.write_attempt_lifecycle(tmp_path, attempt_id="held-lease", state="launching")
    lease = tmp_path / "gpu.lock"
    with lease.open("w") as held, (tmp_path / "guardian.log").open("w") as output:
        fcntl.flock(held, fcntl.LOCK_EX)
        guardian, pgid, ack_write, status_read = process._spawn_blocked_supervisor(
            stdout=output,
            stderr=output,
            held_lock_fds=(held.fileno(),),
            lifecycle_args=(str(tmp_path), "held-lease", str(time.monotonic())),
            label="trial",
        )
    try:
        process._write_all(
            ack_write,
            process._supervisor.encode_launch_payload(
                "exec " + shlex.join([sys.executable, str(trainer)]), os.environ.copy(), None
            ),
        )
        os.close(ack_write)
        ack_write = -1
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            assert guardian.poll() is None
            time.sleep(0.01)
        assert started.exists()
        if trainer_completed:
            release.touch()
        else:
            guardian.send_signal(signal.SIGTERM)
        if cancelled:
            assert guardian.wait(timeout=5) == -signal.SIGTERM
            assert signalled.exists() is (cancellation == "handles-term")
        else:
            while not failed.exists() and time.monotonic() < deadline:
                assert guardian.poll() is None
                time.sleep(0.01)
            assert failed.exists()
            assert guardian.poll() is None
            assert reaper._supervisor.group_alive(pgid) is not trainer_completed
            with lease.open("w") as contender, pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if trainer_completed:
                publication_timer = threading.Timer(0.2, publish.touch)
                publication_timer.start()
                assert reaper._terminate_process_groups(
                    (pgid,), grace_seconds=1.0, guardians={pgid: guardian}
                ) == {pgid: True}
                lifecycle = read_attempt_lifecycle(tmp_path, expected_attempt_id="held-lease")
                assert lifecycle is not None and lifecycle.state == "exited"
                assert lifecycle.return_code == 0
            else:
                release.touch()
            assert guardian.wait(timeout=5) == 0
            assert not signalled.exists()
        with lease.open("w") as contender:
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lifecycle = read_attempt_lifecycle(tmp_path, expected_attempt_id="held-lease")
        assert lifecycle is not None and lifecycle.state == "exited"
        assert (lifecycle.ended_by, lifecycle.return_code) == (
            ("cancelled", None) if cancelled else ("trainer", 0)
        )
        assert lifecycle.cleanup_confirmed
        assert not reaper._supervisor.group_alive(pgid)
    finally:
        release.touch()
        publish.touch()
        if publication_timer is not None:
            publication_timer.cancel()
            publication_timer.join()
        if ack_write >= 0:
            os.close(ack_write)
        os.close(status_read)
        reaper._terminate_process_groups((pgid,), grace_seconds=0.1)
        if guardian.poll() is None:
            guardian.kill()
        guardian.wait(timeout=5)
        process._unregister(pgid)


def _recovery_preview(experiment: Experiment) -> str:
    """Return the one line a recovery preview prints for the phase's stale trial."""
    recovery = RecoveryPass(experiment, confirm=False)
    recovery.registry()
    recovery.settle("p", addressed_phase_study(experiment))
    assert recovery.report.inspection_messages is not None
    (line,) = recovery.report.inspection_messages.values()
    return line


@pytest.mark.integration
@pytest.mark.parametrize("completed", [True, False], ids=["finished", "running"])
def test_completed_orphan_evidence_survives_runner_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: bool
) -> None:
    """A hard runner exit lets a finished trainer keep its result, as the recovery preview says while its guardian lives to record the exit, and reruns live work once."""
    release = tmp_path / "release"
    started = tmp_path / "started"
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import time
        from pathlib import Path
        launches = Path({str(launches)!r})
        first = not launches.exists()
        with launches.open("a") as handle:
            handle.write("launch\\n")
        if first:
            Path({str(started)!r}).touch()
            while not Path({str(release)!r}).exists():
                time.sleep(0.02)
        print("x=1.0", flush=True)
        """,
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=1)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    command = [
        sys.executable,
        "-c",
        "import sys; from phasesweep import load_experiment, run_experiment; "
        "run_experiment(load_experiment(sys.argv[1]))",
        str(config),
    ]
    identity = None
    output_path = tmp_path / "runner.log"
    with output_path.open("w") as output:
        runner = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10
            while not started.exists():
                assert runner.poll() is None and time.monotonic() < deadline, (
                    output_path.read_text()
                )
                time.sleep(0.02)
            (trial,) = phase_trials(experiment)
            attempt_dir = _trial_attempt_dir(trial, _experiment_dir(experiment))
            attempt_id = trial.user_attrs[ATTEMPT_ID_ATTR]
            assert attempt_dir is not None
            assert isinstance(attempt_id, str)
            identity = reaper.read_stale_process_identity(
                attempt_dir, expected_attempt_id=attempt_id
            )
            runner.kill()
            runner.wait(timeout=5)
            state = f"its processes are still running (process group {identity.pgid})"
            stops = f"Trial 0 of phase 'p': {state}; --confirm stops them"
            assert _recovery_preview(experiment) == (
                f"{stops}, but its result is kept if it finishes first."
            )
            if completed:
                release.touch()
                deadline = time.monotonic() + 10
                while True:
                    lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_id)
                    if lifecycle is not None and lifecycle.state == "exited":
                        break
                    assert time.monotonic() < deadline, output_path.read_text()
                    time.sleep(0.02)
                assert lifecycle.return_code == 0
            else:
                # Remove the test's own guardian to exercise the direct group fallback.
                guardian_pid = identity.guardian_pid
                os.kill(guardian_pid, signal.SIGKILL)
                deadline = time.monotonic() + 5
                while reaper.is_same_live_process(guardian_pid, identity.guardian_starttime):
                    assert time.monotonic() < deadline, "guardian still owns cleanup"
                    time.sleep(0.02)
                assert _recovery_preview(experiment) == f"{stops}."
                original_intent = attempts_module._record_recovery_interruption

                def stop_at_intent(study: optuna.Study, stale: optuna.trial.FrozenTrial) -> None:
                    original_intent(study, stale)
                    raise KeyboardInterrupt

                with monkeypatch.context() as interrupted:
                    interrupted.setattr(
                        attempts_module, "_record_recovery_interruption", stop_at_intent
                    )
                    with pytest.raises(KeyboardInterrupt):
                        run_experiment(experiment)
                (pending,) = phase_trials(experiment)
                assert pending.state == optuna.trial.TrialState.RUNNING
                assert pending.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "interrupted"
                assert reaper._supervisor.group_alive(identity.pgid)

            assert run_experiment(experiment)["p"].metric == 1.0
            recovered = phase_trials(experiment)
            assert not reaper._supervisor.group_alive(identity.pgid)
            assert launches.read_text().splitlines() == ["launch"] * (1 if completed else 2)
            if completed:
                assert recovered[0].number == trial.number and recovered[0].value == 1.0
            else:
                assert _trial_interrupted(recovered[0])
                assert recovered[1].user_attrs[RERUN_OF_ATTR] == trial.number
        finally:
            release.touch()
            if runner.poll() is None:
                runner.kill()
            runner.wait(timeout=5)
            if identity is not None:
                reaper.cleanup_stale_trial_process(identity, subject="The trainer")


def _assert_evidence_pending(experiment: Experiment, trial: optuna.trial.FrozenTrial) -> None:
    """Assert that ``trial`` keeps its finished training, unrecorded, for a later extraction.

    :param Experiment experiment: Experiment owning the attempt registry.
    :param optuna.trial.FrozenTrial trial: Trial whose tracker gave no answer.
    """
    assert trial.state.name == "RUNNING"
    assert trial.user_attrs[RETURN_CODE_ATTR] == 0
    assert trial.user_attrs[DURATION_ATTR] > 0
    assert FAILURE_REASON_ATTR not in trial.user_attrs
    assert TRIAL_OUTCOME_ATTR not in trial.user_attrs
    assert (_attempts_dir(experiment) / f"{trial.user_attrs[ATTEMPT_ID_ATTR]}.json").is_file()
    assert (
        _stale_trial_settlement(trial, None, _experiment_dir(experiment)).state
        == "EVIDENCE_PENDING"
    )


def _assert_restored_tracker_keeps_training(
    experiment: Experiment,
    tracker: SwitchableWandb,
    launches: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Run again with the tracker answering: every pending result is kept and nothing retrains.

    :param Experiment experiment: Experiment whose trials are all pending.
    :param SwitchableWandb tracker: The fake W&B server, switched back up here.
    :param Path launches: Trainer launch log, one line per launch.
    :param pytest.LogCaptureFixture caplog: Log capture holding the recovery lines.
    """
    pending = phase_trials(experiment)
    tracker.switch("up")
    assert run_experiment(experiment)["p"].metric == 1.0
    recovered = phase_trials(experiment)
    assert [trial.state.name for trial in recovered] == ["COMPLETE"] * len(pending)
    for trial in pending:
        assert any(
            line.endswith("  recovered") and f"p  trial {trial.number}  COMPLETE  " in line
            for line in caplog.text.splitlines()
        )
    assert launches.read_text().splitlines() == ["launch"] * len(pending)


@pytest.mark.integration
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_unreadable_tracker_leaves_finished_training_pending_until_it_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wandb_worker_sdk: Callable[[str], None],
    n_jobs: int,
) -> None:
    """A tracker that gives no answer stops the run with each finished trial pending; its next answer is kept.

    The run's reconciliation learns of the outage from the live stop, so it reads no tracker,
    and its pending evidence names only attempts. Until the tracker answers, the run cannot
    know whether new trainers are needed and leaves their launch checks to a later pass.
    """
    import phasesweep.engine.guards as guards_module

    caplog.set_level(logging.INFO)
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=n_jobs, n_jobs=n_jobs)
    trainer_cwd = tmp_path / "trainer-cwd"
    trainer_cwd.mkdir()
    experiment = experiment.model_copy(
        update={"execution": experiment.execution.model_copy(update={"cwd": str(trainer_cwd)})}
    )
    reconciliations: list[_PreflightCleanupReport] = []
    preflight = guards_module._preflight_existing_studies

    def recording_reconcile(
        *args: object,
        cleanup_report: _PreflightCleanupReport,
        after_run: bool = False,
        **kwargs: object,
    ):
        if after_run:
            reconciliations.append(cleanup_report)
        return preflight(*args, cleanup_report=cleanup_report, after_run=after_run, **kwargs)

    monkeypatch.setattr(guards_module, "_preflight_existing_studies", recording_reconcile)
    tracker.switch("denied")
    with pytest.raises(TrackingTargetUnavailableError) as refused:
        run_experiment(experiment)
    assert str(refused.value).endswith("The next run reads it without retraining.")
    trials = phase_trials(experiment)
    assert len(trials) == n_jobs
    for trial in trials:
        _assert_evidence_pending(experiment, trial)
        retained = f"[p/trial_{trial.number}] finished training; its result is kept"
        assert caplog.text.count(retained) == 1
    # Each trial read the tracker once; reconciliation did not spend another read.
    assert tracker.lookups("denied") == n_jobs
    (reconciliation,) = reconciliations
    assert set(reconciliation.unreadable_evidence) == {
        trial.user_attrs[ATTEMPT_ID_ATTR] for trial in trials
    }
    assert reconciliation.unreadable_tracker == str(refused.value)
    trainer_cwd.rmdir()
    with pytest.raises(TrackingTargetUnavailableError, match="finished training, but .* could not"):
        run_experiment(experiment)
    _assert_restored_tracker_keeps_training(experiment, tracker, launches, caplog)
    # Only a failed run reconciles.
    assert len(reconciliations) == 1


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["response", "diagnostic"])
def test_wandb_worker_io_failure_keeps_finished_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wandb_worker_sdk: Callable[[str], None],
    failure: str,
) -> None:
    """A lost response or unsaved worker diagnostic leaves the trial pending for extraction."""
    from phasesweep.runtime import remote_worker

    caplog.set_level(logging.INFO)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=1)
    read = Path.read_text
    write = remote_worker.private_atomic_write_text

    def read_response(path: Path, *args: str, **kwargs: str) -> str:
        if path.name == "response.json":
            raise OSError(errno.EIO, "Input/output error", path)
        return read(path, *args, **kwargs)

    def save_diagnostic(path: Path, text: str, *, private_dir: bool = True) -> None:
        if path.name == "wandb-worker.stderr.log":
            raise OSError(errno.ENOSPC, "No space left on device", path)
        write(path, text, private_dir=private_dir)

    with monkeypatch.context() as fault:
        if failure == "response":
            switchable_wandb(wandb_worker_sdk, tmp_path)
            fault.setattr(Path, "read_text", read_response)
        else:
            wandb_worker_sdk("raise SystemExit('worker stopped')")
            fault.setattr(remote_worker, "private_atomic_write_text", save_diagnostic)
        with pytest.raises(TrackingTargetUnavailableError):
            run_experiment(experiment)
    expected = "Input/output error" if failure == "response" else "No space left on device"
    assert expected in caplog.text
    [trial] = phase_trials(experiment)
    _assert_evidence_pending(experiment, trial)
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    _assert_restored_tracker_keeps_training(experiment, tracker, launches, caplog)


@pytest.mark.integration
def test_uncertain_evidence_worker_cleanup_keeps_finished_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wandb_worker_sdk: Callable[[str], None],
) -> None:
    """An unconfirmed worker stops the sweep until cleanup permits scoring the original trainer."""
    from phasesweep.errors import ProcessCleanupUncertainError
    from phasesweep.runtime import process

    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=1)
    supervise = process.run_supervised

    def stall_cleanup(*args, **kwargs) -> process.ProcessResult:
        result = supervise(*args, **kwargs)
        if kwargs.get("label") == "W&B request":
            process.write_attempt_lifecycle(
                kwargs["attempt_dir"],
                attempt_id=kwargs["attempt_id"],
                state="terminating",
                ended_by="cancelled",
                cleanup_confirmed=False,
            )
            result.cleanup_confirmed = False
        return result

    with monkeypatch.context() as fault:
        fault.setattr(process, "run_supervised", stall_cleanup)
        fault.setattr(attempts_module, "cleanup_stale_trial_process", lambda *a, **kw: False)
        with pytest.raises(ProcessCleanupUncertainError, match="could not be confirmed gone"):
            run_experiment(experiment)
        [trial] = phase_trials(experiment)
        _assert_evidence_pending(experiment, trial)
        with pytest.raises(ProcessCleanupUncertainError, match="could not be confirmed gone"):
            run_experiment(experiment)
    _assert_restored_tracker_keeps_training(experiment, tracker, launches, caplog)


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["wandb", "mlflow"])
def test_unsent_tracker_read_keeps_finished_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wandb_worker_sdk: Callable[[str], None],
    backend: str,
) -> None:
    """Fixing the cache lets the next run extract the same trainer's result."""
    from phasesweep.tracking import mlflow

    real_request = mlflow.request_operation
    if backend == "wandb":
        switchable_wandb(wandb_worker_sdk, tmp_path)
        experiment, launches = wandb_objective_experiment(tmp_path, n_trials=1)
    else:
        config, _ = remote_mlflow_example(tmp_path, monkeypatch)
        launches = tmp_path / "launches"
        trainer = write_trainer(
            tmp_path / "trainer.py",
            f"""
            from pathlib import Path
            with Path({str(launches)!r}).open("a", encoding="utf-8") as log:
                log.write("launch\\n")
            """,
        )
        config["trial_command"] = f"{shlex.quote(str(trainer))} {{config_path}}"
        config["storage"] = f"journal:///{tmp_path}/study.journal"
        config["phases"] = config["phases"][:1]
        config["phases"][0].update(n_trials=1, sampler={"type": "random", "seed": 123})
        experiment = Experiment.model_validate(config)
    phase = experiment.phases[0].name
    cache = tmp_path / "tracker-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    worker_cache = cache / "phasesweep" / backend / "workers"
    worker_cache.parent.mkdir(parents=True)
    worker_cache.touch()
    with monkeypatch.context() as fault:
        if backend == "mlflow":
            # Keep resolve, create and publish local. Only evidence capture tries the cache.
            fault.setattr(mlflow, "request_operation", real_request)
        with pytest.raises(WorkerPreparationError, match="nothing was sent") as refused:
            run_experiment(experiment)
    assert str(worker_cache) in str(refused.value)
    assert "trials this run left could not be recorded" not in caplog.text
    [pending] = phase_trials(experiment, phase)
    _assert_evidence_pending(experiment, pending)
    worker_cache.unlink()
    assert run_experiment(experiment)[phase].metric == 1.0
    [finished] = phase_trials(experiment, phase)
    assert finished.state.name == "COMPLETE"
    assert finished.user_attrs[ATTEMPT_ID_ATTR] == pending.user_attrs[ATTEMPT_ID_ATTR]
    assert launches.read_text(encoding="utf-8").splitlines() == ["launch"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "failure_stage",
    ["before-outcome", "after-gate-outcome", "partial-before-failure"],
)
def test_recovered_evidence_failure_survives_a_journal_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    """Keep finished training and its failure-limit abort across a failed recovery write."""
    from phasesweep.evidence.models import RequiredFileGate
    from phasesweep.evidence.wandb import WandbRunTerminalError, WandbSetupError
    from phasesweep.runtime.time import utc_now_iso

    experiment, launches = wandb_objective_experiment(
        tmp_path, n_trials=1, max_consecutive_failures=1
    )
    gate_failure = failure_stage == "after-gate-outcome"
    partial_success = failure_stage == "partial-before-failure"
    if gate_failure:
        (phase,) = experiment.phases
        gate = RequiredFileGate(type="required_file", path="receipt")
        experiment = experiment.model_copy(
            update={"phases": [phase.model_copy(update={"gates": [gate]})]}
        )

    tracker_down = True
    reads = 0

    def summary(*, run_id: str, **_options: object) -> JsonObject:
        nonlocal reads
        reads += 1
        if tracker_down:
            raise WandbSetupError(run_id, "HTTP 503")
        if not gate_failure and not partial_success:
            raise WandbRunTerminalError(run_id, "crashed")
        return {"values": {"x": 4.0}, "present_keys": [], "retrieved_at": utc_now_iso()}

    monkeypatch.setattr("phasesweep.evidence.wandb.require_wandb_sdk", lambda: None)
    monkeypatch.setattr("phasesweep.evidence.evaluation.poll_wandb_summary", summary)
    with pytest.raises(TrackingTargetUnavailableError):
        run_experiment(experiment)
    tracker_down = False

    original_set = optuna.Trial.set_user_attr
    writes_failed = False
    failed_write = TRIAL_OUTCOME_ATTR if failure_stage == "before-outcome" else FAILURE_REASON_ATTR

    def fail_journal(trial: optuna.Trial, key: str, value: JsonValue) -> None:
        nonlocal writes_failed
        writes_failed = writes_failed or key == failed_write
        if writes_failed:
            raise OSError("journal write failed")
        original_set(trial, key, value)

    if partial_success:
        failed_write = TRIAL_OUTCOME_ATTR
        with monkeypatch.context() as journal:
            journal.setattr(optuna.Trial, "set_user_attr", fail_journal)
            with pytest.raises(StudyStorageUnavailableError, match="could not be recorded"):
                run_experiment(experiment)
        (partial,) = phase_trials(experiment)
        assert OBJECTIVE_PROVENANCE_ATTR in partial.user_attrs
        assert TRIAL_OUTCOME_ATTR not in partial.user_attrs
        partial_success = False
        writes_failed = False
        failed_write = FAILURE_REASON_ATTR

    with monkeypatch.context() as journal:
        journal.setattr(optuna.Trial, "set_user_attr", fail_journal)
        with pytest.raises(StudyStorageUnavailableError, match="could not be recorded"):
            run_experiment(experiment)

    (pending,) = phase_trials(experiment)
    assert FAILURE_REASON_ATTR not in pending.user_attrs
    if failed_write == FAILURE_REASON_ATTR:
        assert pending.state == optuna.trial.TrialState.FAIL
        assert OBJECTIVE_PROVENANCE_ATTR in pending.user_attrs
        assert TRIAL_OUTCOME_ATTR in pending.user_attrs
        assert pending.user_attrs[TRIAL_OUTCOME_ATTR].get("metric") is None
    else:
        assert pending.state == optuna.trial.TrialState.RUNNING
        assert TRIAL_OUTCOME_ATTR not in pending.user_attrs

    reads_before_retry = reads
    with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run"):
        run_experiment(experiment)
    (failed,) = phase_trials(experiment)
    outcome = failed.user_attrs[TRIAL_OUTCOME_ATTR]
    assert failed.state == optuna.trial.TrialState.FAIL
    assert outcome["outcome"] == "failure"
    assert outcome.get("metric") is None
    assert ("receipt is missing" if gate_failure else "crashed") in outcome["cause"]
    assert outcome[TRIAL_OUTCOME_ABORT_KEY]["consecutive_failures"] == 1
    # A committed rejection never re-reads its evidence.
    assert reads == reads_before_retry + (0 if failed_write == FAILURE_REASON_ATTR else 1)
    assert launches.read_text().splitlines() == ["launch"]
    assert not _last_successful_generation_path(experiment).exists()


@pytest.mark.integration
@pytest.mark.parametrize("path", ["live", "recovered"])
@pytest.mark.parametrize("verdict", ["failure", "infeasible"])
def test_a_recovered_verdict_trips_the_failure_limit_as_a_live_one_does(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None], verdict: str, path: str
) -> None:
    """A failure or infeasible value the tracker reports for finished training counts toward max_consecutive_failures whether the trial was live or pending: its outcome carries the same abort, and the phase publishes nothing."""
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    # The second trial's verdict trips the limit: a crashed run after a success, or a second
    # value above the bound.
    final_mode = "crashed" if verdict == "failure" else "up"
    limit = 1 if verdict == "failure" else 2
    experiment, launches = wandb_objective_experiment(
        tmp_path,
        n_trials=3,
        switch_at_launch=(tracker, 2, "denied" if path == "recovered" else final_mode),
        max_consecutive_failures=limit,
        metric_max=None if verdict == "failure" else 0.5,
    )
    if path == "recovered":
        with pytest.raises(TrackingTargetUnavailableError):
            run_experiment(experiment)
        _assert_evidence_pending(experiment, phase_trials(experiment)[1])
        tracker.switch(final_mode)
    with pytest.raises(PhaseAbortRefusedError if path == "recovered" else NoFeasibleTrialError):
        run_experiment(experiment)
    first, second = phase_trials(experiment)
    assert second.state.name == ("FAIL" if verdict == "failure" else "COMPLETE")
    outcome = second.user_attrs[TRIAL_OUTCOME_ATTR]
    # A measurement records a success; the streak counts it as a failure under the bound.
    assert outcome["outcome"] == ("failure" if verdict == "failure" else "success")
    assert outcome.get("metric") == (second.value if verdict == "infeasible" else None)
    assert outcome[TRIAL_OUTCOME_ABORT_KEY] == {
        "schema_version": 1,
        "policy": "max_consecutive_failures",
        "completion_sequence": 2,
        "trial_target": 3,
        "cause": "1 trial failed or was outside the bounds (max_consecutive_failures=1)"
        if limit == 1
        else "2 consecutive trials failed or were outside the bounds (max_consecutive_failures=2)",
        "threshold": limit,
        "consecutive_failures": limit,
    }
    assert TRIAL_OUTCOME_ABORT_KEY not in first.user_attrs[TRIAL_OUTCOME_ATTR]
    assert not _last_successful_generation_path(experiment).exists()
    # Either way the next run refuses the recorded abort and trains nothing.
    with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run"):
        run_experiment(experiment)
    assert launches.read_text().splitlines() == ["launch"] * 2


@pytest.mark.integration
def test_tracker_outage_preserves_a_parallel_peers_failure_limit_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A peer's definitive failure trips the limit during a tracker outage and blocks publication after recovery."""
    from phasesweep.evidence.wandb import WandbRunTerminalError, WandbSetupError
    from phasesweep.runtime.time import utc_now_iso

    experiment, launches = wandb_objective_experiment(
        tmp_path, n_trials=3, n_jobs=2, max_consecutive_failures=1
    )
    both_reading = threading.Barrier(2)
    launches_stopped = threading.Event()
    original_stop_launches = phase_module._PhaseExecution.stop_launches

    def stop_launches(run: phase_module._PhaseExecution) -> None:
        original_stop_launches(run)
        launches_stopped.set()

    def outage(*, run_id: str, **_options: object) -> JsonObject:
        both_reading.wait(10)
        if _trial_dir_for(experiment, experiment.phases[0].name, 0, attempt_id=run_id).is_dir():
            raise WandbSetupError(run_id, "HTTP 401")
        # The peer's verdict comes after the outage has already stopped new launches.
        assert launches_stopped.wait(10)
        raise WandbRunTerminalError(run_id, "crashed")

    monkeypatch.setattr(phase_module._PhaseExecution, "stop_launches", stop_launches)
    monkeypatch.setattr("phasesweep.evidence.wandb.require_wandb_sdk", lambda: None)
    monkeypatch.setattr("phasesweep.evidence.evaluation.poll_wandb_summary", outage)
    with pytest.raises(TrackingTargetUnavailableError):
        run_experiment(experiment)

    pending, failed = phase_trials(experiment)
    _assert_evidence_pending(experiment, pending)
    assert failed.state == optuna.trial.TrialState.FAIL
    outcome = failed.user_attrs[TRIAL_OUTCOME_ATTR]
    abort = outcome[TRIAL_OUTCOME_ABORT_KEY]
    assert abort["policy"] == "max_consecutive_failures"
    assert abort["completion_sequence"] == outcome["sequence"] == 1

    monkeypatch.setattr(
        "phasesweep.evidence.evaluation.poll_wandb_summary",
        lambda **_options: {
            "values": {"x": 1.0},
            "present_keys": [],
            "retrieved_at": utc_now_iso(),
        },
    )
    monkeypatch.setattr("phasesweep.evidence.evaluation.locate_wandb_position", lambda **_: None)
    with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run"):
        run_experiment(experiment)

    settled, failed = phase_trials(experiment)
    assert settled.state == optuna.trial.TrialState.COMPLETE
    assert settled.value == 1.0
    assert settled.user_attrs[TRIAL_OUTCOME_ATTR]["sequence"] == 2
    assert failed.user_attrs[TRIAL_OUTCOME_ATTR][TRIAL_OUTCOME_ABORT_KEY] == abort
    assert not _last_successful_generation_path(experiment).exists()
    assert launches.read_text().splitlines() == ["launch"] * 2


@pytest.mark.parametrize("first", ["cleanup", "left-running"])
def test_unconfirmed_cleanup_outranks_a_parallel_trial_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """Under n_jobs above 1, a worker's unconfirmed cleanup stops the run whichever worker records first.

    One worker leaves its trial RUNNING for an unreadable tracker and its stop reaches the
    optimize loop first; the other cannot confirm its trainer group gone. The leaked group
    may hold the GPU, so the cleanup error is what the run raises.
    """
    from phasesweep.engine.errors import tracker_unreadable
    from phasesweep.errors import UnsafeProcessCleanupError

    experiment = make_experiment(persistent=tmp_path, n_trials=3, n_jobs=2)
    cleanup_recorded = threading.Event()
    left_running_raised = threading.Event()
    parallel_started = threading.Event()

    def stubbed_objective(run: phase_module._PhaseExecution, trial: optuna.Trial) -> float:
        if trial.number == 0:
            # Both workers are in flight before either stops the run.
            assert parallel_started.wait(10)
            if first == "cleanup":
                assert cleanup_recorded.wait(10)
            left_running = phase_module._TrialLeftRunning(tracker_unreadable("tracker down"))
            run.record_fatal(left_running)
            left_running_raised.set()
            raise left_running
        parallel_started.set()
        cleanup_error = UnsafeProcessCleanupError("trainer group may still be alive")
        if first == "cleanup":
            # The launch path records unconfirmed cleanup before it releases the lease.
            run.record_fatal(cleanup_error)
            cleanup_recorded.set()
        assert left_running_raised.wait(10)
        # The trial left RUNNING finishes first, so the optimize loop surfaces it.
        time.sleep(0.2)
        raise cleanup_error

    monkeypatch.setattr(phase_module, "_execute_objective", stubbed_objective)
    with pytest.raises(UnsafeProcessCleanupError, match="trainer group may still be alive"):
        run_experiment(experiment)
    states = {trial.number: trial.state.name for trial in phase_trials(experiment)}
    assert states[1] == "FAIL"


def _in_memory_wandb_sweep(
    tmp_path: Path, tracker: SwitchableWandb, *, n_trials: int, deny_at_launch: int
) -> tuple[Experiment, Path]:
    """Build a ``storage: null`` sweep whose W&B objective answers once each trainer exits.

    :param Path tmp_path: Directory holding the workdir, trainer and launch log.
    :param SwitchableWandb tracker: The fake W&B server the trainer switches.
    :param int n_trials: The phase's trial target.
    :param int deny_at_launch: Launch number at which the trainer switches W&B to ``denied``.
    :return tuple[Experiment, Path]: The experiment and its trainer launch log.
    """
    from phasesweep.config.models import Metric
    from phasesweep.evidence.models import WandbExtractor

    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        from pathlib import Path
        launches = Path({str(launches)!r})
        with launches.open("a") as log:
            log.write("launch\\n")
        if len(launches.read_text().splitlines()) == {deny_at_launch}:
            Path({str(tracker.mode)!r}).write_text("denied")
        """,
    )
    remote = WandbExtractor(
        type="wandb",
        base_url="https://example.test",
        entity="e",
        project="p",
        metric_key="x",
        poll_seconds=0.01,
        timeout_seconds=30,
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        metric=Metric(extractor=remote),
        n_trials=n_trials,
    )
    assert not experiment.persistent
    return experiment, launches


@pytest.mark.integration
def test_in_memory_sweep_keeps_its_finished_trials_when_the_tracker_turns_unreadable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """An in-memory sweep fails the trials its tracker cannot answer about and still publishes the rest."""
    caplog.set_level(logging.INFO)
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = _in_memory_wandb_sweep(tmp_path, tracker, n_trials=6, deny_at_launch=5)
    winners = run_experiment(experiment)
    assert winners["p"].metric == 1.0
    assert launches.read_text().splitlines() == ["launch"] * 6
    assert _last_successful_generation_path(experiment).is_file()
    assert caplog.text.count("  COMPLETE  ") == 4
    assert caplog.text.count("reason: metric extractor: W&B authentication/setup failed") == 2


_RUN_CONFIG = """
import sys
from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
run_experiment(load_experiment(sys.argv[1]), generation_id="orphan-generation")
"""


@pytest.mark.integration
@pytest.mark.parametrize("recovery", ["run", "mcp-recover-run"])
def test_recovery_defers_a_killed_runs_finished_trial_while_its_tracker_is_unreadable(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    wandb_worker_sdk: Callable[[str], None],
    recovery: str,
) -> None:
    """Recovery leaves the trial pending after one lookup of the unreadable tracker; the next answer is kept."""
    caplog.set_level(logging.INFO)
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=1)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    tracker.switch("hang")
    reader = None
    with (tmp_path / "runner.log").open("w") as output:
        runner = subprocess.Popen(
            [sys.executable, "-c", _RUN_CONFIG, str(config)], stdout=output, stderr=output
        )
    try:
        deadline = time.monotonic() + 30
        while not tracker.hung.exists() and time.monotonic() < deadline:
            assert runner.poll() is None, (tmp_path / "runner.log").read_text()
            time.sleep(0.02)
        assert tracker.hung.exists()
        (trial,) = phase_trials(experiment)
        attempt_dir = _trial_attempt_dir(trial, _experiment_dir(experiment))
        assert attempt_dir is not None
        reader = reaper.read_stale_process_identity(
            attempt_dir, expected_attempt_id=trial.user_attrs[ATTEMPT_ID_ATTR]
        )
        runner.kill()
        runner.wait(timeout=5)
        tracker.switch("denied")
        if recovery == "run":
            reports: list[TerminalReport] = []
            with pytest.raises(
                TrackingTargetUnavailableError, match="1 trial finished training"
            ) as refused:
                run_experiment(experiment, terminal_callback=reports.append)
            assert refused.value.remediation is None
            (report,) = reports
            assert report.cleanup_confirmed
            assert report.failure_stage == "preflight"
        else:
            from tests.mcp_helpers import make_mcp_app, stage_dead_run, write_srv_catalog
            from tests.recovery_helpers import recover_run_cli

            _app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
            stage_dead_run(store, "orphan-generation", config, "srv", cleanup_uncertain=False)
            recovered_run = recover_run_cli(registry.state_dir, "orphan-generation", confirm=True)
            assert recovered_run.exit_code == 0, recovered_run.output
            # In the words of the run's own refusal.
            assert "1 trial finished training, but its result could not be read: " in (
                recovered_run.output
            )
            assert ". The next run reads it without retraining.\n" in recovered_run.output
        assert not reaper._supervisor.group_alive(reader.pgid)
        (trial,) = phase_trials(experiment)
        _assert_evidence_pending(experiment, trial)
        assert tracker.lookups("denied") == 1
        _assert_restored_tracker_keeps_training(experiment, tracker, launches, caplog)
    finally:
        if runner.poll() is None:
            runner.kill()
        runner.wait(timeout=5)
        if reader is not None:
            reaper.cleanup_stale_trial_process(reader, subject="The reader")


@pytest.mark.parametrize(
    "case",
    ["live", "leader_exited", "group_exited", "prior_boot", "foreign_absent", "reused_group"],
)
def test_recovery_preview_names_trial_group_liveness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """Inspection and confirmation share every signal-target and absence decision."""
    write_trial_identity(tmp_path, attempt_id="preview", pid=12345, starttime=1)
    monkeypatch.setattr(
        reaper, "read_boot_id", lambda: "old" if case == "prior_boot" else read_boot_id()
    )
    monkeypatch.setattr(reaper, "same_pid_namespace", lambda _: case != "foreign_absent")
    monkeypatch.setattr(reaper, "recorded_process_blockers", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(reaper, "is_pid_alive", lambda pid: pid == 12345 and case == "live")
    monkeypatch.setattr(reaper._supervisor, "group_alive", lambda _: case != "group_exited")
    starttimes = {"live": 1, "reused_group": 2}
    monkeypatch.setattr(
        reaper,
        "process_info",
        lambda pid: (
            SimpleNamespace(pgrp=12345, starttime=starttimes[case])
            if pid == 12345 and case in starttimes
            else None
        ),
    )
    signalled: list[int] = []
    monkeypatch.setattr(
        reaper,
        "_terminate_process_groups",
        lambda pgids, **_: {pgid: signalled.append(pgid) or True for pgid in pgids},
    )
    record = _AttemptRecord("preview", tmp_path, tmp_path, "generation", "p", 0)
    preview: dict[_AttemptRecord, str] = {}
    attempts_module._resolve_attempt(record, confirm=False, inspection_messages=preview)
    assert not signalled
    should_signal = case in {"live", "leader_exited"}
    if should_signal:
        state = "its processes are still running (process group 12345); --confirm stops them"
    elif case == "reused_group":
        state = "process group 12345 cannot be checked"
    else:
        state = "its processes are gone"
    assert preview == {record: f"Trial 0 of phase 'p': {state}."}
    if case == "reused_group":
        with pytest.raises(
            attempts_module.ProcessCleanupUncertainError,
            match="Trial 0 of phase 'p': process group 12345 could not be confirmed gone",
        ):
            attempts_module._resolve_attempt(record, confirm=True)
    else:
        with caplog.at_level(logging.INFO):
            attempts_module._resolve_attempt(record, confirm=True)
        assert ("process group 12345 was stopped" in caplog.text) is should_signal
    assert signalled == ([12345] if should_signal else [])


@pytest.mark.parametrize(
    ("ended_by", "said"), [("cancelled", "was stopped"), ("trainer", "is gone")]
)
def test_recovery_says_a_trainer_was_stopped_only_when_its_guardian_recorded_that(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ended_by: Literal["cancelled", "trainer"],
    said: str,
) -> None:
    """A trainer its guardian cancelled for this pass is a warning; one that had already finished is not."""
    write_trial_identity(tmp_path, attempt_id="guarded", pid=12345, starttime=1)

    def settle(*_args: object, guardian_completed: Callable[[], bool], **_kwargs: object) -> bool:
        """Record the guardian's verdict as its exit does, then let the caller read it."""
        write_attempt_lifecycle(
            tmp_path,
            attempt_id="guarded",
            state="exited",
            ended_by=ended_by,
            return_code=0 if ended_by == "trainer" else None,
            cleanup_confirmed=True,
            duration_seconds=1.0,
        )
        return guardian_completed()

    monkeypatch.setattr(attempts_module, "cleanup_stale_trial_process", settle)
    record = _AttemptRecord("guarded", tmp_path, tmp_path, "generation", "p", 0)

    with caplog.at_level(logging.INFO):
        attempts_module._resolve_attempt(record, confirm=True)

    (line,) = [r for r in caplog.records if "process group 12345" in r.getMessage()]
    assert f"process group 12345 {said}" in line.getMessage()
    assert line.levelno == (logging.WARNING if ended_by == "cancelled" else logging.INFO)


@pytest.mark.parametrize("allocated", [False, True])
def test_a_trial_stopped_before_launch_is_replaced_not_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    allocated: bool,
) -> None:
    """A Ctrl-C before a trial launches leaves nothing to rerun: the trial that takes its slot reads as an ordinary trial and counts as no rerun, and the stopped row names it."""
    experiment = make_experiment(persistent=tmp_path, n_trials=1)
    shutdowns = iter([None, signal.SIGINT] if allocated else [signal.SIGINT])
    with monkeypatch.context() as patch:
        patch.setattr(phase_module, "servicing_shutdown_signal", lambda: next(shutdowns, None))
        with pytest.raises(PhaseSweepError, match="interrupted trial left to rerun"):
            run_experiment(experiment)
    (stopped,) = phase_trials(experiment)
    assert (TRIAL_DIR_ATTR in stopped.user_attrs) == allocated

    with caplog.at_level(logging.INFO, logger=REPORT_LOGGER):
        run_experiment(experiment)

    _, replacement = phase_trials(experiment)
    assert replacement.user_attrs[RERUN_OF_ATTR] == stopped.number
    assert "RERUN" not in caplog.text and "rerun of" not in caplog.text
    # The directory a stopped trial was given is named after it, and its replacement runs there.
    assert ("in trial 0's directory" in caplog.text) == allocated
    (table,) = read_trial_tables(experiment).phases
    assert "rerun_of" not in table.columns
    assert table.rows[0]["reason"] == ("stopped by SIGINT; never launched, replaced by trial 1")
