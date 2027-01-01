"""A stopped run keeps the training that finished and reruns the training it cut."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest

import phasesweep.engine.attempts as attempts_module
import phasesweep.runtime.reaper as reaper
from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine import phase as phase_module
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _stale_trial_settlement,
)
from phasesweep.engine.cleanup import RecoveryPass
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    TrackingTargetUnavailableError,
)
from phasesweep.engine.optuna import (
    _trial_run_state,
)
from phasesweep.engine.paths import (
    _attempts_dir,
    _experiment_dir,
    _last_successful_generation_path,
)
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
    _trial_attempt_dir,
    _trial_interrupted,
)
from phasesweep.errors import PhaseSweepError, ProcessCleanupUncertainError
from phasesweep.runtime.process import read_attempt_lifecycle
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from phasesweep.runtime.terminal import REPORT_LOGGER
from tests.conftest import (
    addressed_phase_study,
    interrupt_self_after,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_trainer,
)
from tests.mcp_helpers import make_mcp_app, stage_dead_run, write_srv_catalog
from tests.recovery_helpers import recover_run_cli, write_trial_identity
from tests.tracking_helpers import (
    SwitchableWandb,
    switchable_wandb,
    wandb_objective_experiment,
)


def _cause(trial: optuna.trial.FrozenTrial) -> str | None:
    """Return the cause a trial's outcome record carries, or ``None`` without a record."""
    parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    return None if parsed is None else parsed.cause


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_a_shutdown_waits_for_parallel_workers_to_record_their_own_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGINT stops both parallel trainers, and each worker records its trial as interrupted, though its trainer printed the metric and exits 0 on SIGTERM."""
    reached = tmp_path / "reached"
    reached.mkdir()
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, signal, sys, time
        from pathlib import Path
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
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

    sender = threading.Thread(
        target=interrupt_self_after, args=(lambda: len(list(reached.iterdir())) >= 2,), daemon=True
    )
    sender.start()
    with pytest.raises(PhaseSweepShutdown) as stopped:
        run_experiment(exp)
    sender.join(timeout=5.0)

    assert stopped.value.report.cleanup_confirmed
    assert len(stopped.value.report.child_pgids) == 2
    trials = phase_trials(exp)
    assert [_trial_run_state(trial) for trial in trials] == ["INTERRUPTED", "INTERRUPTED"]
    assert [_cause(trial) for trial in trials] == ["stopped by SIGINT"] * 2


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
def test_completed_orphan_evidence_survives_runner_sigkill(tmp_path: Path, completed: bool) -> None:
    """A trainer that finishes after its runner was killed keeps its result, as the recovery preview says, and one still running once its guardian was killed too is stopped and rerun once."""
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
            assert "its result is kept if it finishes first" in _recovery_preview(experiment)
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
                assert "its result is kept" not in _recovery_preview(experiment)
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
    """Assert that ``trial`` keeps its finished training, unrecorded, for a later extraction."""
    assert trial.state.name == "RUNNING"
    assert TRIAL_OUTCOME_ATTR not in trial.user_attrs
    assert (_attempts_dir(experiment) / f"{trial.user_attrs[ATTEMPT_ID_ATTR]}.json").is_file()
    assert (
        _stale_trial_settlement(trial, None, _experiment_dir(experiment)).state
        == "EVIDENCE_PENDING"
    )


def _assert_restored_tracker_keeps_training(
    experiment: Experiment, tracker: SwitchableWandb, launches: Path
) -> None:
    """Run again with the tracker answering: every pending result is kept and nothing retrains."""
    pending = phase_trials(experiment)
    tracker.switch("up")
    assert run_experiment(experiment)["p"].metric == 1.0
    recovered = phase_trials(experiment)
    assert [trial.state.name for trial in recovered] == ["COMPLETE"] * len(pending)
    assert launches.read_text().splitlines() == ["launch"] * len(pending)


@pytest.mark.integration
def test_unreadable_tracker_leaves_finished_training_pending_until_it_answers(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """A tracker that gives no answer stops each run with every finished parallel trial pending, and its next answer is kept."""
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=2, n_jobs=2)
    tracker.switch("denied")
    for _ in range(2):
        with pytest.raises(TrackingTargetUnavailableError):
            run_experiment(experiment)
        trials = phase_trials(experiment)
        assert len(trials) == 2
        for trial in trials:
            _assert_evidence_pending(experiment, trial)
    _assert_restored_tracker_keeps_training(experiment, tracker, launches)


@pytest.mark.integration
def test_unsent_tracker_read_keeps_finished_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """A run that cannot write the tracker reader's cache names it, and once it can, the next run reads the same trainer's result."""
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=1)
    cache = tmp_path / "tracker-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    worker_cache = cache / "phasesweep" / "wandb" / "workers"
    worker_cache.parent.mkdir(parents=True)
    worker_cache.touch()
    with pytest.raises(WorkerPreparationError) as refused:
        run_experiment(experiment)
    assert str(worker_cache) in str(refused.value)
    [pending] = phase_trials(experiment)
    _assert_evidence_pending(experiment, pending)
    worker_cache.unlink()
    _assert_restored_tracker_keeps_training(experiment, tracker, launches)


@pytest.mark.integration
def test_a_recovered_verdict_trips_the_failure_limit(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """A failure the tracker reports only to a later run counts toward ``max_consecutive_failures``: that run and the next train nothing more and publish nothing."""
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(
        tmp_path,
        n_trials=3,
        switch_at_launch=(tracker, 2, "denied"),
        max_consecutive_failures=1,
    )
    with pytest.raises(TrackingTargetUnavailableError):
        run_experiment(experiment)
    tracker.switch("crashed")
    for _ in range(2):
        with pytest.raises(PhaseAbortRefusedError):
            run_experiment(experiment)
    assert [trial.state.name for trial in phase_trials(experiment)] == ["COMPLETE", "FAIL"]
    assert not _last_successful_generation_path(experiment).exists()
    assert launches.read_text().splitlines() == ["launch"] * 2


@pytest.mark.integration
def test_in_memory_sweep_keeps_its_finished_trials_when_the_tracker_turns_unreadable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """An in-memory sweep fails the trials its tracker cannot answer about and still publishes the rest."""
    caplog.set_level(logging.INFO)
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    recorded, launches = wandb_objective_experiment(
        tmp_path, n_trials=3, switch_at_launch=(tracker, 3, "denied")
    )
    experiment = recorded.model_copy(update={"storage": None})
    assert run_experiment(experiment)["p"].metric == 1.0
    assert launches.read_text().splitlines() == ["launch"] * 3
    assert _last_successful_generation_path(experiment).is_file()
    assert caplog.text.count("  COMPLETE  ") == 2


_RUN_CONFIG = """
import sys
from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
run_experiment(load_experiment(sys.argv[1]), generation_id="orphan-generation")
"""


@pytest.mark.integration
def test_recovery_defers_a_killed_runs_finished_trial_while_its_tracker_is_unreadable(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """``mcp recover-run`` stops the reader a killed run left and leaves the finished trial pending while the tracker gives no answer; the next answer is kept."""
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
        _app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
        stage_dead_run(store, "orphan-generation", config, "srv", cleanup_uncertain=False)
        recovered = recover_run_cli(registry.state_dir, "orphan-generation", confirm=True)
        assert recovered.exit_code == 0, recovered.output
        assert "The next run reads it without retraining." in recovered.output
        assert not reaper._supervisor.group_alive(reader.pgid)
        (trial,) = phase_trials(experiment)
        _assert_evidence_pending(experiment, trial)
        _assert_restored_tracker_keeps_training(experiment, tracker, launches)
    finally:
        if runner.poll() is None:
            runner.kill()
        runner.wait(timeout=5)
        if reader is not None:
            reaper.cleanup_stale_trial_process(reader, subject="The reader")


@pytest.mark.parametrize("reused", [False, True], ids=["its-own", "reused"])
def test_recovery_never_signals_a_process_group_another_program_reused(
    tmp_path: Path, reused: bool
) -> None:
    """Recovery stops the process group a trainer left, and refuses, without a signal, a group whose leader started at another time than the trainer."""
    leader = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        started = reaper.read_proc_starttime(leader.pid)
        assert started is not None
        write_trial_identity(
            tmp_path, attempt_id="stale", pid=leader.pid, starttime=started - reused
        )
        record = _AttemptRecord("stale", tmp_path, tmp_path, "generation", "p", 0)
        # On macOS recovery reaps the leader itself, consuming the exit status.
        with patch.object(os, "killpg", wraps=os.killpg) as killpg:
            if reused:
                with pytest.raises(
                    ProcessCleanupUncertainError, match="could not be confirmed gone"
                ):
                    attempts_module._resolve_attempt(record, confirm=True)
                assert leader.poll() is None
            else:
                attempts_module._resolve_attempt(record, confirm=True)
                leader.wait(timeout=5)
        sent = [call.args for call in killpg.call_args_list if call.args[1] != 0]
        assert sent == ([] if reused else [(leader.pid, signal.SIGTERM)])
    finally:
        leader.kill()
        leader.wait(timeout=5)


def test_a_trial_stopped_before_launch_is_replaced_not_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A Ctrl-C once a trial has its directory but before its trainer launched leaves nothing to rerun: the trial that takes its slot reads as an ordinary trial, and the stopped row names it."""
    experiment = make_experiment(persistent=tmp_path, n_trials=1)
    shutdowns = iter([None, signal.SIGINT])
    with monkeypatch.context() as patch:
        patch.setattr(phase_module, "servicing_shutdown_signal", lambda: next(shutdowns, None))
        with pytest.raises(PhaseSweepError):
            run_experiment(experiment)

    with caplog.at_level(logging.INFO, logger=REPORT_LOGGER):
        run_experiment(experiment)

    stopped, replacement = phase_trials(experiment)
    assert replacement.user_attrs[TRIAL_DIR_ATTR] == stopped.user_attrs[TRIAL_DIR_ATTR]
    assert "RERUN" not in caplog.text
    (table,) = read_trial_tables(experiment).phases
    assert "rerun_of" not in table.columns
    assert "never launched, replaced by trial 1" in str(table.rows[0]["reason"])
