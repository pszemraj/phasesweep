"""Detached runner: process identity, terminal status and failure routing, and cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from unittest.mock import Mock

import optuna
import pytest
import yaml

import phasesweep.engine.locking as locking_ops
from phasesweep.config.io import load_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine.artifact_roots import _claim_study_artifact_root
from phasesweep.engine.attempts import _register_active_attempt
from phasesweep.engine.errors import (
    ExperimentLockBusyError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import _generation_path, _generation_summary_path
from phasesweep.engine.read import read_status
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import (
    CLEANUP_CONFIRMED_ATTR,
    GENERATION_ID_ATTR,
    TRIAL_DIR_ATTR,
    Winner,
)
from phasesweep.errors import (
    OPERATOR_STEPS,
    OperatorAction,
    ProcessCleanupUncertainError,
)
from phasesweep.mcp import runner as mcp_runner
from phasesweep.mcp.errors import NEW_RUN_RESUMES, SweepsRunningError
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.next_steps import refusal_lines
from phasesweep.runtime.files import open_private_text
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.runtime.shutdown import PhaseSweepShutdown, install_signal_handlers
from phasesweep.runtime.time import utc_now_iso
from tests.conftest import (
    console_script,
    invoke_cli_boundary,
    make_experiment,
    new_phase_study,
    requires_nonroot,
    study_name,
    write_constant_trainer,
    write_experiment_config,
)
from tests.ledger_fixtures import published_generation_id
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    SEEDED_RANDOM,
    acknowledged_launch,
    claim_run_generation,
    claim_runner_handle,
    fail_prepared_snapshot_reads,
    live_runs,
    make_mcp_app,
    make_run_handle,
    run_claimed_runner,
    runner_argv,
    wait_for_mcp_terminal,
    write_mcp_catalog,
    write_slow_mcp_config,
    write_srv_catalog,
    write_srv_config,
)
from tests.recovery_helpers import make_stale_trial_dirs, recover_run_cli


def _constant_trial_config(tmp_path: Path, name: str) -> tuple[Path, str]:
    """Write a one-trial experiment the detached runner can complete in-process.

    :param Path tmp_path: Directory receiving the trainer, config, and workdir.
    :param str name: Experiment name, also the catalog id used by the runner.
    :return tuple[Path, str]: Config path and its SHA-256, as the server pins it.
    """
    experiment = make_experiment(
        experiment=name,
        workdir=tmp_path / "runs",
        trainer=write_constant_trainer(tmp_path),
        n_trials=1,
        search_space={},
    )
    config_path = tmp_path / f"{name}.yaml"
    write_experiment_config(config_path, experiment)
    return config_path, hashlib.sha256(config_path.read_bytes()).hexdigest()


@contextlib.contextmanager
def _spawned_runner(
    store: RunStore, run_id: str, config: Path, *, cwd: Path
) -> Iterator[subprocess.Popen]:
    """Claim ``run_id`` and run the detached runner on ``config`` in a real subprocess.

    The runner is its own session and group leader, so its pgid is its pid. Its
    group is killed on exit unless the body already reaped it.

    :param RunStore store: Run store receiving the reservation, status, and runner log.
    :param str run_id: Run identifier to claim.
    :param Path config: Configuration the runner loads as its snapshot.
    :param Path cwd: Runner working directory.
    :return Iterator[subprocess.Popen]: The running runner process.
    """
    config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()
    started_at = utc_now_iso()
    claim_runner_handle(
        store,
        run_id=run_id,
        config_sha256=config_sha256,
        config_path=config.resolve(),
        started_at=started_at,
        experiment_id="cancel_me",
    )
    store.config_snapshot_path(run_id).write_bytes(config.read_bytes())
    launch, launch_fds = acknowledged_launch()
    cmd = [
        sys.executable,
        "-P",
        str(mcp_runner.RUNNER_SCRIPT_PATH),
        *runner_argv(store, run_id),
        *launch,
        "--cwd",
        str(cwd),
    ]
    with open_private_text(store.log_path(run_id), "w") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=launch_fds,
        )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)


@pytest.mark.parametrize("history", ["fresh", "published", "resume"])
@pytest.mark.parametrize(
    "damage",
    ["corrupt-interior", pytest.param("permission-denied", marks=requires_nonroot)],
)
@pytest.mark.integration
def test_damaged_storage_recovery_unblocks_launches(
    tmp_path: Path, damage: str, history: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repairing a pre-launch ledger failure must let operator recovery unblock launches.

    Torn or malformed final records are repaired before writes. Interior
    corruption cannot be an in-flight append, and permission denial prevents
    repair; both require operator restoration before recovery settles the run.
    """
    published = history != "fresh"
    from_phase = "q" if history == "resume" else None
    ledger = tmp_path / "study.journal"
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{ledger}",
        n_trials=1,
        trial_command="echo x=0.5 {overrides}",
        execution=ExecutionContext(cwd=str(tmp_path), inherit_env="none"),
    )
    if from_phase is not None:
        experiment = experiment.model_copy(
            update={
                "phases": [
                    *experiment.phases,
                    Phase(name="q", n_trials=1, inherits=["p"], sampler=SEEDED_RANDOM),
                ]
            }
        )
    if published:
        run_experiment(experiment)
        if from_phase is not None:
            optuna.delete_study(
                study_name=study_name(experiment),
                storage=_resolve_storage(experiment.resolved_storage),
            )
        # A later configured phase legitimately has no study to restore yet.
        experiment = experiment.model_copy(
            update={
                "phases": [
                    *experiment.phases,
                    experiment.phases[0].model_copy(update={"name": "later"}),
                ]
            }
        )
    config_path = tmp_path / "experiment.yaml"
    write_experiment_config(config_path, experiment)
    other = experiment.model_copy(update={"experiment": "other", "storage": "auto"})
    other_path = tmp_path / "other.yaml"
    write_experiment_config(other_path, other)
    app, _registry, store = make_mcp_app(
        write_mcp_catalog(
            tmp_path,
            {"t": config_path, "other": other_path},
            allow={"launch": True, "from_phase": True},
        )
    )
    healthy = ledger.read_bytes() if published else b""
    generation_before = _generation_path(experiment).read_bytes() if published else None
    # A valid record follows the malformed one, so no repair may ever cut it.
    trailer = healthy.rstrip(b"\n").split(b"\n")[-1] if healthy else b'{"op_code": 0}'
    damaged = healthy if damage == "permission-denied" else healthy + b"garbage\n" + trailer + b"\n"
    ledger.write_bytes(damaged)
    original_mode = ledger.stat().st_mode
    if damage == "permission-denied":
        ledger.chmod(0)
    resume_args = ["--from-phase", from_phase] if from_phase is not None else []
    try:
        refused_run = subprocess.run(
            [str(console_script("phasesweep")), "run", str(config_path), *resume_args],
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=30,
        )
        assert refused_run.returncode != 0
        assert "fix: Restore or repair the storage ledger; for an MCP run" in refused_run.stderr

        run_id = "damaged-storage"
        digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
        started_at = utc_now_iso()
        claim_runner_handle(
            store,
            run_id=run_id,
            config_sha256=digest,
            config_path=config_path.resolve(),
            started_at=started_at,
            experiment_id="t",
        )
        snapshot = store.config_snapshot_path(run_id)
        snapshot.write_bytes(config_path.read_bytes())
        launch, launch_fds = acknowledged_launch()
        result = subprocess.run(
            [
                sys.executable,
                "-P",
                str(mcp_runner.RUNNER_SCRIPT_PATH),
                *runner_argv(store, run_id),
                *launch,
                "--cwd",
                str(tmp_path),
                *resume_args,
            ],
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=30,
            pass_fds=launch_fds,
        )
        assert result.returncode == 1, result.stderr
        terminal_before = store.status_path(run_id).read_bytes()
        status = json.loads(terminal_before)
        assert status["from_phase"] == from_phase
        assert status["cleanup_confirmed"] is False
        assert status["failure"]["code"] == "cleanup_uncertain"
        assert status["failure"]["retryable"] is False
        assert status["failure"]["cause"]["code"] == "storage_unavailable"
        assert status["failure"]["cause"]["stage"] == "preflight"
        assert status["failure"]["cause"]["retryable"] is False
        assert app.status(run_id=run_id)["run"]["failure"] == status["failure"]
        assert str(ledger) not in json.dumps(status["failure"])
        assert status["generation_unavailable_reason"] == "engine_generation_not_claimed"
        handle = store.get(run_id)
        assert handle is not None
        observation = store.observe(handle)
        assert observation.state == "running"
        assert observation.recovery_required
        # Its trials may outlive the runner's marker, so another experiment waits for recovery.
        with pytest.raises(SweepsRunningError) as beside_dead_runner:
            app.launch("other")
        assert f"run_id {run_id!r} ('t')" in str(beside_dead_runner.value)
        assert f"For a run that needs recovery ({run_id!r})" in str(beside_dead_runner.value)

        state_dir = tmp_path / "state"
        for confirm in (False, True):
            blocked = recover_run_cli(state_dir, run_id, confirm=confirm)
            assert blocked.exit_code != 0
            assert (
                "could not be read" if damage == "permission-denied" else "holds a malformed record"
            ) in blocked.output
            assert f"fix: {OPERATOR_STEPS[OperatorAction.RESTORE_LEDGER]}." in blocked.output
            assert "then run the same recover-run command again" in blocked.output
            if damage == "permission-denied":
                assert ledger.stat().st_mode & 0o777 == 0
            else:
                assert ledger.read_bytes() == damaged
            assert store.status_path(run_id).read_bytes() == terminal_before
            assert not store.cleanup_recovery_path(run_id).exists()
    finally:
        if damage == "permission-denied":
            ledger.chmod(original_mode)
    if damage == "permission-denied":
        assert ledger.read_bytes() == damaged

    ledger.write_bytes(healthy)
    # A storage error after generation allocation, or an unrelated failure,
    # still requires cleanup evidence attributable to that run.
    for changed_fact in ("generation_claimed", "unrelated_failure", "execution_failure"):
        unrelated = json.loads(terminal_before)
        if changed_fact == "generation_claimed":
            unrelated.pop("generation_unavailable_reason")
            claim_run_generation(handle)
        elif changed_fact == "unrelated_failure":
            unrelated["failure"]["cause"]["code"] = "trials_failed"
        else:
            unrelated["failure"]["cause"]["stage"] = "execution"
        store.status_path(run_id).write_text(json.dumps(unrelated))
        refused_recovery = recover_run_cli(state_dir, run_id)
        assert refused_recovery.exit_code != 0
        assert "found no trial-level cleanup evidence" in refused_recovery.output
        assert not store.cleanup_recovery_path(run_id).exists()
    store.status_path(run_id).write_bytes(terminal_before)
    preflight = recover_run_cli(state_dir, run_id)
    assert preflight.exit_code == 0, preflight.output
    assert store.observe(handle).recovery_required
    confirmed = recover_run_cli(state_dir, run_id, confirm=True)
    assert confirmed.exit_code == 0, confirmed.output
    observation = store.observe(handle)
    assert observation.state == "failed"
    assert not observation.recovery_required
    assert live_runs(store) == []
    recovered_status = app.status(run_id=run_id)
    assert recovered_status["run"]["state"] == "failed"
    assert recovered_status["run"]["recovery_required"] is False
    recovered_failure = recovered_status["run"]["failure"]
    # With cleanup settled, the agent's new run is the only step left.
    assert recovered_failure == {
        **status["failure"],
        "remediation": recovered_failure["remediation"],
        "actor": "agent",
        "retryable": True,
    }
    assert "settled this run's process cleanup" in recovered_failure["remediation"]
    assert "before another launch" not in recovered_failure["remediation"]
    assert store.status_path(run_id).read_bytes() == terminal_before
    assert (
        _generation_path(experiment).read_bytes() if _generation_path(experiment).exists() else None
    ) == generation_before
    relaunch_id = app.launch("t", from_phase=from_phase)["run_id"]
    assert isinstance(relaunch_id, str)
    assert wait_for_mcp_terminal(app, relaunch_id, timeout=30) == "succeeded"
    pause = Mock(side_effect=AssertionError("a terminal run needs no recheck pause"))
    with monkeypatch.context() as patch:
        patch.setattr("phasesweep.mcp.tools.asyncio.sleep", pause)
        relaunch_status = asyncio.run(app.await_run(relaunch_id, timeout_seconds=30))
    pause.assert_not_called()
    assert relaunch_status["changed"] is False
    assert isinstance(relaunch_status["elapsed_seconds"], int)
    assert relaunch_status["reason"] == "terminal"
    assert relaunch_status["run"]["state"] == "succeeded"
    other_id = app.launch("other")["run_id"]
    assert isinstance(other_id, str)
    assert wait_for_mcp_terminal(app, other_id, timeout=30) == "succeeded"
    other_status = asyncio.run(app.await_run(other_id, timeout_seconds=30))
    assert other_status["reason"] == "terminal"
    assert other_status["run"]["state"] == "succeeded"


@pytest.mark.integration
def test_external_engine_lock_is_retryable_and_freezes_pre_generation_snapshot(
    tmp_path: Path,
) -> None:
    config_path = write_slow_mcp_config(tmp_path)
    experiment = load_experiment(config_path)
    assert isinstance(experiment, Experiment)
    store = RunStore(tmp_path / "state")
    run_id = "lock-busy"
    status_path = store.status_path(run_id)

    with (
        _experiment_lock(experiment),
        pytest.raises(ExperimentLockBusyError),
    ):
        run_claimed_runner(store, run_id, config_path, experiment_id="cancel_me", cwd=tmp_path)

    status = json.loads(status_path.read_text())
    assert status["failure"]["code"] == "experiment_busy"
    assert status["failure"]["stage"] == "preflight"
    assert status["failure"]["retryable"] is True
    assert status["failure"]["actor"] == "agent"
    assert "MCP cannot cancel a CLI operation" in status["failure"]["remediation"]
    assert status["generation_unavailable_reason"] == "engine_generation_not_claimed"
    assert status["result_snapshot_state"] == "complete"
    snapshot = status["result_snapshot"]
    assert snapshot["status"]["current_generation_id"] is None
    assert snapshot["status"]["published_generation_id"] is None
    assert snapshot["winners"] == []
    assert all(phase["trial_data_available"] is False for phase in snapshot["status"]["phases"])
    assert all(
        phase["published_study_unavailable"] is None for phase in snapshot["status"]["phases"]
    )


@pytest.mark.integration
def test_runner_rejects_config_snapshot_hash_mismatch(tmp_path: Path) -> None:
    config = write_srv_config(tmp_path)
    store = RunStore(tmp_path / "state")
    run_id = "r1"
    status_path = store.status_path(run_id)

    with pytest.raises(RuntimeError, match="hash mismatch"):
        run_claimed_runner(store, run_id, config, config_sha256="0" * 64)

    status = json.loads(status_path.read_text())
    assert status["returncode"] == 1
    assert status["error_class"] == "RuntimeError"
    assert status["cleanup_confirmed"] is True


@pytest.mark.integration
def test_preflight_failure_is_actionable_through_run_reads(tmp_path: Path) -> None:
    trainer = write_constant_trainer(tmp_path)
    config = tmp_path / "srv.yaml"
    experiment = make_experiment(
        experiment="srv",
        persistent=tmp_path,
        trainer=trainer,
        phases=[
            Phase(
                name="p",
                n_trials=1,
                fixed_overrides={"k": 1},
                sampler=SEEDED_RANDOM,
                search_space={},
            )
        ],
    )
    run_experiment(experiment)
    changed = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"fixed_overrides": {"k": 2}})]}
    )
    write_experiment_config(config, changed)
    registry = Registry.load(write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS))
    store = RunStore(registry.state_dir)
    run_id = "srv-preflight-failure"
    snapshot_path = store.config_snapshot_path(run_id)
    snapshot_path.write_bytes(config.read_bytes())

    with pytest.raises(StudyFingerprintMismatchError, match="different config"):
        run_claimed_runner(store, run_id, snapshot_path)

    handle = store.get(run_id)
    assert handle is not None
    terminal = store.recorded_terminal_status(handle)
    assert terminal is not None
    assert terminal["result_snapshot_state"] == "complete"
    assert terminal["failure"]["code"] == "fingerprint_mismatch"
    app = PhaseSweepMCP(registry, store)
    latest = app.latest_run("srv")
    status = app.status(run_id=run_id)
    awaited = asyncio.run(app.await_run(run_id))
    winners = app.winners(run_id=run_id)

    for payload in (latest["run"], status["run"], awaited["run"]):
        assert payload["failure"]["code"] == "fingerprint_mismatch"
        assert payload["failure"]["retryable"] is False
        assert payload["failure"]["actor"] == "operator"
    assert status["result_source"] == "frozen_run_snapshot"
    assert status["summary_present"] is False
    assert status["phases"][0]["attempts_this_run"] == 0
    assert awaited["reason"] == "terminal"
    assert winners["winner_count"] == 0
    assert winners["failure"]["code"] == "fingerprint_mismatch"


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_shutdown_during_terminal_snapshot_capture_keeps_the_published_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: a cancel arriving during snapshot capture loses the race.

    A real SIGTERM is delivered to this process while the terminal snapshot of
    an already-published generation is being captured. The engine invokes that
    callback inside a diagnostic boundary that swallows ``BaseException``, so
    an unabsorbed :class:`PhaseSweepShutdown` would be consumed there and the
    frozen result destroyed for good: the run would end ``returncode`` 0 with
    ``result_snapshot_state="failed"``, no snapshot, and no trace of the
    cancellation - and ``recover-run`` refuses to rebuild a missing snapshot.

    The absorbed window makes the outcome deterministic instead: the snapshot
    is captured and durably ``complete``, the engine's published outcome is
    untouched, and only then does the process exit with the POSIX signalled
    code for the signal it held.
    """
    import phasesweep.runtime.shutdown as runtime_shutdown

    # Resets the pending-shutdown marker at teardown, so a failure before the
    # runner services the signal cannot leak the absorbed shutdown into a later test.
    monkeypatch.setattr(runtime_shutdown, "_deferred_shutdown_signum", None)

    config_path, config_sha256 = _constant_trial_config(tmp_path, "cancel_at_capture")
    real_capture = mcp_runner.capture_result_snapshot

    def capture_under_shutdown(*args: object, **kwargs: object) -> dict:
        # A real signal through the real installed handler: the absorb window
        # is the only thing that can keep it from raising through the capture.
        os.kill(os.getpid(), signal.SIGTERM)
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(mcp_runner, "capture_result_snapshot", capture_under_shutdown)

    store = RunStore(tmp_path / "state")
    run_id = "capture-cancel"

    with pytest.raises(PhaseSweepShutdown) as exc_info:
        run_claimed_runner(
            store,
            run_id,
            config_path,
            experiment_id="cancel_at_capture",
            config_sha256=config_sha256,
            cwd=tmp_path,
        )

    # The shutdown is honored, but only after terminal evidence is durable:
    # it surfaces out of the terminal status write's own defer window.
    assert exc_info.value.signum == signal.SIGTERM
    assert exc_info.value.code == 128 + signal.SIGTERM
    assert runtime_shutdown._deferred_shutdown_signum is None

    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["result_snapshot_state"] == "complete"
    assert [w["phase"] for w in terminal["result_snapshot"]["winners"]] == ["p"]
    # The engine published before the signal arrived, so its own outcome - and
    # the terminal status recording it - stay a success.
    assert terminal["returncode"] == 0
    assert terminal["error_class"] is None
    assert terminal["failure"] is None
    assert published_generation_id(load_experiment(config_path)) == run_id


@pytest.mark.integration
def test_runner_persists_registered_terminal_identity_uncertainty(tmp_path: Path) -> None:
    """A terminal trial missing its attempt id remains attributable to recover-run."""
    config = write_srv_config(tmp_path)
    store = RunStore(tmp_path / "state")
    run_id = "r-terminal-identity"
    status_path = store.status_path(run_id)

    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    phase = experiment.phases[0]
    study = new_phase_study(experiment, phase.name)
    _claim_study_artifact_root(study, experiment, trainer=None)
    trial = study.ask()
    attempt_id = "terminal-identity-attempt"
    generation_id = "earlier-generation"
    trial_dir, attempt_dir = make_stale_trial_dirs(experiment, phase.name, trial.number, attempt_id)
    write_attempt_lifecycle(attempt_dir, attempt_id=attempt_id, state="allocated")
    trial.set_user_attr(TRIAL_DIR_ATTR, str(trial_dir))
    trial.set_user_attr(GENERATION_ID_ATTR, generation_id)
    trial.set_user_attr(CLEANUP_CONFIRMED_ATTR, False)
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
    _register_active_attempt(
        experiment,
        attempt_id=attempt_id,
        phase_name=phase.name,
        study_name=study.study_name,
        trial_number=trial.number,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        generation_id=generation_id,
    )

    with pytest.raises(ProcessCleanupUncertainError, match="identity is missing"):
        run_claimed_runner(store, run_id, config)

    status = json.loads(status_path.read_text())
    assert status["cleanup_confirmed"] is False
    assert status["uncertain_attempt_ids"] == [attempt_id]
    # The refusal names the ledger as the first repair, so the agent hears the same.
    assert status["failure"]["code"] == "cleanup_uncertain"
    assert status["failure"]["remediation"] == (
        "Ask the operator to restore or repair the storage ledger and access to it, then "
        f"run `phasesweep mcp recover-run --state-dir STATE_DIR --run-id {run_id} --catalog "
        "CATALOG` (CATALOG is the MCP catalog whose entry names the run's project and `workdir` "
        "where they are now, STATE_DIR its `state_dir`) on the server host, outside any sandbox, then "
        "repeat it with "
        f"`--confirm` before another launch. Details: `logs/{run_id}.log` under the "
        "catalog's `state_dir`."
    )


@pytest.mark.integration
def test_runner_preserves_engine_failure_when_final_status_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A final status write that fails after the pending one leaves that record and the engine error."""
    store = RunStore(tmp_path / "state")
    run_id = "failed-final-status"
    write_status = mcp_runner.write_status_file
    written: list[Path] = []

    def write_once_then_fail(path: Path, payload: dict[str, object]) -> None:
        if written:
            raise PermissionError("simulated final status write failure")
        write_status(path, payload)
        written.append(path)

    engine_error = RuntimeError("engine stopped")
    monkeypatch.setattr(mcp_runner, "run_experiment", Mock(side_effect=engine_error))
    monkeypatch.setattr(mcp_runner, "write_status_file", write_once_then_fail)
    with pytest.raises(RuntimeError, match="engine stopped") as caught:
        run_claimed_runner(store, run_id, write_srv_config(tmp_path))
    assert caught.value is engine_error
    assert "failed to persist the finalized result snapshot state" in caplog.text
    assert json.loads(store.status_path(run_id).read_text())["result_snapshot_state"] == "pending"


@pytest.mark.integration
def test_runner_exits_nonzero_when_terminal_evidence_cannot_be_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sweep with no MCP-visible outcome is not a clean exit.

    A failed required precommit snapshot write prevents publication.
    The process entry point converts this propagated error to a nonzero exit;
    an in-process invocation sees the original error and no pointer advances.
    """
    config_path, config_sha256 = _constant_trial_config(tmp_path, "no_status")

    def refuse_every_write(_path: Path, _payload: dict) -> None:
        raise OSError("simulated persistent status write failure")

    monkeypatch.setattr(mcp_runner, "write_status_file", refuse_every_write)

    store = RunStore(tmp_path / "state")
    run_id = "no-status-run"

    with (
        caplog.at_level(logging.ERROR, logger="phasesweep.mcp.runner"),
        pytest.raises(OSError, match="simulated persistent status write failure"),
    ):
        run_claimed_runner(
            store,
            run_id,
            config_path,
            experiment_id="no_status",
            config_sha256=config_sha256,
            cwd=tmp_path,
        )

    assert not store.status_path(run_id).exists()
    assert any("no terminal MCP evidence" in record.getMessage() for record in caplog.records)
    assert published_generation_id(load_experiment(config_path)) is None
    # The consequence the exit code has to carry: this identity is exactly what
    # the runner persisted for itself (spawned, this live process), and with no
    # status.json the run stays ``running`` and holds its concurrency slot.
    assert (
        store.observe(make_run_handle(run_id=run_id, experiment_id="no_status")).state == "running"
    )


@pytest.mark.parametrize(
    ("crash_boundary", "expected_exit", "damage_publication"),
    (
        ("before_pointer", 72, False),
        ("after_pointer", 73, False),
        pytest.param("after_pointer", 73, True, id="after-pointer-invalid-publication"),
    ),
)
@pytest.mark.integration
def test_recover_run_reconciles_hard_exit_around_publication_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crash_boundary: str,
    expected_exit: int,
    damage_publication: bool,
) -> None:
    """A hard exit cannot separate a publication from its frozen MCP result."""
    config_path, _config_sha256 = _constant_trial_config(tmp_path, crash_boundary)
    raw_config = yaml.safe_load(config_path.read_text())
    raw_config["storage"] = "auto"
    raw_config["provenance"] = {"revision": "test-fixture-v1"}
    raw_config["phases"][0]["sampler"] = {"type": "random", "seed": 0}
    config_path.write_text(yaml.safe_dump(raw_config))
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    store = RunStore(tmp_path / "state")
    run_id = f"hard-exit-{crash_boundary.replace('_', '-')}"
    started_at = utc_now_iso()
    claim_runner_handle(
        store,
        run_id=run_id,
        config_sha256=config_sha256,
        config_path=config_path.resolve(),
        started_at=started_at,
        experiment_id=crash_boundary,
    )
    with open_private_text(store.config_snapshot_path(run_id), "x") as output:
        output.write(config_path.read_text())
    experiment = load_experiment(config_path)
    fail_prepared_snapshot_reads(monkeypatch, run_id)

    if crash_boundary == "before_pointer":
        original_prepare = mcp_runner._RunnerPublicationHook.prepare

        def exit_after_prepare(
            self: mcp_runner._RunnerPublicationHook,
            *,
            experiment: Experiment,
            generation_id: str,
            winners: dict[str, Winner],
            summary: Mapping[str, object],
        ) -> None:
            original_prepare(
                self,
                experiment=experiment,
                generation_id=generation_id,
                winners=winners,
                summary=summary,
            )
            os._exit(expected_exit)

        monkeypatch.setattr(
            mcp_runner._RunnerPublicationHook,
            "prepare",
            exit_after_prepare,
        )
    else:

        def exit_before_commit_receipt(
            _self: mcp_runner._RunnerPublicationHook,
            *,
            generation_id: str,
        ) -> None:
            assert generation_id == run_id
            os._exit(expected_exit)

        monkeypatch.setattr(
            mcp_runner._RunnerPublicationHook,
            "committed",
            exit_before_commit_receipt,
        )

    child = os.fork()
    if child == 0:
        try:
            launch = acknowledged_launch()[0]
            os._exit(
                mcp_runner.main([*runner_argv(store, run_id), *launch, "--cwd", str(tmp_path)])
            )
        finally:
            # Runner exceptions belong to this child process.
            os._exit(1)
    deadline = time.monotonic() + 30
    while True:
        reaped, wait_status = os.waitpid(child, os.WNOHANG)
        if reaped == child:
            break
        if time.monotonic() >= deadline:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            pytest.fail(f"Runner {child} never reached {crash_boundary}.")
        time.sleep(0.02)
    assert os.waitstatus_to_exitcode(wait_status) == expected_exit, store.status_path(run_id)

    prepared_bytes = store.status_path(run_id).read_bytes()
    prepared = json.loads(prepared_bytes)
    assert prepared["result_snapshot_state"] == "pending"
    assert prepared["result_publication_state"] == "prepared"
    assert prepared["result_publication_generation_id"] == run_id
    prepared_phase = prepared["result_snapshot"]["status"]["phases"][0]
    assert prepared_phase["trial_data_available"] is False
    assert prepared_phase["published_study_unavailable"] is False
    if damage_publication:
        _generation_summary_path(experiment, run_id).unlink()
    assert published_generation_id(experiment) == (
        run_id if crash_boundary == "after_pointer" and not damage_publication else None
    )

    dry_run = recover_run_cli(tmp_path / "state", run_id)
    if damage_publication:
        assert read_status(experiment)["publication_integrity"] == "failed"
        assert dry_run.exit_code != 0
        assert "last-success publication is invalid or unreadable" in dry_run.output
        recovered = recover_run_cli(tmp_path / "state", run_id, confirm=True)
        assert recovered.exit_code != 0
        assert "last-success publication is invalid or unreadable" in recovered.output
        assert store.status_path(run_id).read_bytes() == prepared_bytes
        assert not store.cleanup_recovery_path(run_id).exists()
        return
    assert dry_run.exit_code == 0, dry_run.output
    assert "prepared" in dry_run.output
    recovered = recover_run_cli(tmp_path / "state", run_id, confirm=True)
    assert recovered.exit_code == 0, recovered.output

    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["result_snapshot_state"] == "complete"
    snapshot = terminal["result_snapshot"]
    assert snapshot["status"]["represented_generation_id"] == run_id
    assert snapshot["winners"][0]["metric"] == 0.5
    assert snapshot["status"]["phases"][0]["published_study_unavailable"] is (
        crash_boundary == "after_pointer"
    )
    if crash_boundary == "after_pointer":
        assert terminal["returncode"] == 0
        assert terminal["result_publication_state"] == "committed"
        assert snapshot["status"]["is_published"] is True
        assert snapshot["status"]["published_generation_id"] == run_id
        failure = None
    else:
        assert terminal["returncode"] == 1
        assert terminal["error_class"] == "PublicationNotCommitted"
        assert "result_publication_state" not in terminal
        assert snapshot["status"]["is_published"] is False
        assert published_generation_id(experiment) is None
        failure = {
            "code": "publication_not_committed",
            "stage": "execution",
            "retryable": True,
            "actor": "agent",
            "remediation": (
                f"Recovery could not confirm this run as the published result; {NEW_RUN_RESUMES}."
            ),
        }

    assert terminal.get("failure") == failure
    app, _registry, _store = make_mcp_app(
        write_mcp_catalog(tmp_path, {crash_boundary: config_path})
    )
    for payload in (
        app.status(run_id=run_id),
        asyncio.run(app.await_run(run_id, timeout_seconds=0)),
        app.latest_run(crash_boundary),
    ):
        assert payload["run"]["failure"] == failure
    assert app.winners(run_id=run_id)["failure"] == failure


@pytest.mark.integration
def test_runner_persists_identity_even_when_the_project_directory_is_gone(
    tmp_path: Path,
) -> None:
    """An unusable ``--cwd`` must not cost the run its durable identity.

    If the chdir ran before the handle write, this failure would leave a
    ``launching`` handle that only operator recovery could retire.
    """
    store = RunStore(tmp_path / "state")
    # A missing working directory stops the runner before it can see the digest mismatch.
    config = write_srv_config(tmp_path, name="cancel_me")

    with pytest.raises(FileNotFoundError):
        run_claimed_runner(
            store,
            "r-nocwd",
            config,
            experiment_id="cancel_me",
            config_sha256="a" * 64,
            cwd=tmp_path / "does-not-exist",
        )

    handle = store.get("r-nocwd")
    assert handle is not None
    assert handle.launch_state == "spawned"
    status = json.loads(store.status_path("r-nocwd").read_text())
    assert status["returncode"] == 1
    assert status["error_class"] == "FileNotFoundError"


@pytest.mark.integration
def test_runner_cancelled_before_first_trial_still_records_cancelled(tmp_path: Path) -> None:
    """A cancel arriving before any trial starts must still write status.json.

    The server creates a launching handle before spawn. The runner installs
    shutdown handlers before updating that handle to spawned, so the transition
    proves SIGTERM is caught even while the config is still loading.
    """
    config = write_slow_mcp_config(tmp_path)
    store = RunStore(tmp_path / "state")
    run_id = "r2"
    status_path = store.status_path(run_id)
    log_path = store.log_path(run_id)
    with _spawned_runner(store, run_id, config, cwd=tmp_path) as proc:
        # The spawned transition occurs after handler installation, so it is
        # the synchronization point for this pre-trial cancellation.
        deadline = time.time() + 25
        while True:
            handle = store.get(run_id)
            if handle is not None and handle.launch_state == "spawned":
                break
            if proc.poll() is not None:
                raise AssertionError(
                    f"runner exited early ({proc.returncode}); log:\n{log_path.read_text()}"
                )
            if time.time() > deadline:
                raise AssertionError(f"handle never became spawned; log:\n{log_path.read_text()}")
            time.sleep(0.02)
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)

    assert proc.returncode == 143, (
        f"expected 143, got {proc.returncode}; log:\n{log_path.read_text()}"
    )
    status = json.loads(status_path.read_text())
    assert status["returncode"] == 143
    assert status["error_class"] == "cancelled"
    assert status["cleanup_confirmed"] is True
    # The signal is named, never who sent it: a logout or a kill sends SIGTERM too.
    assert status["failure"]["remediation"].startswith(
        "The run was stopped by SIGTERM (cancel_run, a logout, a host shutdown or a kill)"
    )


_VALIDATE_EXPERIMENT = Experiment.model_validate


def _validate_during_shutdown(
    _cls: type[Experiment], value: object, *, context: dict[str, Path] | None = None
) -> Experiment:
    """Deliver SIGTERM to the installed handler inside config validation, then validate.

    :param type[Experiment] _cls: The class the patched classmethod is bound to.
    :param object value: The config being validated.
    :param dict[str, Path] | None context: Pydantic validation context.
    :return Experiment: The validated config.
    """
    # A validation callback can discard an asynchronously raised exception.
    with contextlib.suppress(PhaseSweepShutdown):
        signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
    return _VALIDATE_EXPERIMENT(value, context=context)


@pytest.mark.signals_own_pid
@pytest.mark.parametrize("entry_point", ["cli", "mcp"])
def test_startup_shutdown_survives_config_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_point: str
) -> None:
    """A signal during config validation exits as cancelled before the engine starts."""
    config, _ = _constant_trial_config(tmp_path, "cancel_during_validation")
    start_engine = Mock()

    if entry_point == "cli":
        monkeypatch.setattr(Experiment, "model_validate", classmethod(_validate_during_shutdown))
        monkeypatch.setattr("phasesweep.cli.run_experiment", start_engine)
        assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 128 + signal.SIGTERM
    else:
        install = mcp_runner.install_signal_handlers

        def install_for_runner() -> None:
            # Preparing the launch receipt loads the config before the runner owns signals.
            install()
            monkeypatch.setattr(
                Experiment, "model_validate", classmethod(_validate_during_shutdown)
            )

        monkeypatch.setattr(mcp_runner, "install_signal_handlers", install_for_runner)
        monkeypatch.setattr(mcp_runner, "run_experiment", start_engine)
        store = RunStore(tmp_path / "state")
        run_id = "cancel-during-validation"
        with pytest.raises(PhaseSweepShutdown) as caught:
            run_claimed_runner(store, run_id, config, cwd=tmp_path)
        assert caught.value.code == 128 + signal.SIGTERM
        status = json.loads(store.status_path(run_id).read_text())
        assert status["returncode"] == 128 + signal.SIGTERM
        assert status["error_class"] == "cancelled"
        assert status["cleanup_confirmed"] is True
        assert status["failure"]["stage"] == "preflight"
        assert "stopped by SIGTERM" in status["failure"]["remediation"]
    start_engine.assert_not_called()
    assert not (tmp_path / "runs").exists()


@pytest.mark.signals_own_pid
def test_a_signal_during_the_engines_own_validation_stops_the_run_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A signal during ``run_experiment``'s own config validation ends it with the signal's status before it reads the experiment tree."""
    config, _ = _constant_trial_config(tmp_path, "cancel_during_engine_validation")
    experiment = load_experiment(config)
    read_tree = Mock(return_value=None)
    monkeypatch.setattr(locking_ops, "unwritable_launch_directory", read_tree)
    monkeypatch.setattr(Experiment, "model_validate", classmethod(_validate_during_shutdown))
    # The CLI and the runner own the signals from before they load the config.
    install_signal_handlers()

    with pytest.raises(PhaseSweepShutdown) as caught:
        run_experiment(experiment)

    assert caught.value.code == 128 + signal.SIGTERM
    read_tree.assert_not_called()
    assert not (tmp_path / "runs").exists()


def test_a_refused_run_ends_its_log_with_the_clis_refusal_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A PhaseSweep refusal ends the runner log with the CLI's message and fix line, no traceback."""
    refusal = StudyFingerprintMismatchError(
        "Study 'srv::p::0' ran its trials under a different trainer environment.",
        remediation="restore the recorded PATH",
    )

    def refuse(_argv: list[str] | None) -> int:
        raise refusal

    monkeypatch.setattr(mcp_runner, "main", refuse)

    assert mcp_runner._exit_status([]) == 1
    logged = capsys.readouterr().err
    assert logged == "\n".join(refusal_lines(refusal, None, label="phasesweep:")) + "\n"
    assert logged.splitlines()[-1] == "fix: restore the recorded PATH"
