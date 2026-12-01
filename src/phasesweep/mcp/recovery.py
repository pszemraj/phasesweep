"""Operator recovery of MCP process cleanup and stored terminal results."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import optuna

from phasesweep.config.io import load_experiment_snapshot
from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import (
    _check_published_phase_studies,
    _check_study_artifact_root,
)
from phasesweep.engine.artifacts import _refresh_recovered_trials_csv
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _retire_active_attempt,
    _tracking_cleanup_receipts,
)
from phasesweep.engine.cleanup import (
    _previously_recovered_attempt_locations,
    _reap_stale_trials,
    _recover_cleanup_uncertain_trials,
)
from phasesweep.engine.errors import (
    TRACKER_UNREADABLE_STEP,
    ArtifactRootConflictError,
    IncompleteJournalRecordError,
    PublishedStudyMissingError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import (
    ValidatedLedger,
    open_existing_studies,
    repair_incomplete_journal_record,
    validate_ledger,
)
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.optuna import _trial_count_state
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.state import (
    GENERATION_ID_ATTR,
    InterruptedReruns,
    TrialStateName,
    _interrupted_reruns,
)
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.mcp.errors import NEW_RUN_RESUMES, live_runner_step, sync_tracking_command
from phasesweep.mcp.runner import FailurePayload
from phasesweep.mcp.runs import (
    FRESH_STATE_DIR_STEP,
    RUNNER_STOP_GRACE_SECONDS,
    ProcessIdentity,
    RunHandle,
    RunnerView,
    RunStore,
    UnsupportedStateFormatError,
    write_status_file,
)
from phasesweep.mcp.snapshots import (
    RunResultSnapshot,
    finalize_result_snapshot,
    mark_result_snapshot_published,
    parse_result_snapshot,
)
from phasesweep.runtime.files import UnsafePrivatePathError, private_atomic_write_text
from phasesweep.runtime.json import json_optional_text
from phasesweep.runtime.reaper import (
    is_same_live_process,
    kill_stale_group,
    read_boot_id,
)
from phasesweep.runtime.shutdown import signal_handler_scope
from phasesweep.runtime.time import utc_now_iso


class RunRecoveryError(PhaseSweepError):
    """An operator recovery request cannot be completed safely."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


@dataclass(frozen=True)
class _RecoveryNeeds:
    """Recovery decisions derived from the recorded run and its existing evidence."""

    terminal_status: dict[str, object] | None
    stored_snapshot: RunResultSnapshot | None
    prepared_publication_generation: object
    cleanup_needed: bool
    terminal_cleanup_uncertain: bool
    ownership_storage_unavailable: bool
    snapshot_recovery_required: bool
    snapshot_unavailable: bool
    snapshot_finalize_needed: bool


@dataclass
class _CleanupEvidence:
    """Trial cleanup evidence to persist before releasing the run reservation."""

    reaped_attempt_ids: set[str]
    reaped_attempt_locations: dict[str, tuple[str, int, str]]
    registered_recovery_attempt_ids: set[str] = field(default_factory=set)
    reaped_attempt_states: dict[str, TrialStateName] = field(default_factory=dict)
    # What each settled attempt adds to the frozen interrupted-rerun counters, read from its row.
    reaped_attempt_reruns: dict[str, InterruptedReruns] = field(default_factory=dict)
    reaped: int = 0
    registered_attempts_reconciled: int = 0
    cleanup_recovered: int = 0
    terminated: int = 0
    retained_results: int = 0
    # Completed attempts left RUNNING because their tracker gave no answer, with the failure.
    pending_evidence: dict[str, str] = field(default_factory=dict)
    inspection_messages: dict[_AttemptRecord, str] = field(default_factory=dict)
    # The ledger a confirmed pass settled trials in, from which delivery rebuilds and sends their
    # MLflow outcomes once the recovery is committed.
    ledger: ValidatedLedger | None = None


def recover_run(
    state_dir: Path,
    run_id: str,
    *,
    confirm: bool,
    emit: Callable[[str], None],
) -> None:
    """Inspect or perform recovery while retaining its lock and write ordering.

    A confirmed pass can start evidence-read and MLflow workers, so it owns the shutdown
    signals as sync-tracking does: SIGTERM, SIGINT or SIGHUP stops those workers and ends the
    pass, and a pass stopped before it clears the run leaves it for another confirmed pass.

    :param Path state_dir: Existing, normalized MCP state directory.
    :param str run_id: Run identity to recover.
    :param bool confirm: Perform recovery instead of reporting the proposed actions.
    :param Callable emit: Report operator messages as each recovery step completes.
    :raises RunRecoveryError: The run cannot be inspected or safely recovered.
    :raises PhaseSweepShutdown: A shutdown signal stopped a confirmed pass.
    """
    try:
        store = RunStore.open_existing(state_dir)
    except UnsupportedStateFormatError as exc:
        raise RunRecoveryError(
            str(exc),
            action=OperatorAction.FRESH_NAMESPACE,
            remediation=FRESH_STATE_DIR_STEP,
        ) from None
    except ValueError as exc:
        # Not a state directory at all: the path given is what needs fixing.
        raise RunRecoveryError(
            str(exc),
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                "Pass the catalog's `state_dir`; a relative one there resolves against the "
                "catalog's directory."
            ),
        ) from None
    except UnsafePrivatePathError as exc:
        raise RunRecoveryError.rewrap(exc, str(exc)) from None
    handle = store.get(run_id)
    if handle is None:
        _recover_pre_spawn_orphan(store, run_id, confirm=confirm, emit=emit)
        return
    if handle.launch_state == "launching" and store.is_pre_spawn_orphan(run_id):
        _recover_pre_spawn_orphan(store, run_id, confirm=confirm, emit=emit)
        return
    handle, terminal_status = _resolve_launch_state(store, handle)
    # One derivation of the runner serves every decision below: a runner
    # proven absent from the host cannot come back, and a later reader's
    # different view must not mix into this recovery.
    view = store.runner_view(handle)
    needs = _recovery_needs(store, handle, terminal_status, view)
    if (
        not needs.cleanup_needed
        and not needs.snapshot_finalize_needed
        and not needs.snapshot_unavailable
    ):
        emit("No cleanup uncertainty or terminal result repair is needed for this run.")
        return

    identity = store.cleanup_identity(handle)
    if view.visibility == "unobservable":
        # The recorded PID, start time, and group are numbered in another PID
        # namespace, where they name unrelated processes: neither a liveness
        # check nor a signal would mean anything, so nothing is touched.
        raise RunRecoveryError(
            f"the runner of {run_id} cannot be inspected from here: {view.reason}",
            action=OperatorAction.FIX_CONFIG,
            remediation="Run this command from a host shell outside any sandbox or container.",
        )
    current_boot = read_boot_id()
    if needs.cleanup_needed and (identity.boot_id is None or current_boot is None):
        raise RunRecoveryError(
            "runner boot id is unavailable; refusing automated process-group cleanup"
        )
    _require_dead_runner(identity, run_id, view=view, cleanup_needed=needs.cleanup_needed)
    config = _load_recovery_config(store, handle)
    signals = signal_handler_scope() if confirm else contextlib.nullcontext()
    recovery_lock = _experiment_lock(config) if confirm else contextlib.nullcontext()
    transition_lock = store.transition_lock(handle) if confirm else contextlib.nullcontext()
    try:
        with signals, recovery_lock, transition_lock:
            _cleanup_runner(
                identity,
                run_id,
                needs,
                confirm=confirm,
                view=view,
                cleanup_recorded=store._cleanup_recovered(handle),
            )
            # The runner may have written its terminal status after the initial
            # read. Cleanup has now confirmed it is dead, so use its final status
            # before deciding whether recovery must synthesize or repair one.
            terminal_status = store.recorded_terminal_status(handle)
            needs = _recovery_needs(store, handle, terminal_status, view)
            publication_action, publication_summary = _publication_recovery_action(config, needs)
            evidence = _recover_trial_evidence(store, handle, config, needs, confirm=confirm)
            if not confirm:
                for message in evidence.inspection_messages.values():
                    emit(message)
                emit(_preflight_message(run_id, needs, evidence, publication_action))
                return

            synthesized = terminal_status is None
            if terminal_status is None:
                terminal_status = {
                    "run_id": run_id,
                    "returncode": 1,
                    "error_class": "RunnerExitedWithoutStatus",
                    "cleanup_confirmed": True,
                    "ended_at": utc_now_iso(),
                    "result_snapshot_state": "failed",
                    "result_snapshot_error": "HistoricalSnapshotUnavailable",
                }
            delivering = config.mlflow is not None and evidence.ledger is not None
            if (
                needs.snapshot_finalize_needed
                and terminal_status.get("result_snapshot_state") != "complete"
            ):
                # Reserve unfinished snapshots before cleanup can release the run.
                # A complete snapshot must stay readable if cleanup persistence fails.
                terminal_status.pop("result_snapshot_error", None)
                terminal_status["result_snapshot_state"] = "pending"
                try:
                    write_status_file(store.status_path(run_id), terminal_status)
                except (PhaseSweepError, OSError) as exc:
                    raise RunRecoveryError.rewrap(
                        exc,
                        f"failed to finalize terminal result snapshot for {run_id}: "
                        f"{type(exc).__name__}",
                    ) from None
            repairing_complete_snapshot = (
                needs.snapshot_finalize_needed
                and terminal_status.get("result_snapshot_state") == "complete"
            )
            if repairing_complete_snapshot or delivering:
                # Keep the recovery reservation while the prior frozen result stays readable,
                # and while tracking workers may start: once the cleanup record below is written,
                # the marker is all that leaves an unconfirmed status recovery-required. Reboot
                # proves processes dead, but this marker must still survive until their trial
                # evidence is reflected in the immutable snapshot.
                store.mark_cleanup_uncertain(handle)
            if needs.cleanup_needed:
                _persist_cleanup_recovery(store, handle, config, evidence)
            _finish_result_recovery(
                store,
                run_id,
                terminal_status,
                needs,
                evidence,
                publication_action,
                publication_summary,
                emit=emit,
            )
            from phasesweep.tracking.session import DeliveryTally

            tally: DeliveryTally | None = None
            if delivering:
                from phasesweep.tracking.publication import deliver_ended_generations

                assert evidence.ledger is not None
                # A tracker that just gave no answer for evidence is sent nothing.
                tally = DeliveryTally(sending=not evidence.pending_evidence)
                # Sent before the marker clears, so a tracking worker whose cleanup is
                # unconfirmed fails this command and leaves the run recovery-required, as an
                # evidence worker's does. The workers are registered under this run, so the
                # next pass resolves one through its registry entry as this run's evidence.
                # The runner is proven dead and the lock held, so every generation has ended
                # and each gets what sync-tracking would send it.
                deliver_ended_generations(config, evidence.ledger, run_id, tally, recovering=True)
            if synthesized:
                # A runner that left no status is recovery-required until one exists, and the
                # status this pass writes reports cleanup confirmed, which a marker cannot
                # outrank. Written only after the uploads, a failed or interrupted delivery
                # leaves the run for another pass, which repeats this one.
                write_status_file(store.status_path(run_id), terminal_status)
            if needs.cleanup_needed or repairing_complete_snapshot or delivering:
                store.clear_cleanup_uncertain(handle)
            if needs.cleanup_needed:
                emit(
                    f"Cleared cleanup uncertainty for {run_id}; reconciled "
                    f"{evidence.registered_attempts_reconciled} registered attempt(s), "
                    f"terminated {evidence.terminated} live process group(s), "
                    f"settled {evidence.reaped} stale trial(s), kept "
                    f"{evidence.retained_results} completed trial result(s), and confirmed "
                    f"{evidence.cleanup_recovered} cleanup-uncertain trial(s)."
                )
            elif evidence.registered_attempts_reconciled:
                emit(
                    f"Reconciled {evidence.registered_attempts_reconciled} registered MLflow "
                    f"tracking operation(s) for {run_id} and terminated {evidence.terminated} "
                    f"live process group(s). Send any records still pending with "
                    f"`{sync_tracking_command()}`."
                )
            if evidence.pending_evidence:
                # Cleanup is proven, so recovery succeeds; the next run refuses until
                # the tracker answers, and nothing here may discard the training.
                first = next(iter(evidence.pending_evidence.values())).rstrip(".")
                emit(
                    f"Left {len(evidence.pending_evidence)} completed trial(s) pending: the "
                    f"tracker could not be read for their evidence ({first}). "
                    f"{TRACKER_UNREADABLE_STEP}"
                )
            if tally is not None:
                from phasesweep.tracking.publication import delivery_counts
                from phasesweep.tracking.session import count_text, delivered_text, refused_text

                # Counted after the uploads across every generation, as delivery covered them all.
                try:
                    counts = delivery_counts(config)
                except (OSError, ValueError) as exc:
                    emit(f"MLflow: pending records could not be counted ({exc}).")
                else:
                    done = delivered_text(tally.delivered, tally.settled)
                    if counts.pending:
                        pending = f"{count_text(counts.records, counts.creations)} pending"
                        head = f"{done}; {pending}" if done else pending
                        them = "it" if counts.pending == 1 else "them"
                        emit(
                            f"MLflow: {head}. Send {them} with `{sync_tracking_command()}`."
                            + refused_text(tally.refused)
                        )
                    elif done:
                        emit(f"MLflow: {done}; none stay pending.")
    except RunRecoveryError:
        raise
    except (PhaseSweepError, OSError) as exc:
        # The chain is suppressed but the remedy is not: a lock held elsewhere
        # or a damaged publication keeps the action its own raise site chose.
        # An OSError comes from recovery's own state writes, which the operator
        # can repair; any other exception is a defect and reaches the CLI's
        # internal-error boundary with its traceback.
        raise RunRecoveryError.rewrap(exc, str(exc)) from None


def _recover_pre_spawn_orphan(
    store: RunStore, run_id: str, *, confirm: bool, emit: Callable[[str], None]
) -> None:
    """Inspect or remove an abandoned launch preparation.

    Acquires the launch lock before checking the orphan state. With confirmation,
    clears only a confirmed transactional pre-spawn orphan while holding that
    lock. The persisted launching handle must retain a free inherited lease.

    :param RunStore store: Existing run store that owns the launch reservation.
    :param str run_id: Identity of the possible pre-spawn orphan.
    :param bool confirm: Remove the orphan when true; otherwise only report the action.
    :param Callable[[str], None] emit: Callback that receives the operator-facing result.
    :raises RunRecoveryError: A launch is in progress, the run is unknown, or removal fails.
    """
    with store.launch_lock() as acquired:
        if not acquired:
            raise RunRecoveryError(
                "another MCP launch is in progress",
                action=OperatorAction.RETRY,
            )
        if store.is_pre_spawn_orphan(run_id):
            if not confirm:
                log_path = store.log_path(run_id)
                archive_path = log_path.with_suffix(".log.recovered")
                log_action = ""
                if log_path.exists() or log_path.is_symlink():
                    log_action = f" Would preserve runner log {log_path} as {archive_path}."
                elif archive_path.exists() or archive_path.is_symlink():
                    log_action = f" Runner log already preserved at {archive_path}."
                emit(
                    f"Recovery preflight for {run_id}: would remove the abandoned launch "
                    f"preparation.{log_action} Re-run with --confirm to perform that action."
                )
                return
            try:
                recovered_log = store.clear_pre_spawn_orphan(run_id)
            except ValueError as exc:
                raise RunRecoveryError(str(exc)) from None
            log_result = (
                f" Preserved runner log at {recovered_log}." if recovered_log is not None else ""
            )
            emit(
                f"Removed abandoned launch preparation for {run_id}; no runner can still "
                f"start a trainer under this identity.{log_result}"
            )
            return
    raise RunRecoveryError(
        f"unknown run id: {run_id}; pass a run id this MCP state directory records.",
        action=OperatorAction.FIX_CONFIG,
        remediation="Pass a run id the server returned for this catalog.",
    )


def _resolve_launch_state(
    store: RunStore, handle: RunHandle
) -> tuple[RunHandle, dict[str, object] | None]:
    """Resolve a recorded launch state, retrying one unsettled launch read.

    Reads the handle and status again only when the initial state is ``launching`` without a
    terminal status, then refuses recovery if that state remains unresolved.

    :param RunStore store: Existing run store containing the durable handle and status.
    :param RunHandle handle: Initially loaded handle for the requested run.
    :raises RunRecoveryError: A launching run still has no terminal status after the refresh.
    :return tuple[RunHandle, dict[str, object] | None]: Resolved handle and its terminal status,
        if recorded.
    """
    terminal_status = store.recorded_terminal_status(handle)
    if handle.launch_state == "launching" and terminal_status is None:
        refreshed_handle = store.get(handle.run_id)
        if refreshed_handle is not None:
            refreshed_status = store.recorded_terminal_status(refreshed_handle)
            if refreshed_handle.launch_state != "launching" or refreshed_status is not None:
                handle = refreshed_handle
                terminal_status = refreshed_status
        if handle.launch_state == "launching" and terminal_status is None:
            raise RunRecoveryError(
                "launch outcome is unresolved: the run handle cannot tell a failed spawn from "
                "a runner that has not saved its process identity yet. The run stays reserved; "
                "after a server crash, look for its runner on the host.",
                action=OperatorAction.RETRY,
            )
    return handle, terminal_status


def _recovery_needs(
    store: RunStore,
    handle: RunHandle,
    terminal_status: dict[str, object] | None,
    view: RunnerView,
) -> _RecoveryNeeds:
    """Derive cleanup, publication, and snapshot recovery decisions from stored evidence.

    Inspects run-store recovery state and parses the recorded status; it does not persist a
    recovery result.

    :param RunStore store: Existing run store used to inspect recovery markers.
    :param RunHandle handle: Resolved durable handle for the run.
    :param dict[str, object] | None terminal_status: Recorded terminal status, if available.
    :param RunnerView view: This recovery's one derivation of the runner.
    :raises RunRecoveryError: No immutable snapshot remains for a result that cannot be rebuilt.
    :return _RecoveryNeeds: Decisions and parsed terminal evidence used by later recovery steps.
    """
    observation = store.observe(handle, view=view)
    cleanup_required = observation.cleanup_recovery_required
    snapshot_recovery_required = observation.snapshot_recovery_required
    terminal_cleanup_uncertain = (
        terminal_status is not None
        and terminal_status.get("cleanup_confirmed") is False
        and cleanup_required
    )
    failure = terminal_status.get("failure") if terminal_status is not None else None
    failure_cause = failure.get("cause") if isinstance(failure, dict) else None
    ownership_storage_unavailable = (
        terminal_status is not None
        and terminal_status.get("generation_unavailable_reason") == "engine_generation_not_claimed"
        and isinstance(failure, dict)
        and failure.get("code") == "cleanup_uncertain"
        and isinstance(failure_cause, dict)
        and failure_cause.get("code") == "storage_unavailable"
        and failure_cause.get("stage") == "preflight"
    )
    cleanup_already_recovered = (
        terminal_status is not None
        and terminal_status.get("cleanup_confirmed") is False
        and not cleanup_required
    )
    runner_without_status = handle.launch_state == "spawned" and terminal_status is None
    cleanup_needed = cleanup_required or runner_without_status
    stored_snapshot = (
        parse_result_snapshot(terminal_status) if terminal_status is not None else None
    )
    prepared_publication_generation = (
        terminal_status.get("result_publication_generation_id")
        if terminal_status is not None
        and terminal_status.get("result_publication_state") == "prepared"
        else None
    )
    snapshot_unavailable = (
        terminal_status is not None and stored_snapshot is None
    ) or runner_without_status
    snapshot_finalize_needed = stored_snapshot is not None and (
        terminal_cleanup_uncertain
        or (
            cleanup_already_recovered
            and terminal_status is not None
            and terminal_status.get("result_snapshot_state") != "complete"
        )
        or snapshot_recovery_required
    )
    if not cleanup_needed and snapshot_unavailable and not snapshot_recovery_required:
        raise RunRecoveryError(
            "this run has no terminal result snapshot, and its results cannot be rebuilt from "
            "the shared study, which later runs may have changed.",
            remediation="No further cleanup or result repair is available for this run.",
        )
    return _RecoveryNeeds(
        terminal_status=terminal_status,
        stored_snapshot=stored_snapshot,
        prepared_publication_generation=prepared_publication_generation,
        cleanup_needed=cleanup_needed,
        terminal_cleanup_uncertain=terminal_cleanup_uncertain,
        ownership_storage_unavailable=ownership_storage_unavailable,
        snapshot_recovery_required=snapshot_recovery_required,
        snapshot_unavailable=snapshot_unavailable,
        snapshot_finalize_needed=snapshot_finalize_needed,
    )


def _surviving_runner_step(identity: ProcessIdentity, run_id: str, *, lead: str = "") -> str:
    """Return the operator step for a runner recovery found alive, naming its PID and group.

    :param ProcessIdentity identity: Recorded runner PID and process group.
    :param str run_id: The run, which names the runner when the identity records no PID.
    :param str lead: Step to take before the shared host step, ending in a space.
    :return str: The step, ending in the instruction to repeat the command.
    """
    return (
        f"{lead}{live_runner_step(identity.pid, identity.pgid, run_id)} "
        "Then repeat this recover-run command."
    )


def _live_runner_refusal(identity: ProcessIdentity, run_id: str) -> RunRecoveryError:
    """Build the refusal for a runner that is still alive.

    :param ProcessIdentity identity: Recorded runner PID and process group.
    :param str run_id: The run whose runner is alive.
    :return RunRecoveryError: The refusal, for the caller to raise.
    """
    return RunRecoveryError(
        "runner still appears live",
        action=OperatorAction.RETRY,
        remediation=_surviving_runner_step(
            identity, run_id, lead="Stop it with cancel_run if the run should end. "
        ),
    )


def _require_dead_runner(
    identity: ProcessIdentity, run_id: str, *, view: RunnerView, cleanup_needed: bool
) -> None:
    """Reject live runners and identities without a safe process-visibility proof.

    Ended boots and host-proven foreign-namespace absence need no PID probe. Other cleanup
    requires a recorded native process start time before checking liveness.

    :param ProcessIdentity identity: Recorded runner PID, start time, process group, boot ID, and PID namespace.
    :param str run_id: The run being recovered, named in a refusal.
    :param RunnerView view: This recovery's one derivation of the runner.
    :param bool cleanup_needed: Whether recovery would need to clean up the runner group.
    :raises RunRecoveryError: The runner is live or PID reuse cannot be excluded.
    """
    # PID and native process start time are unique only within one boot and PID
    # namespace, and only this namespace's numbers may be probed.
    if view.visibility != "observable":
        return
    if cleanup_needed and identity.pid is not None and identity.pid_starttime is None:
        raise RunRecoveryError(
            "runner process identity has no process start time; refusing automated recovery"
        )
    # The live runner holds the run: once cancel_run stops it, the same request
    # can proceed, while another recover-run would stop at this same check.
    if is_same_live_process(identity.pid, identity.pid_starttime):
        raise _live_runner_refusal(identity, run_id)


def _load_recovery_config(store: RunStore, handle: RunHandle) -> Experiment:
    """Load and verify the configuration snapshot bound to a run.

    :param RunStore store: Existing run store containing the config snapshot path.
    :param RunHandle handle: Handle whose run ID and config digest select the snapshot.
    :raises RunRecoveryError: The snapshot is missing, unreadable, invalid, or digest-mismatched.
    :return Experiment: Parsed experiment configuration from the verified stored snapshot.
    """
    # The snapshot is the run's own record in the state directory, pinned by
    # digest, so a missing or altered one is restored rather than rewritten.
    snapshot = store.config_snapshot_path(handle.run_id)
    if not snapshot.is_file():
        raise RunRecoveryError(
            f"run config snapshot is missing: {snapshot}.",
            action=OperatorAction.RESTORE_TREE,
        )
    try:
        return load_experiment_snapshot(
            snapshot,
            handle.config_sha256,
            source=f"run snapshot {handle.run_id}",
            config_dir=Path(handle.config_path).parent,
        )
    except OSError as exc:
        raise RunRecoveryError(
            f"cannot read run config snapshot: {snapshot}.",
            action=OperatorAction.RESTORE_TREE,
        ) from exc
    except ValueError as exc:
        raise RunRecoveryError(
            f"{exc}; refusing recovery.",
            action=OperatorAction.RESTORE_TREE,
        ) from None


def _cleanup_runner(
    identity: ProcessIdentity,
    run_id: str,
    needs: _RecoveryNeeds,
    *,
    confirm: bool,
    view: RunnerView,
    cleanup_recorded: bool,
) -> None:
    """Recheck the recorded runner group; confirmed cleanup holds the experiment lock.

    Ended boots and host-proven absent groups are neither probed nor signalled.

    :param ProcessIdentity identity: Recorded runner process identity and process-group ID.
    :param str run_id: The run being recovered, named in a refusal.
    :param _RecoveryNeeds needs: Decisions indicating whether runner cleanup is required.
    :param bool confirm: Enable liveness checks and any required process-group cleanup.
    :param RunnerView view: This recovery's one derivation of the runner.
    :param bool cleanup_recorded: Prior durable recovery evidence already confirms group cleanup.
    :raises RunRecoveryError: A runner is still live or process-group cleanup remains uncertain.
    """
    if view.visibility != "observable":
        return
    # Keep the lock from this liveness check through every signal, study
    # mutation, and recovery-state write in recover_run.
    if confirm and is_same_live_process(identity.pid, identity.pid_starttime):
        raise _live_runner_refusal(identity, run_id)
    if (
        needs.cleanup_needed
        and confirm
        and not cleanup_recorded
        and not kill_stale_group(
            identity.pid,
            identity.pid_starttime,
            pgid=identity.pgid,
            grace_seconds=RUNNER_STOP_GRACE_SECONDS,
        )
    ):
        raise RunRecoveryError(
            "runner process-group cleanup is still uncertain",
            remediation=_surviving_runner_step(identity, run_id),
        )


def _publication_recovery_action(
    config: Experiment, needs: _RecoveryNeeds
) -> tuple[str | None, Mapping[str, object] | None]:
    """Choose how to reconcile a prepared result publication.

    :param Experiment config: Experiment whose last-success publication pointer is inspected.
    :param _RecoveryNeeds needs: Recorded prepared generation and other recovery decisions.
    :raises RunRecoveryError: The publication pointer cannot be interpreted safely.
    :return tuple[str | None, Mapping[str, object] | None]: The action and its validated
        publication summary. The action is ``"commit"`` when the authenticated pointer
        names the prepared generation, ``"abort"`` when an authenticated pointer names
        another generation or is absent, or ``None`` when none was prepared. The summary
        is present only for ``"commit"``.
    """
    if isinstance(needs.prepared_publication_generation, str):
        publication = _resolve_publication_pointer(config)
        if publication.state == "ok":
            if publication.generation_id == needs.prepared_publication_generation:
                assert publication.validated is not None
                return "commit", publication.validated.summary
            return "abort", None
        if publication.state == "absent":
            return "abort", None
        raise RunRecoveryError(
            "the prepared run result cannot be reconciled because the "
            "last-success publication is invalid or unreadable.",
            action=OperatorAction.RESTORE_TREE,
        )
    return None, None


def _load_recovery_studies(
    config: Experiment, needs: _RecoveryNeeds, *, confirm: bool = False
) -> tuple[ValidatedLedger, dict[str, tuple[optuna.Study, ...]]]:
    """Validate study ownership and load phases needed for trial cleanup recovery.

    Validate before opening or writing. Confirmed recovery holds the experiment lock and
    repairs an incomplete final journal record; inspection leaves it unchanged. Reject
    studies bound to another artifact root and leave unclaimed studies unclaimed. Every study
    of each phase is loaded, whatever values its parents' winners addressed it by, since the
    run may have left a trial RUNNING in any of them.

    When ownership storage was unavailable, verify published phase history before treating
    the run as owning no trials. Preserve engine refusal messages and remediation.

    :param Experiment config: Experiment defining phase names and storage locations.
    :param _RecoveryNeeds needs: Recovery decisions that may require published-history checks.
    :param bool confirm: The caller holds the experiment lock for a confirmed
        recovery, so a partial final journal record may be repaired.
    :raises RunRecoveryError: The ledger is refused, a phase study belongs to
        another artifact root, or required storage or published studies cannot
        be read.
    :return tuple[ValidatedLedger, dict[str, tuple[optuna.Study, ...]]]: The validated ledger,
        and every loadable study of each phase, oldest first, keyed by phase name.
    """
    # A storage refusal gains a recover-run retry here, but that retry cannot
    # succeed until the ledger is back, so these wraps route to restoring it.
    recovery_step = " Repair the storage ledger, then run the same recover-run command again."
    try:
        ledger = validate_ledger(config)
        if confirm:
            repair_incomplete_journal_record(ledger)
    except (
        ArtifactRootConflictError,
        StudySchemaMismatchError,
        IncompleteJournalRecordError,
    ) as exc:
        raise RunRecoveryError.rewrap(exc, str(exc)) from exc
    except StudyStorageUnavailableError as exc:
        raise RunRecoveryError(
            f"{exc}{recovery_step}", action=OperatorAction.RESTORE_LEDGER
        ) from exc
    loaded_studies: dict[str, tuple[optuna.Study, ...]] = {}
    for phase in config.phases:
        try:
            studies = open_existing_studies(ledger, phase.name)
        except StudyStorageUnavailableError as exc:
            raise RunRecoveryError(
                f"{exc}{recovery_step}", action=OperatorAction.RESTORE_LEDGER
            ) from exc
        for study in studies:
            try:
                _check_study_artifact_root(study, config)
            except ArtifactRootConflictError as exc:
                # The config is the run's digest-pinned snapshot, resolved
                # against the config directory recorded at launch, so only the
                # filesystem can have moved the root away: restore it, not the
                # config the claim path fixes.
                raise RunRecoveryError.rewrap(
                    exc, str(exc), action=OperatorAction.RESTORE_TREE
                ) from exc
        if studies:
            loaded_studies[phase.name] = tuple(studies)
    if needs.ownership_storage_unavailable:
        try:
            _check_published_phase_studies(
                config,
                loaded_studies,
                from_phase=(
                    json_optional_text(needs.terminal_status, "from_phase")
                    if needs.terminal_status is not None and "from_phase" in needs.terminal_status
                    else None
                ),
            )
        except (PublishedStudyMissingError, StudyStorageUnavailableError) as exc:
            raise RunRecoveryError(
                f"{exc}{recovery_step}",
                action=OperatorAction.RESTORE_LEDGER,
            ) from exc
    return ledger, loaded_studies


def _recover_trial_evidence(
    store: RunStore,
    handle: RunHandle,
    config: Experiment,
    needs: _RecoveryNeeds,
    *,
    confirm: bool,
) -> _CleanupEvidence:
    """Collect attributable cleanup evidence, optionally reconciling attempts and trials.

    When cleanup is needed, both modes read run, registry, tracking-receipt, and study evidence
    through the same cleanup helpers. Confirmed recovery lets them signal and write; preflight
    only validates and does not persist the collected run evidence.
    A pending publication snapshot can precede MLflow uploads, so recover its run's tracking
    operations before finalizing the snapshot that holds its slot.

    :param RunStore store: Existing run store containing prior cleanup evidence and attempt IDs.
    :param RunHandle handle: Durable handle for the run being recovered.
    :param Experiment config: Experiment used to load attempt registries and phase studies.
    :param _RecoveryNeeds needs: Decisions indicating whether trial cleanup is required.
    :param bool confirm: Reconcile registered attempts and trials when true; otherwise inspect
        the corresponding evidence for the preflight report.
    :raises RunRecoveryError: Required studies are unavailable or evidence cannot support cleanup.
    :return _CleanupEvidence: Cleanup counts, run-attributable evidence, and registered attempts
        to retire.
    """
    run_id = handle.run_id
    reaped_ids, reaped_locations = store.cleanup_recovered_attempt_evidence(handle)
    evidence = _CleanupEvidence(reaped_ids, reaped_locations)
    causal_attempt_ids = store.cleanup_uncertain_attempt_ids(handle)
    inspected_attempts: dict[str, _AttemptRecord] = {}
    inspected_studies = 0
    loaded_studies: dict[str, tuple[optuna.Study, ...]] = {}
    if needs.cleanup_needed:
        ledger, loaded_studies = _load_recovery_studies(config, needs, confirm=confirm)
        active_report = _PreflightCleanupReport(inspection_messages={} if not confirm else None)
        registered_attempts = _preflight_active_attempts(
            config, active_report, confirm=confirm, retain_recovery_evidence=True
        )
        evidence.reaped += active_report.reaped_running_trials
        evidence.cleanup_recovered += active_report.cleanup_recovered_trials
        if confirm:
            registered_evidence = active_report.recovered_attempt_generations
            # An entry without its receipt stays registered: it is still the
            # only proof of that cleanup for any generation but this run's.
            evidence.registered_recovery_attempt_ids.update(
                active_report.recovered_attempt_ids - active_report.unreceipted_attempt_ids
            )
        else:
            # Preflight cannot know which entries a confirmed pass will reap,
            # so every registered attempt stands as potential evidence.
            registered_evidence = registered_attempts
        evidence.registered_attempts_reconciled = len(registered_attempts)
        evidence.reaped_attempt_ids.update(
            attempt_id
            for attempt_id, generation_id in registered_evidence.items()
            if generation_id == run_id or attempt_id in causal_attempt_ids
        )
        # A tracking operation owns no trial, so another pass may have retired
        # its registry entry; the receipt that pass left is the same evidence.
        evidence.reaped_attempt_ids.update(
            operation_id
            for operation_id, generation_id in _tracking_cleanup_receipts(config).items()
            if generation_id == run_id or operation_id in causal_attempt_ids
        )
        every = [(each, s) for each in config.phases for s in loaded_studies.get(each.name, ())]
        try:
            for phase, study in every:
                inspected_studies += 1
                # The study ledger precedes the run recovery record. Read evidence
                # left by an interrupted pass before this pass can append to it.
                previously_recovered = _previously_recovered_attempt_locations(
                    study, phase.name, run_id, causal_attempt_ids=causal_attempt_ids
                )
                evidence.reaped_attempt_ids.update(previously_recovered)
                evidence.reaped_attempt_locations.update(previously_recovered)
                evidence.cleanup_recovered += _recover_cleanup_uncertain_trials(
                    study,
                    config,
                    phase.name,
                    confirm=confirm,
                    recovered_attempts=inspected_attempts,
                    process_actions=active_report.process_actions,
                    inspection_messages=active_report.inspection_messages,
                )
                evidence.reaped += _reap_stale_trials(
                    study,
                    config,
                    phase.name,
                    confirm=confirm,
                    recovered_attempts=inspected_attempts,
                    process_actions=active_report.process_actions,
                    inspection_messages=active_report.inspection_messages,
                    report=active_report,
                )
        finally:
            if confirm and (
                evidence.reaped
                or evidence.cleanup_recovered
                or inspected_attempts
                or evidence.reaped_attempt_locations
            ):
                _refresh_recovered_trials_csv(
                    loaded_studies, config, settled=active_report.settled_studies.values()
                )
        evidence.terminated = sum(active_report.process_actions.values())
        evidence.retained_results = active_report.retained_results
        evidence.pending_evidence = active_report.unreadable_evidence
        evidence.inspection_messages = active_report.inspection_messages or {}
        if confirm:
            evidence.ledger = ledger
        for attempt_id, record in inspected_attempts.items():
            if record.generation_id == run_id or attempt_id in causal_attempt_ids:
                evidence.reaped_attempt_ids.add(attempt_id)
                if record.generation_id is not None and record.trial_number is not None:
                    evidence.reaped_attempt_locations[attempt_id] = (
                        record.phase_name,
                        record.trial_number,
                        record.generation_id,
                    )
    elif (
        config.mlflow is not None
        and needs.snapshot_recovery_required
        and needs.terminal_status is not None
        and needs.terminal_status.get("result_publication_state") is not None
    ):
        # Publication records trainer cleanup before mirroring. A hard exit during the
        # mirror can leave a tracking operation registered under this run.
        validate_ledger(config)
        tracking_report = _PreflightCleanupReport(inspection_messages={} if not confirm else None)
        evidence.registered_attempts_reconciled = len(
            _preflight_active_attempts(
                config,
                tracking_report,
                confirm=confirm,
                tracking_only=True,
                generation_id=run_id,
            )
        )
        evidence.terminated = sum(tracking_report.process_actions.values())
        evidence.inspection_messages = tracking_report.inspection_messages or {}
    if confirm and needs.stored_snapshot is not None:
        captured = [
            attempt
            for phase in needs.stored_snapshot.status.phases
            for attempt in phase.running_attempts or ()
        ]
        pending_ids = {
            attempt.attempt_id
            for attempt in captured
            if attempt.recovers_as == "EVIDENCE_PENDING" and attempt.attempt_id is not None
        } & evidence.reaped_attempt_ids
        # Each settled result also adds what the frozen interrupted-rerun counters count of it.
        if captured and evidence.reaped_attempt_locations:
            if not loaded_studies:
                _ledger, loaded_studies = _load_recovery_studies(config, needs, confirm=confirm)
            for phase_name, studies in loaded_studies.items():
                producers = producing_attempts(studies)
                for attempt_id, owner in producers.items():
                    trial = owner.trial
                    if (
                        attempt_id not in evidence.reaped_attempt_ids
                        or not trial.state.is_finished()
                    ):
                        continue
                    location = evidence.reaped_attempt_locations.get(attempt_id)
                    generation = trial.user_attrs.get(GENERATION_ID_ATTR)
                    if location != (phase_name, trial.number, generation):
                        continue
                    if attempt_id in pending_ids:
                        evidence.reaped_attempt_states[attempt_id] = _trial_count_state(
                            trial, config
                        )
                    evidence.reaped_attempt_reruns[attempt_id] = _interrupted_reruns(
                        owner.rows.values(), producers=producers, counted={trial.number}
                    )
    _require_cleanup_evidence(needs, evidence, inspected_studies)
    return evidence


def _require_cleanup_evidence(
    needs: _RecoveryNeeds, evidence: _CleanupEvidence, inspected_studies: int
) -> None:
    """Require evidence before clearing terminal cleanup uncertainty.

    An ownership storage failure may have occurred before a trial was allocated, so it is allowed
    to proceed without reaped attempts after the applicable registry and study inspection.

    :param _RecoveryNeeds needs: Decisions including terminal uncertainty and storage ownership.
    :param _CleanupEvidence evidence: Attributable attempts and trial cleanup results observed.
    :param int inspected_studies: Number of phase studies examined for cleanup evidence.
    :raises RunRecoveryError: Terminal uncertainty lacks attributable cleanup evidence.
    """
    # An ownership read can fail before this run allocates a trial. Successful
    # registry/study inspection resolves that failure without run-owned trials.
    if (
        needs.terminal_cleanup_uncertain
        and not evidence.reaped_attempt_ids
        and not needs.ownership_storage_unavailable
    ):
        if inspected_studies == 0:
            detail = "no existing Optuna studies could be loaded from the run snapshot storage"
        else:
            detail = (
                "no RUNNING trial reaped, no cleanup-uncertain trial, no earlier recovery "
                "pass or tracking cleanup"
            )
        raise RunRecoveryError(
            "runner status recorded cleanup_confirmed=false, but recovery found no "
            f"trial-level cleanup evidence ({detail}), so cleanup uncertainty stays."
        )


def _preflight_message(
    run_id: str, needs: _RecoveryNeeds, evidence: _CleanupEvidence, publication_action: str | None
) -> str:
    """Format the operator message describing a confirmed recovery's planned actions.

    :param str run_id: Identity of the run named in the operator message.
    :param _RecoveryNeeds needs: Decisions determining which recovery actions are described.
    :param _CleanupEvidence evidence: Counts included for proposed attempt and trial recovery.
    :param str | None publication_action: Prepared-publication action, if one is required.
    :return str: Preflight message instructing the operator to re-run with confirmation.
    """
    actions = []
    if needs.cleanup_needed:
        actions.append(
            "clean up the runner's process group, "
            f"reconcile {evidence.registered_attempts_reconciled} registered attempt(s), "
            f"terminate {evidence.terminated} live process group(s), "
            f"settle {evidence.reaped} stale trial(s) and recover "
            f"{evidence.cleanup_recovered} cleanup-uncertain trial(s)"
        )
    elif evidence.registered_attempts_reconciled:
        actions.append(
            f"reconcile {evidence.registered_attempts_reconciled} registered MLflow tracking "
            f"operation(s) and terminate {evidence.terminated} live process group(s)"
        )
    if needs.snapshot_finalize_needed:
        if publication_action == "commit":
            actions.append(
                "bind the prepared snapshot to its committed publication and "
                "finalize it with cleanup evidence"
            )
        elif publication_action == "abort":
            actions.append(
                "record the prepared generation as unpublished and finalize its stored snapshot"
            )
        else:
            actions.append("finalize the stored terminal snapshot with cleanup evidence")
    elif needs.snapshot_unavailable:
        actions.append("record that the historical terminal snapshot is unavailable")
    return (
        f"Recovery preflight for {run_id}: would {' and '.join(actions)}. "
        "Re-run with --confirm to perform those actions."
    )


def _persist_cleanup_recovery(
    store: RunStore,
    handle: RunHandle,
    config: Experiment,
    evidence: _CleanupEvidence,
) -> None:
    """Persist cleanup evidence and retire recovered attempts before finalization.

    Atomically writes the evidence record before retiring registered attempts. The caller clears
    the run's cleanup-uncertain marker only after terminal result recovery succeeds.

    :param RunStore store: Existing run store that receives the cleanup recovery record.
    :param RunHandle handle: Durable handle whose cleanup uncertainty is being cleared.
    :param Experiment config: Experiment used to retire registered active attempts.
    :param _CleanupEvidence evidence: Attributable cleanup counts, IDs, and trial locations.
    """
    run_id = handle.run_id
    payload = {
        "run_id": run_id,
        "config_sha256": handle.config_sha256,
        "recovered_at": utc_now_iso(),
        "cleanup_confirmed": True,
        "reaped_running_trials": evidence.reaped,
        "registered_attempts_reconciled": evidence.registered_attempts_reconciled,
        "reaped_attempt_ids": sorted(evidence.reaped_attempt_ids),
        "reaped_attempt_locations": {
            attempt_id: {
                "phase": phase_name,
                "trial_number": trial_number,
                "generation_id": generation_id,
            }
            for attempt_id, (phase_name, trial_number, generation_id) in sorted(
                evidence.reaped_attempt_locations.items()
            )
        },
        "cleanup_uncertain_terminal_trials": evidence.cleanup_recovered,
    }
    private_atomic_write_text(
        store.cleanup_recovery_path(run_id), json.dumps(payload, indent=2) + "\n"
    )
    for attempt_id in evidence.registered_recovery_attempt_ids:
        _retire_active_attempt(config, attempt_id)


def _finish_result_recovery(
    store: RunStore,
    run_id: str,
    terminal_status: dict[str, object],
    needs: _RecoveryNeeds,
    evidence: _CleanupEvidence,
    publication_action: str | None,
    publication_summary: Mapping[str, object] | None,
    *,
    emit: Callable[[str], None],
) -> None:
    """Persist terminal snapshot recovery and reconcile a prepared publication.

    May write a failed state for interrupted finalization, update publication fields, and persist
    finalization of the immutable stored snapshot. It reports an unavailable historical snapshot
    without rebuilding it from mutable shared study state.

    :param RunStore store: Existing run store containing the terminal status file.
    :param str run_id: Identity of the run whose result state is being recovered.
    :param dict[str, object] terminal_status: Mutable recorded status updated during recovery.
    :param _RecoveryNeeds needs: Decisions governing unavailable, pending, and final snapshots.
    :param _CleanupEvidence evidence: Confirmed attempt IDs and locations for finalization.
    :param str | None publication_action: ``"commit"``, ``"abort"``, or no publication action.
    :param Mapping[str, object] | None publication_summary: Validated summary for a committed
        prepared publication.
    :param Callable[[str], None] emit: Callback that receives result-recovery messages.
    :raises RunRecoveryError: Finalizing a required stored snapshot fails.
    """
    if needs.snapshot_recovery_required and needs.stored_snapshot is None:
        terminal_status["result_snapshot_state"] = "failed"
        terminal_status["result_snapshot_error"] = "InterruptedFinalization"
        write_status_file(store.status_path(run_id), terminal_status)
    if publication_action is not None:
        assert needs.stored_snapshot is not None
        if publication_action == "commit":
            assert isinstance(needs.prepared_publication_generation, str)
            assert publication_summary is not None
            terminal_status["result_snapshot"] = mark_result_snapshot_published(
                needs.stored_snapshot.model_dump(mode="json"),
                generation_id=needs.prepared_publication_generation,
                published_summary=publication_summary,
            )
            terminal_status["result_publication_state"] = "committed"
        else:
            terminal_status["returncode"] = 1
            terminal_status["error_class"] = "PublicationNotCommitted"
            terminal_status["failure"] = FailurePayload(
                code="publication_not_committed",
                stage="execution",
                retryable=True,
                actor="agent",
                remediation=(
                    "Recovery could not confirm this run as the published result; "
                    f"{NEW_RUN_RESUMES}."
                ),
            ).model_dump(mode="json", exclude_none=True)
            terminal_status.pop("result_publication_state", None)
            terminal_status.pop("result_publication_generation_id", None)
    if needs.snapshot_finalize_needed:
        _finalize_stored_terminal_result_snapshot(
            store,
            run_id,
            terminal_status,
            confirmed_attempt_ids=evidence.reaped_attempt_ids,
            confirmed_attempt_locations=evidence.reaped_attempt_locations,
            confirmed_attempt_states=evidence.reaped_attempt_states,
            confirmed_attempt_reruns=evidence.reaped_attempt_reruns,
        )
        emit(f"Finalized stored terminal result snapshot for {run_id}.")
    elif needs.snapshot_unavailable:
        emit(
            f"Historical terminal result snapshot for {run_id} is unavailable and was "
            "not rebuilt from mutable shared state."
        )


def _finalize_stored_terminal_result_snapshot(
    store: RunStore,
    run_id: str,
    terminal_status: dict[str, object],
    *,
    confirmed_attempt_ids: set[str],
    confirmed_attempt_locations: dict[str, tuple[str, int, str]],
    confirmed_attempt_states: Mapping[str, TrialStateName] | None = None,
    confirmed_attempt_reruns: Mapping[str, InterruptedReruns] | None = None,
) -> None:
    """Finalize and persist the stored snapshot without losing a completed prior view.

    :param RunStore store: Existing run store containing the terminal status.
    :param str run_id: Run whose stored terminal snapshot should be finalized.
    :param dict[str, object] terminal_status: Validated terminal process status to enrich.
    :param set[str] confirmed_attempt_ids: Exact attempts durably reconciled to terminal states.
    :param dict[str, tuple[str, int, str]] confirmed_attempt_locations: Phase, trial, and generation of reconciled attempts.
    :param Mapping[str, TrialStateName] | None confirmed_attempt_states: Actual terminal state of pending evidence.
    :param Mapping[str, InterruptedReruns] | None confirmed_attempt_reruns: What each reconciled
        attempt adds to the interrupted-rerun counters, defaults to nothing.
    :raises RunRecoveryError: The stored snapshot is unavailable or persistence fails.
    """
    snapshot = parse_result_snapshot(terminal_status)
    if snapshot is None:
        raise RunRecoveryError(
            f"run {run_id} has no immutable snapshot to finalize; refusing to read current "
            "shared state as historical evidence"
        )
    prior_state = terminal_status.get("result_snapshot_state")
    raw_snapshot = snapshot.model_dump(mode="json")
    try:
        terminal_status["result_snapshot"] = finalize_result_snapshot(
            raw_snapshot,
            confirmed_attempt_ids=confirmed_attempt_ids,
            confirmed_attempt_locations=confirmed_attempt_locations,
            confirmed_attempt_states=confirmed_attempt_states,
            confirmed_attempt_reruns=confirmed_attempt_reruns,
        )
        terminal_status["result_snapshot_state"] = "complete"
        write_status_file(store.status_path(run_id), terminal_status)
    except Exception as exc:
        # Whatever failed, the prior frozen view is put back before it propagates.
        terminal_status["result_snapshot"] = raw_snapshot
        terminal_status["result_snapshot_state"] = prior_state
        if prior_state != "complete":
            terminal_status["result_snapshot_error"] = type(exc).__name__
            with contextlib.suppress(Exception):
                write_status_file(store.status_path(run_id), terminal_status)
        # Only a refusal or the status write's filesystem failure is the
        # operator's to repair; anything else is a defect and keeps its traceback.
        if not isinstance(exc, (PhaseSweepError, OSError)):
            raise
        raise RunRecoveryError.rewrap(
            exc, f"failed to finalize terminal result snapshot for {run_id}: {type(exc).__name__}"
        ) from None
