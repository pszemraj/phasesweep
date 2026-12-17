"""Operator recovery of MCP process cleanup and stored terminal results."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import optuna

from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import (
    _check_published_phase_studies,
    _check_study_artifact_root,
    refuse_copy_sharing_original,
)
from phasesweep.engine.cleanup import RecoveryPass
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
    refuse_missing_tree,
    repair_incomplete_journal_record,
    validate_ledger,
)
from phasesweep.engine.locking import _experiment_lock, unreachable_launch_path
from phasesweep.engine.optuna import _trial_count_state
from phasesweep.engine.paths import _artifact_root_identity, _experiment_dir
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.state import (
    GENERATION_ID_ATTR,
    InterruptedReruns,
    TrialStateName,
    _interrupted_reruns,
)
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.mcp.errors import (
    LAUNCH_LOCK_BUSY,
    NEW_RUN_RESUMES,
    CatalogError,
    UnknownExperimentError,
    foreign_runner_step,
    live_runner_step,
)
from phasesweep.mcp.failures import failure_payload
from phasesweep.mcp.registry import RegisteredExperiment, Registry
from phasesweep.mcp.runs import (
    FRESH_STATE_DIR_STEP,
    RUNNER_STOP_GRACE_SECONDS,
    DamagedStateError,
    ProcessIdentity,
    RunHandle,
    RunnerView,
    RunStore,
    TerminalStatus,
    UnsupportedStateFormatError,
    handle_in_tree,
    holds_run_generation,
    holds_run_or_prior_generation,
    write_status_file,
)
from phasesweep.mcp.snapshots import (
    RunResultSnapshot,
    finalize_result_snapshot,
    mark_result_snapshot_published,
    parse_result_snapshot,
)
from phasesweep.runtime.files import private_atomic_write_text
from phasesweep.runtime.json import json_required, json_text
from phasesweep.runtime.reaper import (
    FOREIGN_NAMESPACE_STEP,
    foreign_pid_namespace_reason,
    is_same_live_process,
    kill_stale_group,
    read_boot_id,
    recorded_process_blocker,
)
from phasesweep.runtime.shutdown import signal_handler_scope
from phasesweep.runtime.terminal import INDENT, command_line
from phasesweep.runtime.time import utc_now_iso


class RunRecoveryError(PhaseSweepError):
    """An operator recovery request cannot be completed safely."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


#: Why a run that stored no snapshot has no results, as the pass that settles it and every
#: later one say it.
_NO_SNAPSHOT = (
    "it has no terminal result snapshot, and none is rebuilt from the shared study, which later "
    "runs may have changed"
)


def confirm_command(state_dir: Path, run_id: str, catalog: Path | None) -> str:
    """Spell the confirmed ``mcp recover-run`` command for one run, whole, for the operator to paste.

    :param Path state_dir: The MCP state directory as the command resolved it.
    :param str run_id: The run to recover.
    :param Path | None catalog: The catalog that locates a moved project, or ``None``.
    :return str: The shell-quoted command, ending with ``--confirm``.
    """
    located = () if catalog is None else ("--catalog", str(catalog))
    return command_line(
        "mcp",
        "recover-run",
        "--state-dir",
        str(state_dir),
        "--run-id",
        run_id,
        *located,
        "--confirm",
    )


def _emit_confirm_step(emit: Callable[[str], None], command: str) -> None:
    """Follow a preview with the command that performs it, whole on its own line.

    :param Callable[[str], None] emit: Receives each output line.
    :param str command: The confirmed command from :func:`confirm_command`.
    """
    emit("")
    emit("Recover the run:")
    emit(f"{INDENT}{command}")


@dataclass(frozen=True)
class _RecoveryNeeds:
    """Recovery decisions derived from the recorded run and its existing evidence."""

    terminal_status: TerminalStatus | None
    stored_snapshot: RunResultSnapshot | None
    complete_snapshot: bool
    prepared_publication_generation: str | None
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
    recovery: RecoveryPass
    reaped_attempt_states: dict[str, TrialStateName] = field(default_factory=dict)
    # What each settled attempt adds to the frozen interrupted-rerun counters, read from its row.
    reaped_attempt_reruns: dict[str, InterruptedReruns] = field(default_factory=dict)
    registered_attempts_reconciled: int = 0
    # The ledger a confirmed pass settled trials in, from which delivery rebuilds and sends their
    # MLflow outcomes once the recovery is committed.
    ledger: ValidatedLedger | None = None


def recover_run(
    state_dir: Path,
    run_id: str,
    *,
    confirm: bool,
    emit: Callable[[str], None],
    catalog: Path | None = None,
) -> None:
    """Inspect or perform recovery while retaining its lock and write ordering.

    A preview ends with the command that confirms it. A run with nothing left to clean up or
    repair is reported as settled, by a preview and a confirmed pass alike.

    A confirmed pass can start evidence-read and MLflow workers, so it owns the shutdown
    signals as sync-tracking does: SIGTERM, SIGINT or SIGHUP stops those workers and ends the
    pass, and a pass stopped before it clears the run leaves it for another confirmed pass.

    :param Path state_dir: Existing, normalized MCP state directory.
    :param str run_id: Run identity to recover.
    :param bool confirm: Perform recovery instead of reporting the proposed actions.
    :param Callable emit: Report operator messages as each recovery step completes.
    :param Path | None catalog: The catalog that lists the run's experiment where its project
        is now, needed after the project moved and for a first run killed before its claim,
        defaults to None.
    :raises RunRecoveryError: The run cannot be inspected or safely recovered.
    :raises PhaseSweepShutdown: A shutdown signal stopped a confirmed pass.
    """
    try:
        store = RunStore(state_dir, existing=True)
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
    except DamagedStateError as exc:
        raise RunRecoveryError.rewrap(exc, str(exc)) from None
    command = confirm_command(state_dir, run_id, catalog)
    handle = store.get(run_id)
    if handle is None or (handle.launch_state == "launching" and store.is_pre_spawn_orphan(run_id)):
        _recover_pre_spawn_orphan(store, run_id, confirm=confirm, emit=emit, command=command)
        return
    handle = _resolve_launch_state(store, handle)
    # One derivation of the runner serves every decision below: a runner that
    # let go of its lease cannot take it back, and a later reader's different
    # view must not mix into this recovery.
    view = store.runner_view(handle)
    needs = _recovery_needs(store, handle, view)
    if (
        not needs.cleanup_needed
        and not needs.snapshot_finalize_needed
        and not needs.snapshot_recovery_required
    ):
        # Settled: a run without a stored snapshot stays without one, since its results are
        # never rebuilt from the shared study.
        emit(
            f"Nothing is left to clean up for run {run_id}, and its results are unavailable: "
            f"{_NO_SNAPSHOT}."
            if needs.snapshot_unavailable
            else "No cleanup uncertainty or terminal result repair is needed for this run."
        )
        return

    identity = store.cleanup_identity(handle)
    current_boot = read_boot_id()
    # Without the boot id and, for a runner this host can probe, its start time, a recorded
    # PID may name a reused process, which cleanup must not signal.
    if needs.cleanup_needed and (
        identity.boot_id is None
        or current_boot is None
        or (
            view.visibility == "observable"
            and identity.pid is not None
            and identity.pid_starttime is None
        )
    ):
        raise RunRecoveryError(
            "runner boot id or process start time is unavailable; refusing automated "
            "process-group cleanup"
        )
    # A live runner holds the experiment lock, so it is refused before the lock is taken.
    _require_dead_runner(identity, run_id, view=view)
    try:
        entry = _entry_holding_run(
            state_dir,
            handle,
            catalog,
            claimed_none=needs.terminal_status is not None
            and needs.terminal_status.get("generation_unavailable_reason")
            == "engine_generation_not_claimed",
        )
    except RunRecoveryError:
        _refuse_dangling_tree(store, handle)
        raise
    try:
        config = store.load_config_snapshot(handle, entry)
    except (OSError, ValueError) as exc:
        # The snapshot is pinned by digest, so a missing or altered one is restored, not rewritten.
        detail = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise RunRecoveryError(
            f"run config snapshot {store.config_snapshot_path(run_id)} is unusable: {detail}.",
            action=OperatorAction.RESTORE_TREE,
        ) from None
    tree_stands = _run_tree_stands(config, handle, needs)
    signals = signal_handler_scope() if confirm else contextlib.nullcontext()
    recovery_lock = (
        _experiment_lock(config) if confirm and tree_stands else contextlib.nullcontext()
    )
    transition_lock = store.transition_lock(handle) if confirm else contextlib.nullcontext()
    try:
        with signals, recovery_lock, transition_lock:
            if confirm:
                # The lock is held from this recheck through every signal and write below.
                _require_dead_runner(
                    identity,
                    run_id,
                    view=view,
                    stop_group=needs.cleanup_needed and store.cleanup_recovery(handle) is None,
                )
                # The runner may have written its terminal status after the initial
                # read. Cleanup has now confirmed it is dead, so use its final status
                # before deciding whether recovery must synthesize or repair one.
                needs = _recovery_needs(store, handle, view)
            terminal_status = None if needs.terminal_status is None else dict(needs.terminal_status)
            publication_action, publication_summary = _publication_recovery_action(config, needs)
            evidence = _recover_trial_evidence(
                store, handle, config, needs, confirm=confirm, tree_stands=tree_stands
            )
            if not confirm:
                for message in (evidence.recovery.report.inspection_messages or {}).values():
                    emit(message)
                emit(_preflight_message(run_id, needs, evidence, publication_action))
                _emit_confirm_step(emit, command)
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
            keep_reservation = delivering or (
                needs.snapshot_finalize_needed and needs.complete_snapshot
            )
            if keep_reservation:
                # Keep the recovery reservation while the prior frozen result stays readable,
                # and while tracking workers may start: once the cleanup record below is written,
                # the marker is all that leaves an unconfirmed status recovery-required. Reboot
                # proves processes dead, but this marker must still survive until their trial
                # evidence is reflected in the immutable snapshot.
                store.mark_cleanup_uncertain(handle)
            if needs.cleanup_needed:
                _persist_cleanup_recovery(store, handle, evidence)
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
            from phasesweep.tracking.session import SYNC_TRACKING_STEP, DeliveryTally

            pending_evidence = evidence.recovery.report.unreadable_evidence
            tally: DeliveryTally | None = None
            if delivering:
                from phasesweep.tracking.publication import deliver_ended_generations

                assert evidence.ledger is not None
                # A tracker that just gave no answer for evidence is sent nothing.
                tally = DeliveryTally(sending=not pending_evidence)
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
            if needs.cleanup_needed or keep_reservation:
                store.clear_cleanup_uncertain(handle)
            store.remove_settled_lease(handle)
            if needs.cleanup_needed:
                done = _cleanup_actions(evidence, trials=True, done=True)
                emit(f"Cleared cleanup uncertainty for {run_id}{f'; {done}' if done else ''}.")
            elif evidence.registered_attempts_reconciled:
                emit(
                    f"For {run_id}: {_cleanup_actions(evidence, trials=False, done=True)}. "
                    f"Send any records still pending with {SYNC_TRACKING_STEP}."
                )
            if pending_evidence:
                # Cleanup is proven, so recovery succeeds; the next run refuses until
                # the tracker answers, and nothing here may discard the training.
                first = next(iter(pending_evidence.values())).rstrip(".")
                emit(
                    f"Left {len(pending_evidence)} completed trial(s) pending: the "
                    f"tracker could not be read for their evidence ({first}). "
                    f"{TRACKER_UNREADABLE_STEP}"
                )
            if tally is not None:
                from phasesweep.tracking.publication import report_delivery

                report_delivery(config, run_id, tally, recovering=True)
    except RunRecoveryError:
        raise
    except (PhaseSweepError, OSError) as exc:
        # The chain is suppressed but the remedy is not: a lock held elsewhere
        # or a damaged publication keeps the action its own raise site chose.
        # An OSError comes from recovery's own state writes, which the operator
        # can repair; any other exception is a defect and reaches the CLI's
        # internal-error boundary with its traceback.
        raise RunRecoveryError.rewrap(exc, str(exc)) from None


def _refuse_dangling_tree(store: RunStore, handle: RunHandle) -> None:
    """Refuse with the dangling link a run's tree lies behind, as on a drive that is not mounted.

    Such a tree holds no generation and no config path is gone, so the link, not a moved or
    replaced project, is what the operator repairs.

    :param RunStore store: The run's MCP state.
    :param RunHandle handle: The run being recovered.
    :raises RunRecoveryError: A link on the recorded config's artifact or journal path dangles,
        or its bound tree's journal directory is missing (:func:`unreachable_launch_path`).
    """
    try:
        config = store.load_config_snapshot(handle)
    except (OSError, ValueError):
        return
    dangling = unreachable_launch_path(config)
    if dangling is not None:
        raise RunRecoveryError.rewrap(dangling, str(dangling)) from None


def _run_tree_stands(config: Experiment, handle: RunHandle, needs: _RecoveryNeeds) -> bool:
    """Say whether the run's tree stands where its config names it, refusing one that left.

    A confirmed pass locks the tree it settles, and the lock creates a missing root, which
    would leave an empty tree where the run's tree stood, taken by later commands for its
    original. A missing root is refused here when something shows a tree stood there: a
    dangling link on its path (:func:`unreachable_launch_path`), a journal holding trials run
    in it (:func:`refuse_missing_tree`), the generation current at the run's launch, or
    trainer cleanup the run's status leaves unconfirmed. Otherwise the tree is neither locked
    nor created, the ledger is read for its refusals of studies a missing tree cannot hold,
    and a run that still needs cleanup is refused after them (:func:`_missing_tree`).

    :param Experiment config: The run's config, addressing its tree where it is now.
    :param RunHandle handle: The run being recovered.
    :param _RecoveryNeeds needs: The run's recorded status and the cleanup it needs.
    :raises RunRecoveryError: The root is missing and something shows a tree stood there.
    :return bool: Whether the root stands, so a confirmed pass takes the experiment lock.
    """
    if Path(_artifact_root_identity(config)).is_dir():
        return True
    try:
        unreachable = unreachable_launch_path(config)
        if unreachable is not None:
            raise unreachable
        refuse_missing_tree(config)
    except PhaseSweepError as exc:
        raise RunRecoveryError.rewrap(exc, str(exc)) from None
    if handle.prior_generation_id is not None or needs.terminal_cleanup_uncertain:
        raise _missing_tree(config, handle)
    return False


def _missing_tree(config: Experiment, handle: RunHandle) -> RunRecoveryError:
    """Build the refusal of a run whose cleanup needs a tree that is not where its config names it.

    A runner killed mid-sweep leaves its attempts and RUNNING trials in its tree and nothing
    in the state directory that tells a tree that then moved from one it never created.
    Clearing such a run would let the next launch train the moved tree's finished trials again
    in a new one, so the operator says which it is: the tree's place now, or the empty
    directory of a run that never created one or lost it.

    :param Experiment config: The run's config, addressing a root that does not stand.
    :param RunHandle handle: The run being recovered.
    :return RunRecoveryError: The refusal, with a step for each cause.
    """
    root = _artifact_root_identity(config)
    return RunRecoveryError(
        f"Run {handle.run_id}'s artifact tree {root} is missing.",
        action=OperatorAction.RESTORE_TREE,
        remediation=(
            f"Move the tree back, or set `workdir` in the config of catalog entry "
            f"{handle.experiment_id!r} to the directory that holds it now and rerun with "
            f"`--catalog` naming that catalog. If the run never created the tree or it was "
            f"deleted, create the empty directory {root} and rerun."
        ),
    )


def _entry_holding_run(
    state_dir: Path, handle: RunHandle, catalog: Path | None, *, claimed_none: bool
) -> RegisteredExperiment | None:
    """Find the catalog entry whose tree is the run's where it is now, before anything opens it.

    The run records its config and tree where they were at launch, and nothing in the state
    directory records where a moved project or ``workdir`` went, so the operator's catalog names
    it. Without one, the recorded config is used only while the tree it names holds the run's
    generation or the one current at its launch, or the run claimed none: a config that is
    gone, or a new project standing at the old path, is refused here, because opening the tree
    it names would create the experiment lock there and settle another sweep's trials. A runner
    killed before its claim leaves its tree holding the generation current at launch, if there
    was one. With a catalog, the entry's tree is the run's on the terms of :func:`handle_in_tree`,
    which a run killed before its claim meets only where it launched; a refusal names the rerun
    without ``--catalog`` whenever the proof above holds there, and otherwise the project
    holding the run's generation or, failing that, the way back to that place.

    :param Path state_dir: The MCP state directory the run belongs to.
    :param RunHandle handle: The run being recovered.
    :param Path | None catalog: The catalog the operator passed, or ``None``.
    :param bool claimed_none: The run's status records that it claimed no generation.
    :raises RunRecoveryError: Without a catalog, the config is gone or its tree holds neither
        generation; with one, the catalog does not list an entry whose tree is the run's.
    :return RegisteredExperiment | None: The entry whose config and ``workdir`` address the
        run's tree (:meth:`RunStore.load_config_snapshot`), or ``None`` to use the config
        recorded at launch.
    """
    run_id = handle.run_id
    config = Path(handle.config_path)
    in_place = config.exists() and (
        claimed_none or holds_run_or_prior_generation(handle, handle.artifact_root)
    )
    if catalog is None:
        if in_place:
            return None
        if not config.exists():
            detail = f"Run {run_id}'s config {config} no longer exists."
        else:
            detail = (
                f"Run {run_id}'s artifact tree {handle.artifact_root} holds no generation "
                f"{run_id}, so the project at {config.parent} may be another one."
            )
        raise RunRecoveryError(
            detail,
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                "Run `"
                + command_line(
                    "mcp",
                    "recover-run",
                    "--state-dir",
                    str(state_dir),
                    "--run-id",
                    run_id,
                    "--catalog",
                    "CATALOG",
                )
                + f"`, where CATALOG is the catalog whose entry {handle.experiment_id!r} names "
                "the run's project, and in its `workdir` the run's artifact tree, where they are "
                "now."
            ),
        )
    # A refusal for an entry removed or repointed since the launch sends the operator back
    # without --catalog while the run's project provably stands where it launched.
    in_place_step = (
        f"Rerun without `--catalog`: the run's project is still at {config.parent}, where the "
        "run launched it."
    )
    try:
        entry = Registry.load(catalog, bound_state_dir=state_dir).get(handle.experiment_id)
    except CatalogError as exc:
        raise RunRecoveryError(
            str(exc), action=OperatorAction.FIX_CONFIG, remediation=exc.suggestion
        ) from None
    except UnknownExperimentError:
        raise RunRecoveryError(
            f"Catalog {catalog} has no loadable entry {handle.experiment_id!r} for run {run_id}.",
            action=OperatorAction.FIX_CONFIG,
            remediation=in_place_step
            if in_place
            else (
                f"Pass the catalog that lists {handle.experiment_id!r}, or run "
                f"`{command_line('mcp', 'check', '--catalog', str(catalog))}` "
                "to see why its entry fails."
            ),
        ) from None
    if handle_in_tree(handle, entry.artifact_root):
        return entry
    if holds_run_generation(handle, entry.artifact_root):
        # Recovering the copy would stop the trainers its records name, the original's.
        raise RunRecoveryError(
            f"Entry {handle.experiment_id!r} of catalog {catalog} names artifact tree "
            f"{entry.artifact_root}, a copy of run {run_id}'s tree {handle.artifact_root}, "
            "which still stands.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                "Recover the run in its own tree: rerun without `--catalog`, or with the "
                "catalog whose entry names the project holding that tree."
            ),
        )
    if in_place:
        step = in_place_step
    else:
        # A run killed before its claim leaves no generation of its own, and the one current at
        # its launch is in every copy taken before the run, so no tree away from the launch root
        # can be proven its own.
        step = (
            f"Point the entry's config at the project that holds generation {run_id}, then "
            "rerun. If none does, the run was killed before its claim, which leaves nothing to "
            "prove a moved project is its own: move the project back to where the run launched "
            f"it, with its config at {config}, and rerun with a catalog whose entry names it there."
        )
    raise RunRecoveryError(
        f"Entry {handle.experiment_id!r} of catalog {catalog} names artifact tree "
        f"{entry.artifact_root}, which does not hold run {run_id}.",
        action=OperatorAction.FIX_CONFIG,
        remediation=step,
    )


def _recover_pre_spawn_orphan(
    store: RunStore, run_id: str, *, confirm: bool, emit: Callable[[str], None], command: str
) -> None:
    """Inspect or remove an abandoned launch preparation.

    Acquires the launch lock before checking the orphan state. With confirmation,
    clears only a confirmed transactional pre-spawn orphan while holding that
    lock. The persisted launching handle must retain a free inherited lease.

    :param RunStore store: Existing run store that owns the launch reservation.
    :param str run_id: Identity of the possible pre-spawn orphan.
    :param bool confirm: Remove the orphan when true; otherwise only report the action.
    :param Callable[[str], None] emit: Callback that receives the operator-facing result.
    :param str command: The confirmed command a preview ends with.
    :raises RunRecoveryError: A launch is in progress, the run is unknown, or removal fails.
    """
    with store.launch_lock() as acquired:
        if not acquired:
            raise RunRecoveryError(LAUNCH_LOCK_BUSY, action=OperatorAction.RETRY)
        lease = store.claim_pre_spawn_orphan(run_id)
        if lease is not None:
            if not confirm:
                lease.close()
                orphan_log = store.orphan_log(run_id)
                log_action = ""
                if orphan_log is not None:
                    log_path, archive_path = orphan_log
                    log_action = f" Would preserve runner log {log_path} as {archive_path}."
                emit(
                    f"Recovery preflight for {run_id}: would remove the abandoned launch "
                    f"preparation.{log_action}"
                )
                _emit_confirm_step(emit, command)
                return
            recovered_log = store.clear_pre_spawn_orphan(run_id, lease)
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


def _resolve_launch_state(store: RunStore, handle: RunHandle) -> RunHandle:
    """Refresh a launching handle once before declaring its outcome unresolved.

    :param RunStore store: Existing run store containing the durable handle and status.
    :param RunHandle handle: Initially loaded handle for the requested run.
    :raises RunRecoveryError: A launching run still has no terminal status after the refresh.
    :return RunHandle: Handle recording a spawn or holding a terminal status.
    """
    if handle.launch_state == "spawned" or store.recorded_terminal_status(handle) is not None:
        return handle
    refreshed = store.get(handle.run_id)
    if refreshed is not None and (
        refreshed.launch_state == "spawned" or store.recorded_terminal_status(refreshed) is not None
    ):
        return refreshed
    raise RunRecoveryError(
        "launch outcome is unresolved: the run handle cannot tell a failed spawn from "
        "a runner that has not saved its process identity yet. The run stays reserved; "
        "after a server crash, look for its runner on the host.",
        action=OperatorAction.RETRY,
    )


def _recovery_needs(
    store: RunStore,
    handle: RunHandle,
    view: RunnerView,
) -> _RecoveryNeeds:
    """Derive cleanup, publication, and snapshot recovery decisions from stored evidence.

    Inspects run-store recovery state and parses the recorded status; it does not persist a
    recovery result.

    :param RunStore store: Existing run store used to inspect recovery markers.
    :param RunHandle handle: Resolved durable handle for the run.
    :param RunnerView view: This recovery's one derivation of the runner.
    :return _RecoveryNeeds: Decisions and parsed terminal evidence used by later recovery steps.
    """
    observation = store.observe(handle, view=view)
    terminal = observation.terminal_status
    cleanup_required = observation.cleanup_recovery_required
    snapshot_recovery_required = observation.snapshot_recovery_required
    cleanup_uncertain = terminal is not None and not terminal["cleanup_confirmed"]
    failure = terminal.get("failure") if terminal is not None else None
    failure_cause = failure.get("cause") if failure is not None else None
    ownership_storage_unavailable = (
        terminal is not None
        and terminal.get("generation_unavailable_reason") == "engine_generation_not_claimed"
        and failure is not None
        and failure.get("code") == "cleanup_uncertain"
        and isinstance(failure_cause, dict)
        and failure_cause.get("code") == "storage_unavailable"
        and failure_cause.get("stage") == "preflight"
    )
    runner_without_status = handle.launch_state == "spawned" and terminal is None
    cleanup_needed = cleanup_required or runner_without_status
    stored_snapshot = parse_result_snapshot(terminal) if terminal is not None else None
    prepared_publication_generation = (
        terminal.get("result_publication_generation_id")
        if terminal is not None and terminal.get("result_publication_state") == "prepared"
        else None
    )
    snapshot_unavailable = (
        terminal is not None and stored_snapshot is None
    ) or runner_without_status
    complete_snapshot = terminal is not None and terminal.get("result_snapshot_state") == "complete"
    snapshot_finalize_needed = stored_snapshot is not None and (
        snapshot_recovery_required
        or (cleanup_uncertain and (cleanup_required or not complete_snapshot))
    )
    return _RecoveryNeeds(
        terminal_status=terminal,
        stored_snapshot=stored_snapshot,
        complete_snapshot=complete_snapshot,
        prepared_publication_generation=prepared_publication_generation,
        cleanup_needed=cleanup_needed,
        terminal_cleanup_uncertain=cleanup_uncertain and cleanup_required,
        ownership_storage_unavailable=ownership_storage_unavailable,
        snapshot_recovery_required=snapshot_recovery_required,
        snapshot_unavailable=snapshot_unavailable,
        snapshot_finalize_needed=snapshot_finalize_needed,
    )


def _require_dead_runner(
    identity: ProcessIdentity,
    run_id: str,
    *,
    view: RunnerView,
    stop_group: bool = False,
) -> None:
    """Refuse a live runner, then make sure a dead runner's process group is gone.

    Only a runner this process can observe is probed or signalled. One recorded in another
    PID namespace is alive while it holds its lease; once it lets go, only the host's initial
    namespace can prove the rest of its group gone, and nothing is signalled.

    :param ProcessIdentity identity: Recorded runner identity.
    :param str run_id: The run being recovered, named in a refusal.
    :param RunnerView view: This recovery's one derivation of the runner.
    :param bool stop_group: Signal an observable dead runner's process group until it is gone.
    :raises RunRecoveryError: The runner is live, or its group survives or cannot be proven gone.
    """
    if view.visibility == "unobservable":
        raise RunRecoveryError(
            "runner still appears live",
            action=OperatorAction.RETRY,
            remediation=f"{foreign_runner_step(run_id)} Then repeat this recover-run command.",
        )
    if view.visibility == "absent" and identity.pid is not None and identity.pid_namespace:
        blocker = recorded_process_blocker(
            identity.pid_namespace,
            processes={identity.pid: identity.pid_starttime},
            pgids=() if identity.pgid is None else (identity.pgid,),
        )
        if blocker is not None:
            reason = foreign_pid_namespace_reason(identity.pid_namespace, blocker)
            raise RunRecoveryError(
                f"the runner group of {run_id} cannot be proven gone from here: {reason}",
                action=OperatorAction.FIX_CONFIG,
                remediation=FOREIGN_NAMESPACE_STEP,
            )
    if view.visibility != "observable":
        return
    host_step = (
        f"{live_runner_step(identity.pid, identity.pgid, run_id)} "
        "Then repeat this recover-run command."
    )
    if is_same_live_process(identity.pid, identity.pid_starttime):
        raise RunRecoveryError(
            "runner still appears live",
            action=OperatorAction.RETRY,
            remediation=f"Stop it with cancel_run if the run should end. {host_step}",
        )
    if stop_group and not kill_stale_group(
        identity.pid,
        identity.pid_starttime,
        pgid=identity.pgid,
        grace_seconds=RUNNER_STOP_GRACE_SECONDS,
    ):
        raise RunRecoveryError(
            "runner process-group cleanup is still uncertain", remediation=host_step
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
    if needs.prepared_publication_generation is not None:
        publication = _resolve_publication_pointer(config)
        if publication.state == "ok":
            if publication.generation_id == needs.prepared_publication_generation:
                assert publication.validated is not None
                return "commit", publication.validated.summary
            return "abort", None
        if publication.state == "absent":
            return "abort", None
        detail = f" {publication.error.rstrip('.')}." if publication.error else ""
        raise RunRecoveryError(
            "the prepared run result cannot be reconciled because the "
            f"last-success publication is invalid or unreadable.{detail}",
            action=OperatorAction.RESTORE_TREE,
        )
    return None, None


def _load_recovery_studies(
    config: Experiment, needs: _RecoveryNeeds, *, confirm: bool
) -> tuple[ValidatedLedger, dict[str, tuple[optuna.Study, ...]]]:
    """Validate study ownership, then load every study of each phase for trial cleanup.

    Every study is loaded, whatever its parents' winners addressed it by, since the run may
    have left a trial RUNNING in any of them.

    :param Experiment config: Experiment defining phase names and storage locations.
    :param _RecoveryNeeds needs: Recovery decisions that may require published-history checks.
    :param bool confirm: The caller holds the experiment lock for a confirmed
        recovery, so a partial final journal record may be repaired.
    :raises RunRecoveryError: The ledger is refused, the tree is a copy sharing what it writes
        or signals with its standing original, a phase study belongs to another artifact root,
        or required storage or published studies cannot be read.
    :return tuple[ValidatedLedger, dict[str, tuple[optuna.Study, ...]]]: The validated ledger,
        and every loadable study of each phase, oldest first, keyed by phase name.
    """
    # A storage refusal gains a recover-run retry here, but that retry cannot
    # succeed until the ledger is back, so these wraps route to restoring it.
    recovery_step = " Repair the storage ledger, then run the same recover-run command again."
    try:
        ledger = validate_ledger(config)
        refuse_copy_sharing_original(config, ledger.recorded_root)
        if confirm:
            repair_incomplete_journal_record(ledger)
        loaded_studies = open_existing_studies(ledger)
        try:
            for studies in loaded_studies.values():
                for study in studies:
                    _check_study_artifact_root(
                        study, config, bound=ledger.recorded_root is not None
                    )
        except ArtifactRootConflictError as exc:
            # Only the filesystem can have moved the root away from the digest-pinned config.
            raise RunRecoveryError.rewrap(
                exc, str(exc), action=OperatorAction.RESTORE_TREE
            ) from exc
        if needs.ownership_storage_unavailable:
            _check_published_phase_studies(
                config,
                loaded_studies,
                from_phase=(
                    json_required(
                        needs.terminal_status.get("from_phase"), str, type(None), label="from_phase"
                    )
                    if needs.terminal_status is not None
                    else None
                ),
            )
    except (
        ArtifactRootConflictError,
        StudySchemaMismatchError,
        IncompleteJournalRecordError,
    ) as exc:
        raise RunRecoveryError.rewrap(exc, str(exc)) from exc
    except (PublishedStudyMissingError, StudyStorageUnavailableError) as exc:
        raise RunRecoveryError(
            f"{exc}{recovery_step}", action=OperatorAction.RESTORE_LEDGER
        ) from exc
    return ledger, loaded_studies


def _recover_trial_evidence(
    store: RunStore,
    handle: RunHandle,
    config: Experiment,
    needs: _RecoveryNeeds,
    *,
    confirm: bool,
    tree_stands: bool,
) -> _CleanupEvidence:
    """Collect attributable cleanup evidence, reconciling attempts and trials when confirmed.

    A pending publication snapshot can precede MLflow uploads, so its run's tracking
    operations are recovered before the snapshot that holds its slot is finalized.

    :param RunStore store: Existing run store containing prior cleanup evidence and attempt IDs.
    :param RunHandle handle: Durable handle for the run being recovered.
    :param Experiment config: Experiment used to load attempt registries and phase studies.
    :param _RecoveryNeeds needs: Decisions indicating whether trial cleanup is required.
    :param bool confirm: Reconcile registered attempts and trials when true; otherwise inspect
        the corresponding evidence for the preflight report.
    :param bool tree_stands: The run's tree stands where ``config`` names it
        (:func:`_run_tree_stands`).
    :raises RunRecoveryError: Required studies are unavailable, evidence cannot support cleanup,
        or the run needs cleanup and its tree is missing.
    :return _CleanupEvidence: Cleanup counts, run-attributable evidence, and registered attempts
        to retire.
    """
    run_id = handle.run_id
    terminal = needs.terminal_status
    reaped_ids, reaped_locations = store.cleanup_recovered_attempt_evidence(handle, terminal)
    # A pass that clears cleanup uncertainty keeps the registry entries it settles until the
    # run's cleanup record is written, which retires them.
    recovery = RecoveryPass(config, confirm, retain_recovery_evidence=needs.cleanup_needed)
    active_report = recovery.report
    evidence = _CleanupEvidence(reaped_ids, reaped_locations, recovery)
    # Only a standing tree is locked. Without one the ledger is still read for its refusals,
    # but neither repaired nor handed to MLflow delivery, whose records would live in the tree.
    locked = confirm and tree_stands
    # The attempts the runner's terminal report named cleanup-uncertain.
    causal_attempt_ids = set(terminal.get("uncertain_attempt_ids") or ()) if terminal else set()
    inspected_studies = 0
    loaded_studies: dict[str, tuple[optuna.Study, ...]] = {}
    if needs.cleanup_needed:
        ledger, loaded_studies = _load_recovery_studies(config, needs, confirm=locked)
        if not tree_stands:
            # The ledger names no other tree, and the attempts this cleanup reads are in the
            # run's own.
            raise _missing_tree(config, handle)
        recovery.registry()
        evidence.registered_attempts_reconciled = len(recovery.registered)
        # Preflight cannot know which entries a confirmed pass will reap, so every registered
        # attempt stands as potential evidence there.
        evidence.reaped_attempt_ids.update(
            attempt_id
            for attempt_id, generation_id in recovery.proven_clean().items()
            if generation_id == run_id or attempt_id in causal_attempt_ids
        )
        every = [(each, s) for each in config.phases for s in loaded_studies.get(each.name, ())]
        try:
            for phase, study in every:
                inspected_studies += 1
                # The study ledger precedes the run recovery record. Read evidence
                # left by an interrupted pass before this pass can append to it.
                previously_recovered = recovery.recovered_locations(
                    study, phase.name, run_id, causal_attempt_ids=causal_attempt_ids
                )
                evidence.reaped_attempt_ids.update(previously_recovered)
                evidence.reaped_attempt_locations.update(previously_recovered)
                recovery.settle(phase.name, study)
        finally:
            if locked and (
                active_report.reaped_running_trials
                or active_report.cleanup_recovered_trials
                or recovery.attempts
                or evidence.reaped_attempt_locations
            ):
                recovery.refresh_trials_csv(loaded_studies)
        if locked:
            evidence.ledger = ledger
        for attempt_id, record in recovery.attempts.items():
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
        and terminal is not None
        and terminal.get("result_publication_state") is not None
    ):
        # Publication records trainer cleanup before mirroring. A hard exit during the
        # mirror can leave a tracking operation registered under this run.
        refuse_copy_sharing_original(config, validate_ledger(config).recorded_root)
        recovery.registry(tracking_only=True, generation_id=run_id)
        evidence.registered_attempts_reconciled = len(recovery.registered)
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
                _ledger, loaded_studies = _load_recovery_studies(config, needs, confirm=locked)
            root = _experiment_dir(config)
            for phase_name, studies in loaded_studies.items():
                producers = producing_attempts(studies, root=root)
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
                        owner.rows.values(),
                        producers=producers,
                        root=root,
                        counted={trial.number},
                    )
    # An ownership read can fail before this run allocates a trial, so that failure needs no
    # run-owned trial once the registry and studies were inspected.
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
    return evidence


def _cleanup_actions(evidence: _CleanupEvidence, *, trials: bool, done: bool) -> str:
    """Spell what a recovery pass does, or did, to the run's attempts, processes and trials.

    A count of zero is left out, so the clause names only what the pass acts on.

    :param _CleanupEvidence evidence: Counts the pass collected.
    :param bool trials: The pass settles trials; otherwise it reconciles tracking operations only.
    :param bool done: Past tense, for a confirmed pass; otherwise the preview's plan.
    :return str: A lower-case clause without a full stop, empty when every count is zero.
    """
    reconcile, terminate, settle, confirm = (
        ("reconciled", "terminated", "settled", "confirmed")
        if done
        else ("reconcile", "terminate", "settle", "confirm")
    )
    report = evidence.recovery.report
    counts = [
        (
            evidence.registered_attempts_reconciled,
            reconcile,
            "registered attempt(s)" if trials else "registered MLflow tracking operation(s)",
        ),
        (sum(report.process_actions.values()), terminate, "live process group(s)"),
    ]
    if trials:
        counts += [
            (report.reaped_running_trials, settle, "stale trial(s)"),
            (report.retained_results, "kept", "completed trial result(s)")
            if done
            else (report.results_to_read, "read results from", "finished trainer(s)"),
            (report.cleanup_recovered_trials, confirm, "cleanup-uncertain trial(s)"),
        ]
    clauses = [f"{verb} {count} {noun}" for count, verb, noun in counts if count]
    if len(clauses) > 2:
        return f"{', '.join(clauses[:-1])}, and {clauses[-1]}"
    return " and ".join(clauses)


def _preflight_message(
    run_id: str, needs: _RecoveryNeeds, evidence: _CleanupEvidence, publication_action: str | None
) -> str:
    """Format the operator message describing a confirmed recovery's planned actions.

    :param str run_id: Identity of the run named in the operator message.
    :param _RecoveryNeeds needs: Decisions determining which recovery actions are described.
    :param _CleanupEvidence evidence: Counts included for proposed attempt and trial recovery.
    :param str | None publication_action: Prepared-publication action, if one is required.
    :return str: One sentence naming what a confirmed pass would do.
    """
    actions = []
    if needs.cleanup_needed:
        planned = _cleanup_actions(evidence, trials=True, done=False)
        actions.append(f"clean up the runner's process group{f', {planned}' if planned else ''}")
    elif evidence.registered_attempts_reconciled:
        actions.append(_cleanup_actions(evidence, trials=False, done=False))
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
        actions.append("record that the run has no terminal result snapshot")
    return f"Recovery preflight for {run_id}: would {' and '.join(actions)}."


def _persist_cleanup_recovery(
    store: RunStore,
    handle: RunHandle,
    evidence: _CleanupEvidence,
) -> None:
    """Persist cleanup evidence and retire recovered attempts before finalization.

    Atomically writes the evidence record before retiring registered attempts. The caller clears
    the run's cleanup-uncertain marker only after terminal result recovery succeeds.

    :param RunStore store: Existing run store that receives the cleanup recovery record.
    :param RunHandle handle: Durable handle whose cleanup uncertainty is being cleared.
    :param _CleanupEvidence evidence: Attributable cleanup counts, IDs, and trial locations,
        with the recovery pass whose retained registry entries are retired.
    """
    run_id = handle.run_id
    report = evidence.recovery.report
    payload = {
        "run_id": run_id,
        "config_sha256": handle.config_sha256,
        "recovered_at": utc_now_iso(),
        "cleanup_confirmed": True,
        "reaped_running_trials": report.reaped_running_trials,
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
        "cleanup_uncertain_terminal_trials": report.cleanup_recovered_trials,
    }
    private_atomic_write_text(
        store.cleanup_recovery_path(run_id), json_text(payload, indent=2, sort_keys=False)
    )
    evidence.recovery.release()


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
            assert needs.prepared_publication_generation is not None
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
            terminal_status["failure"] = failure_payload(
                "publication_not_committed",
                "execution",
                f"Recovery could not confirm this run as the published result; {NEW_RUN_RESUMES}.",
                agent_retries=True,
            )
            terminal_status.pop("result_publication_state", None)
            terminal_status.pop("result_publication_generation_id", None)
    if needs.snapshot_finalize_needed:
        _finalize_stored_terminal_result_snapshot(store, run_id, terminal_status, evidence)
        emit(f"Finalized stored terminal result snapshot for {run_id}.")
    elif needs.snapshot_unavailable:
        emit(f"Run {run_id}'s results are unavailable: {_NO_SNAPSHOT}.")


def _finalize_stored_terminal_result_snapshot(
    store: RunStore,
    run_id: str,
    terminal_status: dict[str, object],
    evidence: _CleanupEvidence,
) -> None:
    """Finalize and persist the stored snapshot without losing a completed prior view.

    :param RunStore store: Existing run store containing the terminal status.
    :param str run_id: Run whose stored terminal snapshot should be finalized.
    :param dict[str, object] terminal_status: Validated terminal process status to enrich.
    :param _CleanupEvidence evidence: Attempts recovery reconciled, with their locations,
        states and interrupted-rerun counts.
    :raises RunRecoveryError: The stored snapshot is unavailable or persistence fails.
    """
    snapshot = parse_result_snapshot(terminal_status)
    if snapshot is None:
        raise RunRecoveryError(
            f"run {run_id} has no immutable snapshot to finalize; refusing to read current "
            "shared state as historical evidence"
        )
    try:
        terminal_status["result_snapshot"] = finalize_result_snapshot(
            snapshot.model_dump(mode="json"),
            confirmed_attempt_ids=evidence.reaped_attempt_ids,
            confirmed_attempt_locations=evidence.reaped_attempt_locations,
            confirmed_attempt_states=evidence.reaped_attempt_states,
            confirmed_attempt_reruns=evidence.reaped_attempt_reruns,
        )
        terminal_status["result_snapshot_state"] = "complete"
        write_status_file(store.status_path(run_id), terminal_status)
    except (PhaseSweepError, OSError) as exc:
        # A failure leaves the recorded status as it was, so recover-run can be repeated.
        raise RunRecoveryError.rewrap(
            exc, f"failed to finalize terminal result snapshot for {run_id}: {type(exc).__name__}"
        ) from None
