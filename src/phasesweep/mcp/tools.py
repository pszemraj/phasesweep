"""SDK-free implementation of the MCP tools over the catalog, detached runs and frozen results."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple

from phasesweep.config.models import Experiment
from phasesweep.config.reference import (
    first_sentence,
    lookup_or_suggest,
    packaged_reference,
    reference_notes,
    top_level_entries,
)
from phasesweep.engine.artifacts import resume_start
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    PublicationAccessError,
    PublicationIntegrityError,
    ResumeBoundsChangedError,
    ResumeWinnerMissingError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    WinnerIntegrityError,
)
from phasesweep.engine.fingerprints import _recorded_config_matches
from phasesweep.engine.read import read_result
from phasesweep.engine.resume import _preflight_skipped_winners, bounds_restart
from phasesweep.mcp.audit import AUDIT_LOG_NAME, AuditLogger
from phasesweep.mcp.errors import (
    CatalogEntryInvalidError,
    CatalogError,
    CatalogReloadRefusal,
    CatalogReloadRefusedError,
    ConcurrencyLimitError,
    ConfigChangedError,
    ExperimentBusyError,
    InvalidPhaseError,
    LaunchInProgressError,
    McpToolError,
    PermissionDeniedError,
    ResumeNotReadyError,
    ResumePublicationUnusableError,
    RunCapacityUnknownError,
    RunLaunchUnsettledError,
    RunNamespaceMismatchError,
    RunnerExitedBeforeReceiptError,
    RunPersistentStateUnavailableError,
    RunResultSnapshotUnavailableError,
    RunSnapshotUnavailableError,
    StateDirChangedError,
    UnknownExperimentError,
    UnknownRunError,
    UnreadableRunRecordError,
    check_catalog_command,
    live_runner_step,
    recover_run_step,
    relaunch_step,
    runner_stop_step,
)
from phasesweep.mcp.failures import response_failure, run_failure_payload
from phasesweep.mcp.redaction import (
    ResultSource,
    intersect_visible_params,
    status_payload,
    winners_payload,
)
from phasesweep.mcp.registry import (
    CatalogCheckEntry,
    RegisteredExperiment,
    Registry,
    without_launch,
)
from phasesweep.mcp.runner import RUNNER_SCRIPT_PATH, cleanup_uncertain_payload, operator_failure
from phasesweep.mcp.runs import (
    LAUNCH_ACK_BYTE,
    LAUNCH_READY_BYTE,
    RUNNER_STOP_GRACE_SECONDS,
    PreparedRun,
    RunHandle,
    RunnerView,
    RunState,
    RunStore,
    write_status_file_if_absent,
)
from phasesweep.mcp.snapshots import (
    McpPublicationState,
    RunResultSnapshot,
    StatusSnapshot,
    WinnerSnapshot,
    capture_pre_generation_result_snapshot,
    parse_result_snapshot,
    run_result_snapshot,
)
from phasesweep.mcp.tool_names import TOOL_CANCEL_RUN, TOOL_LAUNCH_RUN, TOOL_LIST_EXPERIMENTS
from phasesweep.runtime.files import ensure_private_dir, open_private_text
from phasesweep.runtime.json import JsonObject, JsonValue, json_object, json_text
from phasesweep.runtime.process import fd_ready
from phasesweep.runtime.reaper import (
    kill_stale_group,
    read_boot_id,
    read_pid_namespace,
    read_proc_starttime,
)
from phasesweep.runtime.time import parse_utc_iso, utc_now_iso

log = logging.getLogger("phasesweep.mcp.server")

DEFAULT_LIST_LIMIT = 50
# Default wait fits within common 30-second MCP client deadlines.
AWAIT_DEFAULT_TIMEOUT_SECONDS = 20
AWAIT_MIN_TIMEOUT_SECONDS = 5
AWAIT_MAX_TIMEOUT_SECONDS = 600
AWAIT_RECHECK_SECONDS = 5


class _SpawnBookkeepingError(Exception):
    """A failure after the runner process was created, with whether its group is gone."""

    def __init__(self, original_error: BaseException, *, cleanup_confirmed: bool) -> None:
        """Wrap the failure.

        :param BaseException original_error: Failure raised after ``Popen`` succeeded.
        :param bool cleanup_confirmed: Whether the spawned process group is confirmed gone.
        """
        super().__init__("runner bookkeeping failed after process creation")
        self.original_error = original_error
        self.cleanup_confirmed = cleanup_confirmed


def _runner_protocol_argv(
    *,
    run_id: str,
    config_snapshot_path: Path,
    config_sha256: str,
    status_path: Path,
    state_dir: Path,
    experiment_id: str,
    started_at: str,
    launch_ready_fd: int | None = None,
    launch_ack_fd: int | None = None,
    launch_lease_fd: int | None = None,
) -> list[str]:
    """Build the detached runner's identity, handshake and persistence arguments.

    :param str run_id: Claimed run id.
    :param Path config_snapshot_path: The run's config snapshot.
    :param str config_sha256: Digest of the config snapshot.
    :param Path status_path: Terminal-status destination.
    :param Path state_dir: MCP state directory.
    :param str experiment_id: Catalog experiment id.
    :param str started_at: Claimed launch timestamp.
    :param int | None launch_ready_fd: Pipe the runner reports its persisted identity on.
    :param int | None launch_ack_fd: Pipe the runner waits on before starting work.
    :param int | None launch_lease_fd: Inherited preparation lease.
    :return list[str]: Runner arguments without interpreter, cwd or grants.
    """
    argv = [
        "--run-id",
        run_id,
        "--config",
        str(config_snapshot_path),
        "--config-sha256",
        config_sha256,
        "--status-path",
        str(status_path),
        "--state-dir",
        str(state_dir),
        "--experiment-id",
        experiment_id,
        "--started-at",
        started_at,
    ]
    if launch_ready_fd is not None:
        argv += ["--launch-ready-fd", str(launch_ready_fd)]
    if launch_ack_fd is not None:
        argv += ["--launch-ack-fd", str(launch_ack_fd)]
    if launch_lease_fd is not None:
        argv += ["--launch-lease-fd", str(launch_lease_fd)]
    return argv


def _run_elapsed_seconds(store: RunStore, handle: RunHandle, state: str) -> int | None:
    """Return a run's wall seconds: since launch while running, to its ``ended_at`` once ended.

    :param RunStore store: Run store holding the terminal status.
    :param RunHandle handle: The run.
    :param str state: The run's derived state.
    :return int | None: Whole seconds, or ``None`` when an endpoint is unreadable.
    """
    started = parse_utc_iso(handle.started_at)
    if started is None:
        return None
    ended: datetime | None
    if state == "running":
        ended = datetime.now(UTC)
    else:
        status = store.recorded_terminal_status(handle)
        ended = parse_utc_iso(status.get("ended_at")) if status is not None else None
    if ended is None:
        return None
    return max(0, round((ended - started).total_seconds()))


class _RunRead(NamedTuple):
    """One run's resolved handle and the status and winners read for it."""

    handle: RunHandle
    view: RunnerView
    entry: RegisteredExperiment | None  # None once the catalog no longer serves the id
    experiment: Experiment | None  # the run's config snapshot, when the read loaded it
    status: StatusSnapshot
    winners: Sequence[WinnerSnapshot]
    source: ResultSource


@dataclass(frozen=True)
class _CatalogReloadRefusal:
    """Why launches are refused until a catalog reread succeeds."""

    reason: CatalogReloadRefusal
    detail: str
    failed_ids: tuple[str, ...]

    @classmethod
    def from_failures(cls, failures: Sequence[CatalogCheckEntry]) -> _CatalogReloadRefusal:
        """Refuse launches for a catalog some of whose entries fail to load.

        :param Sequence[CatalogCheckEntry] failures: Verdicts of the failed entries.
        :return _CatalogReloadRefusal: An ``invalid`` refusal naming those entries.
        """
        return cls(
            "invalid",
            "; ".join(failure.error or "" for failure in failures),
            tuple(dict.fromkeys(failure.experiment_id for failure in failures)),
        )

    def error(self) -> CatalogReloadRefusedError:
        """Return the tool error for this refusal.

        :return CatalogReloadRefusedError: The error, naming the failed entries.
        """
        return CatalogReloadRefusedError(self.reason, self.failed_ids)


class PhaseSweepMCP:
    """The tools other than ``get_guide``; failures an agent may see raise ``McpToolError``."""

    def __init__(
        self, registry: Registry, runs: RunStore, audit: AuditLogger | None = None
    ) -> None:
        """Bind the tools to a catalog, its run store and an audit log, for this object's life.

        :param Registry registry: Loaded catalog registry, possibly with failed entries.
        :param RunStore runs: Detached-run store.
        :param AuditLogger | None audit: Audit log, defaults to the ``stdio`` log under
            ``state_dir``.
        """
        self._registry = registry
        self._state_dir = registry.state_dir
        # Tool calls run on worker threads; one lock serializes the edit check and swap.
        self._registry_lock = threading.Lock()
        self._reload_refusal: _CatalogReloadRefusal | None = (
            _CatalogReloadRefusal.from_failures(registry.failures) if registry.failures else None
        )
        self._runs = runs
        self._audit = audit or AuditLogger(registry.state_dir / AUDIT_LOG_NAME)

    def _refresh_registry(self) -> tuple[Registry, _CatalogReloadRefusal | None]:
        """Reread the catalog when it or a listed config changed, and return what to serve.

        A reread is swapped in only when every entry loads; otherwise the held registry keeps
        serving reads and the refusal is returned. It never raises.

        :return tuple[Registry, _CatalogReloadRefusal | None]: Registry to serve, and the
            latest reread's refusal or ``None``.
        """
        with self._registry_lock:
            registry = self._registry
            if registry.unchanged_on_disk():
                if self._reload_refusal is not None:
                    log.info(
                        "catalog %s again matches the loaded catalog; launches are accepted",
                        registry.catalog_path,
                    )
                    self._reload_refusal = None
                return registry, None
            error: Exception | None = None
            try:
                reloaded = Registry.load(
                    registry.catalog_path, bound_state_dir=self._state_dir, collect_errors=True
                )
            except Exception as exc:
                error = exc
                refusal = _CatalogReloadRefusal(
                    "state_dir_changed" if isinstance(exc, StateDirChangedError) else "invalid",
                    str(exc) if isinstance(exc, CatalogError) else repr(exc),
                    (),
                )
            else:
                if not reloaded.failures:
                    self._registry = reloaded
                    self._reload_refusal = None
                    log.info(
                        "reloaded catalog %s: %d experiments, max_concurrent_runs=%d",
                        reloaded.catalog_path,
                        len(reloaded),
                        reloaded.max_concurrent_runs,
                    )
                    return reloaded, None
                refusal = _CatalogReloadRefusal.from_failures(reloaded.failures)
            if refusal != self._reload_refusal:
                log.warning(
                    "catalog reload refused; launches are refused until %s: %s",
                    "the MCP server restarts"
                    if refusal.reason == "state_dir_changed"
                    else f"`{check_catalog_command(str(registry.catalog_path))}` passes",
                    refusal.detail,
                    exc_info=None if error is None or isinstance(error, CatalogError) else error,
                )
            self._reload_refusal = refusal
            return registry, refusal

    def _catalog_status(self) -> JsonObject:
        """Report whether responses come from a catalog whose reread was refused.

        :return JsonObject: Staleness, refusal reason and the operator's remedy.
        """
        refusal = self._reload_refusal
        return {
            "stale": refusal is not None,
            "reload_refusal": refusal.reason if refusal is not None else None,
            "remediation": str(refusal.error()) if refusal is not None else None,
        }

    def _record_audit(
        self,
        tool: str,
        args: JsonObject,
        resolved: JsonObject,
        state_before: JsonObject | None,
        *,
        state_after: JsonObject | None = None,
        error: Exception | None = None,
    ) -> None:
        """Record one launch or cancel call, successful when ``error`` is ``None``.

        :param str tool: MCP tool name.
        :param JsonObject args: Agent-supplied arguments.
        :param JsonObject resolved: Server-resolved identifiers.
        :param JsonObject | None state_before: State summary before the call, once known.
        :param JsonObject | None state_after: State summary after a successful call.
        :param Exception | None error: The failure the call raises, if any.
        """
        self._audit.record(
            tool=tool,
            args=args,
            outcome="success" if error is None else "error",
            resolved=resolved,
            state_before=state_before,
            state_after=state_after,
            result_counts={"runs": 1} if error is None else None,
            error_type=None if error is None else type(error).__name__,
            error=(
                None
                if error is None
                else str(error)
                if isinstance(error, McpToolError)
                else "internal error"
            ),
        )

    def list_experiments(
        self,
        *,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> JsonObject:
        """Return one path-free catalog page.

        :param int limit: Maximum entries to return.
        :param str | None cursor: ``next_cursor`` from a prior page.
        :raises McpToolError: The cursor is not a non-negative integer.
        :return JsonObject: The page.
        """
        try:
            offset = 0 if cursor is None else int(cursor)
        except ValueError:
            offset = -1
        if offset < 0:
            raise McpToolError(
                f"invalid cursor; use next_cursor returned by {TOOL_LIST_EXPERIMENTS}"
            )
        registry, refusal = self._refresh_registry()
        experiments = registry.summaries(launch_refused=refusal is not None)
        total_count = len(experiments)
        page = experiments[offset : offset + limit]
        next_offset = offset + len(page)
        return {
            "experiments": page,
            "total_count": total_count,
            "next_cursor": str(next_offset) if next_offset < total_count else None,
            "catalog_status": self._catalog_status(),
        }

    @staticmethod
    def explain_config(key: str | None = None) -> JsonObject:
        """Describe a config key and the keys below it, or the top-level keys when ``key`` is blank.

        :param str | None key: Config key, such as ``phases[].sampler`` or ``phases.0.sampler``.
        :return JsonObject: The key, whether it matched, its rules and entries, the closest
            keys when it did not match, and the general notes for a blank key.
        """
        rules: list[JsonValue] = []
        closest: list[JsonValue] = []
        if key is None or not key.strip():
            described = [(entry, first_sentence(entry, None)) for entry in top_level_entries()]
            notes = "\n".join(reference_notes())
        else:
            matches, near = lookup_or_suggest(key)
            described = [(entry, "\n".join(entry.comments)) for entry in matches]
            rules = [
                {"kind": group.kind, "name": group.name, "description": "\n".join(group.lines)}
                for group in packaged_reference().rules_for(matches)
            ]
            closest = list(near)
            notes = ""
        entries: list[JsonValue] = [
            {
                "path": entry.path,
                "signature": entry.signature,
                "section": entry.section,
                "description": description,
            }
            for entry, description in described
        ]
        return {
            "key": key,
            "found": bool(entries),
            "rules": rules,
            "entries": entries,
            "closest": closest,
            "notes": notes,
        }

    def validate(self, experiment_id: str) -> JsonObject:
        """Report an experiment's metric, permissions and phase structure.

        :param str experiment_id: Catalog experiment id.
        :raises CatalogReloadRefusedError: The config was edited and its reread was refused.
        :raises ConfigChangedError: The config changed after this call's reread.
        :return JsonObject: The path-free inspection payload.
        """
        registry, refusal = self._refresh_registry()
        reg = registry.get(experiment_id)
        self._current_config_bytes(reg, refusal)
        exp = reg.experiment
        phases: list[JsonValue] = [
            {
                "name": p.name,
                "n_trials": p.n_trials,
                "sampler": p.sampler.type,
                "inherits": list(p.inherits),
                "search_space": list(sorted(p.search_space)),  # keys only, not ranges
                # The count only: the repeat key and values are config-authored.
                "repeats": None if p.repeats is None else len(p.repeats.values),
            }
            for p in exp.phases
        ]
        return {
            "experiment_id": reg.id,
            "metric": reg.metric_payload,
            "capabilities": dict(
                reg.capabilities if refusal is None else without_launch(reg.capabilities)
            ),
            "phases": phases,
            "catalog_status": self._catalog_status(),
        }

    def latest_run(self, experiment_id: str) -> JsonObject:
        """Return an experiment's newest recorded run.

        :param str experiment_id: Catalog experiment id.
        :raises UnknownExperimentError: The id is not cataloged.
        :return JsonObject: The run, or ``found=false``.
        """
        # An entry that failed to load still has runs to report.
        with contextlib.suppress(CatalogEntryInvalidError):
            self._refresh_registry()[0].get(experiment_id)
        handle = self._runs.latest_run_for(experiment_id)
        run = self._run_payload(handle) if handle is not None else None
        return {
            "experiment_id": experiment_id,
            "found": run is not None,
            "run": run,
            "catalog_status": self._catalog_status(),
        }

    def _run_payload(
        self,
        handle: RunHandle,
        view: RunnerView | None = None,
        *,
        force_snapshot_unavailable: bool = False,
        publication_integrity: McpPublicationState | None = None,
    ) -> JsonObject:
        """Build the agent-visible state of one run.

        :param RunHandle handle: The run.
        :param RunnerView | None view: The read's runner view, or ``None`` to derive one.
        :param bool force_snapshot_unavailable: The response reports the terminal snapshot
            unavailable, so the failure must too.
        :param McpPublicationState | None publication_integrity: The response's publication
            verdict, whose step a run with no failure reports.
        :return JsonObject: Run id, state, launch time, recovery flag, observability and failure.
        """
        if view is None:
            view = self._runs.runner_view(handle)
        observation = self._runs.observe(handle, view=view)
        state = observation.state
        return {
            "run_id": handle.run_id,
            "state": state,
            "started_at": handle.started_at,
            # A stale heartbeat only asks the operator to check from a host shell;
            # the run stays running until recover-run settles it there.
            "recovery_required": (
                observation.recovery_required or observation.runner_heartbeat_stale
            ),
            "runner_observable": not (state == "running" and view.visibility == "unobservable"),
            "failure": response_failure(
                self._runs,
                handle,
                view=view,
                observation=observation,
                force_snapshot_unavailable=force_snapshot_unavailable,
                publication_integrity=publication_integrity,
            ),
        }

    def status(self, run_id: str) -> JsonObject:
        """Return one run's per-phase progress, winner presence and process state.

        :param str run_id: Run id.
        :return JsonObject: The path-free status payload.
        """
        read = self._read_result(run_id)
        handle = read.handle
        # Derived after the result read, so cleanup and recovery state are at least as new.
        run = self._run_payload(
            handle,
            read.view,
            force_snapshot_unavailable=read.source == "terminal_snapshot_unavailable",
            publication_integrity=read.status.publication_integrity,
        )
        experiment = read.experiment
        if experiment is None:
            try:
                experiment = self._load_run_experiment(handle)
            except RunSnapshotUnavailableError:
                experiment = None
        delivery: dict[str, int] | None = None
        if experiment is not None and experiment.mlflow is not None:
            from phasesweep.tracking.publication import delivery_counts

            live = (
                handle.run_id
                if run["state"] == "running" and not run["recovery_required"]
                else None
            )
            delivery = delivery_counts(experiment, handle.run_id, shared=True, live=live)._asdict()
        result = status_payload(
            handle.experiment_id,
            read.status,
            run,
            tracking_delivery=delivery,
            result_source=read.source,
            elapsed_seconds=_run_elapsed_seconds(self._runs, handle, json_text(run, "state")),
        )
        result["catalog_status"] = self._catalog_status()
        return result

    async def await_run(
        self,
        run_id: str,
        timeout_seconds: int = AWAIT_DEFAULT_TIMEOUT_SECONDS,
    ) -> JsonObject:
        """Reread a run's status until it ends, needs recovery, gains a phase winner or times out.

        A read already running when the deadline passes is not interrupted.

        :param str run_id: Run id.
        :param int timeout_seconds: Requested wait, clamped to the ``AWAIT_*`` bounds.
        :return JsonObject: The status payload plus ``changed`` and ``reason``.
        """
        timeout = min(
            AWAIT_MAX_TIMEOUT_SECONDS, max(AWAIT_MIN_TIMEOUT_SECONDS, int(timeout_seconds))
        )
        deadline = time.monotonic() + timeout
        baseline: tuple[JsonValue, JsonValue] | None = None
        won_before: set[str] = set()
        while True:
            read_started = time.monotonic()
            result = await asyncio.to_thread(self.status, run_id)
            read_seconds = time.monotonic() - read_started
            run = json_object(result["run"])
            phases = result["phases"]
            won = {
                json_text(phase, "phase")
                for phase in map(json_object, phases if isinstance(phases, list) else [])
                if phase["winner_present"] is True
            }
            facts = (result["run"], phases)
            if baseline is None:
                baseline, won_before = facts, won
            if run["recovery_required"]:
                reason = "recovery_required"
            elif run["state"] in ("succeeded", "failed", "cancelled"):
                reason = "terminal"
            elif won - won_before:
                reason = "phase_completed"
            elif time.monotonic() >= deadline:
                reason = "timeout"
            elif time.monotonic() + read_seconds >= deadline:
                await asyncio.sleep(max(0.0, deadline - time.monotonic()))
                reason = "timeout"
            else:
                remaining_before_next_read = max(
                    0.0,
                    deadline - time.monotonic() - read_seconds,
                )
                await asyncio.sleep(min(AWAIT_RECHECK_SECONDS, remaining_before_next_read))
                continue
            break
        result["changed"] = facts != baseline
        result["reason"] = reason
        return result

    def _require_run_handle(self, run_id: str) -> RunHandle:
        """Load a run's handle.

        :param str run_id: Run id.
        :raises UnknownRunError: The run has no records.
        :raises UnreadableRunRecordError: Records exist but no handle can be read.
        :return RunHandle: The handle.
        """
        handle = self._runs.get(run_id)
        if handle is None:
            if self._runs.has_run_records(run_id):
                raise UnreadableRunRecordError(run_id)
            raise UnknownRunError(run_id)
        return handle

    def _read_result(self, run_id: str) -> _RunRead:
        """Read one run's status and winners from its frozen snapshot or one live study read.

        :param str run_id: Run id.
        :raises UnknownRunError: The run has no records.
        :raises UnreadableRunRecordError: The run has no readable handle.
        :raises RunSnapshotUnavailableError: The read needs the run's config snapshot and it
            is unusable.
        :raises RunPersistentStateUnavailableError: The live study read failed.
        :return _RunRead: The read; winners are empty when the publication is not usable.
        """
        self._refresh_registry()
        handle = self._require_run_handle(run_id)
        view = self._runs.runner_view(handle)
        try:
            entry: RegisteredExperiment | None = self._registry.get(handle.experiment_id)
        except UnknownExperimentError:
            entry = None
        comparison = entry.experiment if entry is not None else None
        experiment: Experiment | None = None
        source: ResultSource
        try:
            snapshot = self._terminal_result_snapshot(handle, view)
            source = "frozen_run_snapshot" if snapshot is not None else "current_shared_study"
        except RunResultSnapshotUnavailableError:
            snapshot, source = None, "terminal_snapshot_unavailable"
        if snapshot is None:
            experiment = self._load_run_experiment(handle)
            if source == "current_shared_study":
                try:
                    live_status, views = read_result(
                        experiment, generation_id=handle.run_id, comparison_experiment=comparison
                    )
                except (
                    ArtifactRootConflictError,
                    StudySchemaMismatchError,
                    StudyStorageUnavailableError,
                    WinnerIntegrityError,
                ) as exc:
                    log.info("persistent state read failed for run=%s: %s", handle.run_id, exc)
                    raise RunPersistentStateUnavailableError(handle.run_id) from None
                # A live read may span the runner's final snapshot write; a durable one wins.
                try:
                    snapshot = self._terminal_result_snapshot(handle, view)
                    stopped = snapshot is None and (
                        self._runs.observe(handle, view=view).recovery_required
                        or not self._runs.runner_may_be_alive(handle, view=view)
                    )
                except RunResultSnapshotUnavailableError:
                    stopped = True
                if snapshot is not None:
                    source = "frozen_run_snapshot"
                elif stopped:
                    # Nothing keeps the shared study this run's once its runner stopped.
                    source = "terminal_snapshot_unavailable"
                else:
                    if comparison is None:
                        live_status["published_config_matches_current"] = None
                    snapshot = run_result_snapshot(
                        live_status, views, represented_config_fingerprint=None
                    )
            if snapshot is None:
                snapshot = capture_pre_generation_result_snapshot(experiment)
        status = snapshot.status
        if source != "current_shared_study":
            matches = (
                _recorded_config_matches(
                    comparison,
                    snapshot.represented_config_fingerprint,
                    phase_count=len(status.result_phase_plan),
                )
                if comparison is not None and source == "frozen_run_snapshot"
                else None
            )
            status = status.model_copy(update={"published_config_matches_current": matches})
        usable = status.publication_integrity not in {"failed", "permission_denied", "unknown"}
        winners = snapshot.winners if usable else []
        return _RunRead(handle, view, entry, experiment, status, winners, source)

    def _load_run_experiment(self, handle: RunHandle) -> Experiment:
        """Load the config snapshot a run was launched with.

        :param RunHandle handle: The run.
        :raises RunSnapshotUnavailableError: The snapshot is missing, invalid or does not match
            the handle's digest.
        :return Experiment: The run's config.
        """
        try:
            return self._runs.load_config_snapshot(handle)
        except (OSError, ValueError) as exc:
            log.info("invalid config snapshot for run=%s: %s", handle.run_id, exc)
            raise RunSnapshotUnavailableError(handle.run_id) from None

    def winners(self, run_id: str) -> JsonObject:
        """Return a run's phase winners under its parameter visibility policy.

        :param str run_id: Run id.
        :return JsonObject: The path-free winners payload.
        """
        read = self._read_result(run_id)
        status = read.status
        result = winners_payload(
            read.handle.experiment_id,
            read.winners,
            metric=status.metric,
            declared_phases=list(status.result_phase_plan),
            result_source=read.source,
            publication_integrity=status.publication_integrity,
            current_generation_id=status.current_generation_id,
            run_id=run_id,
            represented_generation_id=status.represented_generation_id,
            visible_params=(
                "none"
                if read.entry is None
                else intersect_visible_params(
                    read.handle.visible_params_at_launch, read.entry.visible_params
                )
            ),
            result_context=status.result_context,
            published_config_matches_current=status.published_config_matches_current,
        )
        result["failure"] = response_failure(
            self._runs,
            read.handle,
            view=read.view,
            force_snapshot_unavailable=read.source == "terminal_snapshot_unavailable",
            publication_integrity=status.publication_integrity,
        )
        result["catalog_status"] = self._catalog_status()
        return result

    def _terminal_result_snapshot(
        self, handle: RunHandle, view: RunnerView
    ) -> RunResultSnapshot | None:
        """Return a run's frozen result snapshot, or ``None`` while the run may still be live.

        Each "unavailable" verdict rereads the status after its liveness probe, since the
        runner may finish its write in between.

        :param RunHandle handle: The run.
        :param RunnerView view: The read's runner view.
        :raises RunResultSnapshotUnavailableError: The run ended with no terminal status, or
            its snapshot is pending, absent or invalid.
        :return RunResultSnapshot | None: The snapshot, or ``None`` for a live run.
        """
        terminal_status = self._runs.recorded_terminal_status(handle)
        if terminal_status is None:
            if self._runs.runner_may_be_alive(handle, view=view):
                return None
            terminal_status = self._runs.recorded_terminal_status(handle)
            if terminal_status is None:
                raise RunResultSnapshotUnavailableError(handle.run_id)
        if terminal_status.get("result_snapshot_state") == "pending":
            if self._runs.runner_may_be_alive(handle, view=view):
                return None
            latest_status = self._runs.recorded_terminal_status(handle)
            if latest_status is None or latest_status.get("result_snapshot_state") == "pending":
                raise RunResultSnapshotUnavailableError(handle.run_id, "pending")
            terminal_status = latest_status
        snapshot = parse_result_snapshot(terminal_status)
        if snapshot is not None:
            return snapshot
        if self._runs.observe(handle, view=view).state == "running":
            return None
        latest_status = self._runs.recorded_terminal_status(handle)
        if latest_status is not None:
            terminal_status = latest_status
            snapshot = (
                None
                if terminal_status.get("result_snapshot_state") == "pending"
                else parse_result_snapshot(terminal_status)
            )
            if snapshot is not None:
                return snapshot
        finalization_state = terminal_status.get("result_snapshot_state")
        raise RunResultSnapshotUnavailableError(
            handle.run_id,
            finalization_state if isinstance(finalization_state, str) else None,
        )

    def launch(self, experiment_id: str, from_phase: str | None = None) -> JsonObject:
        """Start an experiment as a detached run.

        :param str experiment_id: Catalog experiment id.
        :param str | None from_phase: Phase to resume from.
        :raises CatalogReloadRefusedError: The catalog does not fully validate.
        :raises UnknownExperimentError: The id is not cataloged.
        :raises PermissionDeniedError: The entry allows no launch, or no ``from_phase``.
        :raises InvalidPhaseError: ``from_phase`` names no phase of the experiment.
        :raises ResumeNotReadyError: An earlier phase has no compatible winner.
        :raises ResumePublicationUnusableError: The publication does not validate or cannot
            be read.
        :raises LaunchInProgressError: Another launch holds the launch lock.
        :raises ExperimentBusyError: The experiment already has a live run.
        :raises ConcurrencyLimitError: The server is at ``max_concurrent_runs``.
        :raises RunCapacityUnknownError: A run record is unreadable.
        :raises ConfigChangedError: The config changed after this call's reread.
        :raises RunnerExitedBeforeReceiptError: The runner exited before its launch receipt.
        :raises RuntimeError: No unused run id could be minted, or the runner's process
            identity could not be read.
        :return JsonObject: The run id, experiment id and ``running`` state.
        """
        args: JsonObject = {"experiment_id": experiment_id, "from_phase": from_phase}
        resolved: JsonObject = {}
        state_before: JsonObject | None = None
        try:
            registry, refusal = self._refresh_registry()
            if refusal is not None:
                raise refusal.error()
            reg = registry.get(experiment_id)
            resolved["experiment_id"] = reg.id
            if not reg.allow_launch:
                raise PermissionDeniedError("launch", experiment_id)
            if from_phase is not None:
                if not reg.allow_from_phase:
                    raise PermissionDeniedError("from_phase", experiment_id)
                if from_phase not in reg.phase_names:
                    raise InvalidPhaseError(experiment_id, from_phase)
                self._require_resume_ready(reg, from_phase)
            # Hold the launch lock across inventory, capacity checks and spawn.
            with self._runs.launch_lock() as acquired:
                if not acquired:
                    raise LaunchInProgressError()
                handles, unreadable = self._runs.launch_inventory()
                abandoned = sorted(
                    run_id
                    for run_id in {handle.run_id for handle in handles}
                    | {record.run_id for record in unreadable if record.run_id is not None}
                    if self._runs.launch_lease_path(run_id).is_file()
                    and self._runs.is_pre_spawn_orphan(run_id)
                )
                for abandoned_run_id in abandoned:
                    recovered_log = self._runs.clear_pre_spawn_orphan(abandoned_run_id)
                    if recovered_log is not None:
                        log.info(
                            "preserved abandoned launch log run=%s at %s",
                            abandoned_run_id,
                            recovered_log,
                        )
                if abandoned:
                    handles, unreadable = self._runs.launch_inventory()
                if unreadable:
                    recoverable = sorted(
                        record.run_id
                        for record in unreadable
                        if record.run_id is not None
                        and self._runs.is_pre_spawn_orphan(record.run_id)
                    )
                    raise RunCapacityUnknownError(unreadable, recoverable)
                live: list[RunHandle] = []
                recovery_required_run_ids: list[str] = []
                unobservable_run_ids: list[str] = []
                for inventory_handle in handles:
                    view = self._runs.runner_view(inventory_handle)
                    observation = self._runs.observe(inventory_handle, view=view)
                    if observation.state != "running":
                        continue
                    live.append(inventory_handle)
                    # Refusal advice only: a stale heartbeat never frees the slot.
                    if observation.recovery_required or observation.runner_heartbeat_stale:
                        recovery_required_run_ids.append(inventory_handle.run_id)
                    if view.visibility == "unobservable":
                        unobservable_run_ids.append(inventory_handle.run_id)
                state_before = {"live_runs": len(live)}
                busy = next((h for h in live if h.experiment_id == experiment_id), None)
                if busy is not None:
                    raise ExperimentBusyError(
                        experiment_id,
                        busy.run_id,
                        recovery_required=busy.run_id in recovery_required_run_ids,
                        runner_observable=busy.run_id not in unobservable_run_ids,
                    )
                if len(live) >= registry.max_concurrent_runs:
                    blocking_run_ids = [
                        handle.run_id
                        for handle in sorted(live, key=lambda item: (item.started_at, item.run_id))
                    ]
                    raise ConcurrencyLimitError(
                        len(live),
                        registry.max_concurrent_runs,
                        blocking_run_ids,
                        recovery_required_run_ids=recovery_required_run_ids,
                        unobservable_run_ids=unobservable_run_ids,
                    )
                config_bytes = self._current_config_bytes(reg)
                for _ in range(10):
                    pending = self._pending_handle(reg, self._runs.new_run_id(reg.id))
                    with contextlib.suppress(FileExistsError):
                        preparation = self._runs.prepare_launch(pending, config_bytes)
                        break
                else:
                    raise RuntimeError("failed to mint an unused MCP run id")
                resolved["run_id"] = pending.run_id
                handle: RunHandle | None = None
                try:
                    handle = self._spawn(reg, from_phase, preparation)
                    self._runs.update(handle)
                except _SpawnBookkeepingError as spawn_exc:
                    self._record_launch_failure(
                        pending,
                        cleanup_confirmed=spawn_exc.cleanup_confirmed,
                        error_class=type(spawn_exc.original_error).__name__,
                    )
                    raise spawn_exc.original_error from None
                except BaseException as launch_exc:
                    cleanup_confirmed = (
                        True
                        if handle is None
                        else self._terminate_failed_spawn(handle, launch_exc, acknowledged=True)
                    )
                    self._record_launch_failure(
                        pending,
                        cleanup_confirmed=cleanup_confirmed,
                        error_class=type(launch_exc).__name__,
                    )
                    raise
                finally:
                    self._runs.finish_launch_preparation(preparation)
                assert handle is not None
        except Exception as exc:
            self._record_audit(TOOL_LAUNCH_RUN, args, resolved, state_before, error=exc)
            raise
        self._record_audit(
            TOOL_LAUNCH_RUN,
            args,
            resolved,
            state_before,
            state_after={"run_state": "running", "live_runs": len(live) + 1},
        )
        return {"run_id": handle.run_id, "experiment_id": experiment_id, "state": "running"}

    def cancel(self, run_id: str) -> JsonObject:
        """Stop a running run: SIGTERM, a grace period, then SIGKILL to the runner's group.

        Trial groups are separate from the runner's, so cleanup is confirmed only by the
        runner's own terminal status or by recovery.

        :param str run_id: Run id.
        :raises UnknownRunError: The run has no records.
        :raises UnreadableRunRecordError: Records exist but no handle can be read.
        :raises PermissionDeniedError: Cancel was not allowed at launch or is not allowed now.
        :raises RunLaunchUnsettledError: The launch has no process identity yet.
        :raises RunNamespaceMismatchError: The runner is in another PID namespace.
        :raises McpToolError: Cleanup needs operator recovery.
        :return JsonObject: The final state, cleanup confirmation and recovery flag.
        """
        args: JsonObject = {"run_id": run_id}
        resolved: JsonObject = {}
        state_before: JsonObject | None = None
        result: JsonObject
        try:
            # A refused reread keeps the last valid catalog, so a typo cannot strand a live run.
            self._refresh_registry()
            handle = self._require_run_handle(run_id)
            resolved = {"experiment_id": handle.experiment_id, "run_id": run_id}
            if not self._cancel_allowed(handle):
                raise PermissionDeniedError(
                    "cancel", handle.experiment_id, stop_step=self._runner_stop_step(handle)
                )
            view = self._runs.runner_view(handle)
            observation = self._runs.observe(handle, view=view)
            state_before = {
                "run_state": observation.state,
                "recovery_required": observation.recovery_required,
            }
            if observation.state == "running":
                with self._runs.transition_lock(handle):
                    handle = self._require_run_handle(run_id)
                    view = self._runs.runner_view(handle)
                    observation = self._runs.observe(handle, view=view)
                    state_before = {
                        "run_state": observation.state,
                        "recovery_required": observation.recovery_required,
                    }
                    if observation.state == "running":
                        if handle.launch_state == "launching":
                            raise RunLaunchUnsettledError(run_id)
                        if observation.recovery_required and (
                            view.visibility != "observable"
                            or not self._runs.runner_may_be_alive(handle, view=view)
                        ):
                            failure = run_failure_payload(
                                self._runs, handle, view=view, observation=observation
                            )
                            if failure is not None:
                                if observation.terminal_status is None:
                                    self._runs.mark_cleanup_uncertain(handle, failure=failure)
                                raise McpToolError(str(failure["remediation"]))
                        if view.visibility == "unobservable":
                            raise RunNamespaceMismatchError(run_id)
                        # Reserve cleanup before releasing the transition lock.
                        self._runs.mark_cleanup_uncertain(handle)
            after: RunState = observation.state
            recovery_required = observation.recovery_required
            confirmed: bool | None = None
            if after == "running":
                # Signal outside the transition lock; concurrent cancels may find the group gone.
                identity = self._runs.cleanup_identity(handle)
                gone = view.visibility == "gone"
                same_boot = identity.boot_id is not None and identity.boot_id == read_boot_id()
                # A prior boot ("gone") proves the trials gone too; "absent" proves only the
                # runner's own group gone. Only a same-boot, observable PID is safe to signal.
                runner_group_gone = (
                    gone
                    or view.visibility == "absent"
                    or (
                        same_boot
                        and view.visibility == "observable"
                        and kill_stale_group(
                            identity.pid,
                            identity.pid_starttime,
                            pgid=identity.pgid,
                            grace_seconds=RUNNER_STOP_GRACE_SECONDS,
                        )
                    )
                )
                with self._runs.transition_lock(handle):
                    terminal_status = self._runs.recorded_terminal_status(handle)
                    cleanup_recovered = self._runs._cleanup_recovered(handle)
                    confirmed = runner_group_gone and (
                        gone
                        or (
                            terminal_status is not None
                            and terminal_status.get("cleanup_confirmed") is True
                        )
                        or cleanup_recovered
                    )
                    if confirmed and not cleanup_recovered:
                        # After recovery recorded cleanup, its marker is recovery's to clear.
                        self._runs.clear_cleanup_uncertain(handle)
                    observation = self._runs.observe(handle, view=view)
                    after = observation.state
                    recovery_required = observation.recovery_required
                    if not confirmed:
                        failure = run_failure_payload(
                            self._runs, handle, view=view, observation=observation
                        )
                        if failure is None:
                            failure = cleanup_uncertain_payload([], run_id=handle.run_id)
                            if self._runs.runner_may_be_alive(handle, view=view):
                                live_step = live_runner_step(
                                    identity.pid, identity.pgid, handle.run_id
                                )
                                failure["remediation"] = (
                                    "Cancellation could not stop the runner, so trial cleanup "
                                    "is unconfirmed. Stop monitoring and ask the operator: "
                                    f"{live_step} Then {recover_run_step(handle.run_id)}."
                                )
                        if observation.terminal_status is None:
                            self._runs.mark_cleanup_uncertain(handle, failure=failure)
                        raise McpToolError(str(failure["remediation"]))
            result = {
                "run_id": run_id,
                "state": after,
                "cleanup_confirmed": confirmed,
                "recovery_required": recovery_required,
            }
            if recovery_required:
                result["failure"] = response_failure(
                    self._runs, handle, view=view, observation=observation
                )
        except Exception as exc:
            self._record_audit(TOOL_CANCEL_RUN, args, resolved, state_before, error=exc)
            raise
        state_after: JsonObject = {"run_state": after, "recovery_required": recovery_required}
        if confirmed is not None:
            state_after["cleanup_confirmed"] = confirmed
        self._record_audit(TOOL_CANCEL_RUN, args, resolved, state_before, state_after=state_after)
        return result

    def _require_resume_ready(self, reg: RegisteredExperiment, from_phase: str) -> None:
        """Refuse a resume the runner's preflight would refuse for any skipped phase.

        :param RegisteredExperiment reg: Experiment being resumed.
        :param str from_phase: Phase to resume from.
        :raises ResumeNotReadyError: A skipped phase has no usable winner for the current config.
        :raises ResumePublicationUnusableError: The publication does not validate or cannot
            be read.
        """
        if reg.phase_names.index(from_phase) == 0:
            return

        def refusal(phase_name: str, exc: Exception) -> Exception:
            """Map an engine refusal to the path-free MCP refusal.

            :param str phase_name: Skipped phase whose winner was checked.
            :param Exception exc: The engine refusal.
            :return Exception: The MCP refusal, or ``exc`` unchanged when it is unexpected.
            """
            if isinstance(exc, (PublicationIntegrityError, PublicationAccessError)):
                log.info("resume refused for experiment=%s: %s", reg.id, exc)
                state: Literal["failed", "permission_denied"] = (
                    "failed" if isinstance(exc, PublicationIntegrityError) else "permission_denied"
                )
                return ResumePublicationUnusableError(reg.id, from_phase, state)
            if isinstance(exc, ResumeWinnerMissingError):
                step = relaunch_step(resume_start(reg.experiment, phase_name), "so it runs first")
                return ResumeNotReadyError(reg.id, from_phase, phase_name, step=step)
            if isinstance(exc, ResumeBoundsChangedError):
                step = relaunch_step(*bounds_restart(reg.experiment, phase_name))
                reason = "was selected under different metric or constraint bounds"
                return ResumeNotReadyError(reg.id, from_phase, phase_name, reason, step=step)
            if isinstance(
                exc, (RuntimeError, KeyError, TypeError, ValueError, AttributeError, OSError)
            ):
                log.info(
                    "resume preflight rejected winner for experiment=%s phase=%s: %s",
                    reg.id,
                    phase_name,
                    exc,
                )
                return ResumeNotReadyError(
                    reg.id,
                    from_phase,
                    phase_name,
                    reason="has no compatible winner for the current config",
                )
            return exc

        _preflight_skipped_winners(
            reg.experiment, from_phase=from_phase, run_deadline=None, error_mapper=refusal
        )

    @staticmethod
    def _current_config_bytes(
        reg: RegisteredExperiment, refusal: _CatalogReloadRefusal | None = None
    ) -> bytes:
        """Read a cataloged config, refusing when it no longer holds the bytes the registry loaded.

        :param RegisteredExperiment reg: Catalog entry.
        :param _CatalogReloadRefusal | None refusal: This call's reread refusal, if any.
        :raises CatalogReloadRefusedError: The file changed and the reread was refused.
        :raises ConfigChangedError: The file changed after the reread.
        :return bytes: The config bytes.
        """
        try:
            data: bytes | None = reg.config_path.read_bytes()
        except OSError as exc:
            log.info("cannot read cataloged config for experiment=%s: %s", reg.id, exc)
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != reg.config_sha256:
            if refusal is not None:
                raise refusal.error()
            raise ConfigChangedError(reg.id)
        return data

    def _pending_handle(self, reg: RegisteredExperiment, run_id: str) -> RunHandle:
        """Build the handle a launch persists before it spawns the runner.

        :param RegisteredExperiment reg: Catalog entry being launched.
        :param str run_id: Minted run id.
        :return RunHandle: A ``launching`` handle with no process identity.
        """
        return RunHandle(
            run_id=run_id,
            experiment_id=reg.id,
            config_sha256=reg.config_sha256,
            config_path=str(reg.config_path),
            pid=None,
            pgid=None,
            pid_starttime=None,
            started_at=utc_now_iso(),
            launch_state="launching",
            allow_cancel=reg.allow_cancel,
            visible_params_at_launch=(
                list(reg.visible_params)
                if isinstance(reg.visible_params, list)
                else reg.visible_params
            ),
        )

    def _record_launch_failure(
        self,
        pending: RunHandle,
        *,
        cleanup_confirmed: bool,
        error_class: str,
    ) -> None:
        """Write a failed launch's terminal status, logging rather than raising on failure.

        :param RunHandle pending: The launch's pre-spawn handle.
        :param bool cleanup_confirmed: Whether any spawned runner group is confirmed gone.
        :param str error_class: Class name of the launch failure.
        """
        try:
            # A runner that already wrote its own terminal status keeps it.
            if self._runs.recorded_terminal_status(pending) is not None:
                return
            write_status_file_if_absent(
                self._runs.status_path(pending.run_id),
                {
                    "run_id": pending.run_id,
                    "returncode": 1,
                    "error_class": error_class,
                    "cleanup_confirmed": cleanup_confirmed,
                    "ended_at": utc_now_iso(),
                    "result_snapshot_state": "failed",
                    "result_snapshot_error": "LaunchDidNotProduceSnapshot",
                    "failure": operator_failure(
                        "internal_error",
                        "preflight",
                        "Ask the operator to inspect the PhaseSweep server diagnostics "
                        "before retrying.",
                    ),
                },
            )
        except Exception:
            # Retain the launch reservation when terminal bookkeeping cannot persist.
            log.exception("failed to finalize launch error for run_id=%s", pending.run_id)

    def _terminate_failed_spawn(
        self,
        handle: RunHandle,
        original_error: BaseException,
        *,
        acknowledged: bool,
    ) -> bool:
        """Kill a spawned runner whose launch bookkeeping failed.

        :param RunHandle handle: The runner's in-memory identity.
        :param BaseException original_error: The launch failure, for the log.
        :param bool acknowledged: Whether the runner may already have launched trials.
        :return bool: Whether the runner and any trial groups are confirmed gone.
        """
        marker_written = False
        try:
            self._runs.mark_cleanup_uncertain(handle)
            marker_written = True
        except BaseException as marker_exc:
            log.error(
                "cleanup uncertain after failed runner launch bookkeeping for "
                "run_id=%s pgid=%s, but failed to persist cleanup uncertainty marker; "
                "original error: %r",
                handle.run_id,
                handle.pgid,
                original_error,
                exc_info=(type(marker_exc), marker_exc, marker_exc.__traceback__),
            )
        try:
            assert handle.pgid is not None
            cleanup_confirmed = kill_stale_group(
                handle.pid,
                handle.pid_starttime,
                pgid=handle.pgid,
                grace_seconds=RUNNER_STOP_GRACE_SECONDS,
            )
        except BaseException:
            log.exception(
                "failed to terminate untracked runner run_id=%s pgid=%s",
                handle.run_id,
                handle.pgid,
            )
            return False
        if cleanup_confirmed and acknowledged:
            # Trial groups are separate, so only the runner's terminal status confirms them gone.
            terminal = self._runs.recorded_terminal_status(handle)
            cleanup_confirmed = terminal is not None and terminal.get("cleanup_confirmed") is True
        if cleanup_confirmed:
            if marker_written:
                try:
                    self._runs.clear_cleanup_uncertain(handle)
                except BaseException:
                    log.exception(
                        "runner cleanup succeeded but its uncertainty marker could not be "
                        "cleared for run_id=%s; retaining the recovery reservation",
                        handle.run_id,
                    )
                    return False
        else:
            log.error(
                "cleanup uncertain after failed runner launch bookkeeping for run_id=%s pgid=%s",
                handle.run_id,
                handle.pgid,
            )
        return cleanup_confirmed

    def _spawn(
        self,
        reg: RegisteredExperiment,
        from_phase: str | None,
        preparation: PreparedRun,
    ) -> RunHandle:
        """Spawn the runner blocked, wait for its persisted receipt, then release it.

        :param RegisteredExperiment reg: Experiment to run.
        :param str | None from_phase: Phase to resume from.
        :param PreparedRun preparation: The launch's preparation and inherited lease.
        :raises OSError: The log or the runner cannot be opened.
        :raises RuntimeError: This process's PID namespace is unreadable.
        :raises _SpawnBookkeepingError: A step after the spawn failed.
        :return RunHandle: The spawned run's handle, as the runner persisted it.
        """
        pending = preparation.handle
        run_id = pending.run_id
        pid_namespace = read_pid_namespace()
        if pid_namespace is None:
            raise RuntimeError("cannot read this process's PID namespace; launch refused")
        ready_read, ready_write = os.pipe()
        ack_read, ack_write = os.pipe()
        cmd = [
            sys.executable,
            # The runner must import the PhaseSweep this server imported, so it keeps or drops
            # the user site as this server does.
            *(["-s"] if sys.flags.no_user_site else []),
            # Keep the script's own directory off sys.path during interpreter startup.
            "-P",
            str(RUNNER_SCRIPT_PATH),
            *_runner_protocol_argv(
                run_id=run_id,
                config_snapshot_path=preparation.config_snapshot_path,
                config_sha256=reg.config_sha256,
                status_path=self._runs.status_path(run_id),
                state_dir=self._state_dir,
                experiment_id=reg.id,
                started_at=pending.started_at,
                launch_ready_fd=ready_write,
                launch_ack_fd=ack_read,
                launch_lease_fd=preparation.lease_fd,
            ),
            "--cwd",
            str(reg.cwd),
        ]
        if reg.allow_cancel:
            cmd.append("--allow-cancel")
        if from_phase is not None:
            cmd += ["--from-phase", from_phase]
        ensure_private_dir(self._state_dir)
        # Once Popen returns, interrupts also require cleanup of the owned child.
        proc: subprocess.Popen[bytes] | None = None
        pid_starttime: int | None = None
        boot_id: str | None = None
        runner_acknowledged = False
        try:
            with open_private_text(self._runs.log_path(run_id), "w") as log_file:
                proc = subprocess.Popen(  # argv list, no shell, server-controlled
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # own session/pgid; survives restart; signal as a group
                    cwd=str(self._state_dir),
                    # Drop only the interpreter's pre-import code hooks; the user site stays
                    # as this server has it, so trainers see the same site as from a shell.
                    env={
                        name: value
                        for name, value in os.environ.items()
                        if name
                        not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONEXECUTABLE")
                    },
                    pass_fds=(ready_write, ack_read, preparation.lease_fd),
                )
                os.close(ready_write)
                ready_write = -1
                os.close(ack_read)
                ack_read = -1
                pid_starttime = read_proc_starttime(proc.pid)
                boot_id = read_boot_id()
                # The child leads its own session, so its PID is its group id.
                handle = replace(
                    pending,
                    pid=proc.pid,
                    pgid=proc.pid,
                    pid_starttime=pid_starttime,
                    launch_state="spawned",
                    boot_id=boot_id,
                    pid_namespace=pid_namespace,
                )
                if pid_starttime is None:
                    raise RuntimeError("spawned runner has no process start time; launch refused")
                if boot_id is None:
                    raise RuntimeError("spawned runner has no boot id; launch refused")
                readable = fd_ready(ready_read, timeout=10.0)
                ready = os.read(ready_read, 1) if readable else b""
                if ready == b"" and readable:
                    # End of file before the ready byte: the runner is exiting without a receipt.
                    try:
                        returncode: int | None = proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        returncode = None
                    if returncode is not None:
                        raise RunnerExitedBeforeReceiptError(run_id, returncode)
                if ready != LAUNCH_READY_BYTE:
                    raise RuntimeError(
                        "detached runner did not persist its launch receipt before launch"
                    )
                persisted = self._runs.get(run_id)
                if persisted != handle:
                    raise RuntimeError("detached runner launch receipt did not match its process")
            # A delivered ACK can release separate trial groups before os.write returns.
            runner_acknowledged = True
            if os.write(ack_write, LAUNCH_ACK_BYTE) != len(LAUNCH_ACK_BYTE):
                raise RuntimeError("could not acknowledge the detached runner launch")
            acknowledged_fd = ack_write
            ack_write = -1
            with contextlib.suppress(OSError):
                os.close(acknowledged_fd)
            return handle
        except BaseException as exc:
            if proc is None:
                # Opening the log or Popen itself failed: no child exists.
                raise
            cleanup_handle = replace(
                pending,
                pid=proc.pid,
                pgid=proc.pid,
                pid_starttime=pid_starttime,
                launch_state="spawned",
                boot_id=boot_id,
                pid_namespace=pid_namespace,
            )
            cleanup_confirmed = self._terminate_failed_spawn(
                cleanup_handle, exc, acknowledged=runner_acknowledged
            )
            raise _SpawnBookkeepingError(exc, cleanup_confirmed=cleanup_confirmed) from exc
        finally:
            for fd in (ready_read, ready_write, ack_read, ack_write):
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)

    def _runner_stop_step(self, handle: RunHandle) -> str | None:
        """Name the operator's way to stop a running run whose cancellation was refused.

        A runner that has exited gets its recovery step, never a signal: its PID may now
        lead another job's group.

        :param RunHandle handle: The run.
        :return str | None: The step, or ``None`` when the run is not running.
        """
        view = self._runs.runner_view(handle)
        observation = self._runs.observe(handle, view=view)
        if observation.state != "running":
            return None
        if not self._runs.runner_may_be_alive(handle, view=view):
            failure = response_failure(self._runs, handle, view=view, observation=observation)
            if failure is not None:
                return str(failure["remediation"])
            return f"Its runner has exited; ask the operator to {recover_run_step(handle.run_id)}."
        if view.visibility == "observable":
            return runner_stop_step(handle.run_id, handle.pid)
        if observation.recovery_required:
            failure = run_failure_payload(self._runs, handle, view=view, observation=observation)
            if failure is not None:
                return str(failure["remediation"])
        return runner_stop_step(handle.run_id, None)

    def _cancel_allowed(self, handle: RunHandle) -> bool:
        """Return whether the run allowed cancel at launch and its catalog entry still does.

        A decataloged run keeps its launch-time permission; an entry that failed to load
        grants it only while every entry with that id declares ``allow.cancel``.

        :param RunHandle handle: The run.
        :return bool: Whether cancellation is allowed.
        """
        if not handle.allow_cancel:
            return False
        try:
            return self._registry.get(handle.experiment_id).allow_cancel
        except CatalogEntryInvalidError:
            return self._registry.failed_entry_allows_cancel(handle.experiment_id)
        except UnknownExperimentError:
            return True
