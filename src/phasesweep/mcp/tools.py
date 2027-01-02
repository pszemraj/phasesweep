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
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, NamedTuple

from phasesweep.config.common import SAFE_NAME_PATTERN, VisibleParamsPolicy
from phasesweep.config.io import ConfigError
from phasesweep.config.models import Experiment
from phasesweep.config.reference import (
    first_sentence,
    lookup_or_suggest,
    packaged_reference,
    reference_notes,
    top_level_entries,
)
from phasesweep.config.search import sampler_warnings
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    LaunchEnvironmentError,
    PublicationAccessError,
    PublicationIntegrityError,
    ResumeSelectionChangedError,
    ResumeWinnerMissingError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    WinnerIntegrityError,
)
from phasesweep.engine.locking import (
    BUSY_PROBE_ERRORS,
    copy_refusal,
    probe_launch_locks,
    running_sweeps,
    sweep_marker_held,
    unreachable_launch_path,
    unwritable_lock_directory,
)
from phasesweep.engine.read import (
    _read_generation_selection,
    generation_config_matches,
    read_result,
)
from phasesweep.engine.resume import _preflight_skipped_winners
from phasesweep.engine.run import trainer_default_warnings
from phasesweep.engine.trial import (
    UnsetListedNames,
    _environment_identity,
    _unset_listed_names,
    unset_listed_sentence,
)
from phasesweep.errors import OperatorAction
from phasesweep.mcp.errors import (
    CatalogEntryInvalidError,
    CatalogError,
    CatalogReloadRefusal,
    CatalogReloadRefusedError,
    ConfigChangedError,
    ExperimentBusyError,
    InvalidPhaseError,
    LaunchInProgressError,
    LockProbeUnavailableError,
    McpToolError,
    NeverRunError,
    OutsideSweepCancelRefusedError,
    PermissionDeniedError,
    ResumeNotReadyError,
    ResumePublicationUnusableError,
    RunLaunchUnsettledError,
    RunNamespaceMismatchError,
    RunnerExitedBeforeReceiptError,
    RunOfAnotherProjectError,
    RunPersistentStateUnavailableError,
    RunSnapshotUnavailableError,
    RunStateUnknownError,
    RunsUnderAnotherRootError,
    StateDirChangedError,
    SweepsRunningError,
    UnknownExperimentError,
    UnknownRunError,
    UnservedRunCancelDeniedError,
    recover_run_step,
)
from phasesweep.mcp.failures import (
    EXPERIMENT_PATH_UNREACHABLE,
    EXPERIMENT_TREE_UNWRITABLE,
    LOCK_DIR_UNUSABLE,
    cleanup_uncertain_payload,
    copy_wording,
    diagnose,
    failure_payload,
    response_failure,
)
from phasesweep.mcp.outside_sweeps import (
    newest_outside_sweep,
    outside_status,
    outside_sweep_entry,
    outside_winners,
    probe_outside_sweep,
    require_reachable_journal,
)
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
from phasesweep.mcp.runner import RUNNER_SCRIPT_PATH
from phasesweep.mcp.runs import (
    LAUNCH_ACK_BYTE,
    LAUNCH_READY_BYTE,
    RUNNER_STOP_GRACE_SECONDS,
    PreparedRun,
    RunHandle,
    RunnerView,
    RunObservation,
    RunState,
    RunStore,
    handle_in_tree,
    holds_run_generation,
    write_status_file_if_absent,
)
from phasesweep.mcp.snapshots import (
    RunResultSnapshot,
    StatusSnapshot,
    WinnerSnapshot,
    capture_pre_generation_result_snapshot,
    parse_result_snapshot,
    run_result_snapshot,
)
from phasesweep.runtime.files import ensure_private_dir, open_private_text
from phasesweep.runtime.json import JsonObject, JsonValue, json_object, json_required
from phasesweep.runtime.process import fd_ready
from phasesweep.runtime.reaper import (
    in_initial_pid_namespace,
    kill_stale_group,
    read_boot_id,
    read_pid_namespace,
    read_proc_starttime,
)
from phasesweep.runtime.terminal import command_line
from phasesweep.runtime.time import parse_utc_iso, utc_now_iso

if TYPE_CHECKING:
    from phasesweep.tracking.publication import DeliveryCounts

log = logging.getLogger("phasesweep.mcp.server")

# Default wait fits within common 30-second MCP client deadlines.
AWAIT_DEFAULT_TIMEOUT_SECONDS = 20
AWAIT_MIN_TIMEOUT_SECONDS = 5
AWAIT_MAX_TIMEOUT_SECONDS = 600
AWAIT_RECHECK_SECONDS = 5

#: A launch result's warning when this process is outside the host's initial PID namespace: the
#: runner joins this namespace and the kernel ends it with the namespace, which no record shows.
SANDBOXED_LAUNCH_WARNING = "This server runs in a sandbox, so the run ends when the sandbox does."

#: Runner startup ignores Python environment settings. Trainers can inherit PYTHONPATH under
#: the execution contract; interpreter home and startup hooks are discarded.
RUNNER_STRIPPED_ENV = ("PYTHONHOME", "PYTHONSTARTUP", "PYTHONEXECUTABLE")


def _runner_environment() -> dict[str, str]:
    """Return the ambient environment an MCP run's runner, and so its trainers, starts with.

    :return dict[str, str]: This server's environment without :data:`RUNNER_STRIPPED_ENV`.
    """
    return {name: value for name, value in os.environ.items() if name not in RUNNER_STRIPPED_ENV}


def _plan_warnings_for_agent(experiment: Experiment) -> list[str]:
    """Collect the plan warnings an agent can read: a parent's result a phase trains again, sampler advice and unset listed variables.

    The search-space and experiment-wide warnings quote config values and choices, which invariant 42 keeps out of every MCP response. A trainer-default warning holds only a phase name and its searched keys, and a sampler warning a phase name, its trial budget and sampler settings.

    :param Experiment experiment: The catalog experiment.
    :return list[str]: The trainer-default warnings, each phase's sampler warnings, then a sentence per group of listed variables the runner's environment lacks, never a value.
    """
    warnings = [
        *trainer_default_warnings(experiment),
        *(warning for phase in experiment.phases for warning in sampler_warnings(phase)),
    ]
    try:
        identity = _environment_identity(
            experiment,
            experiment.phases[0].name,
            require_wandb_online=False,
            ambient=_runner_environment(),
        )
    except LaunchEnvironmentError:
        # A launch refuses this environment with the reason; no variable list improves on it.
        return warnings
    unset = _unset_listed_names(experiment.execution, identity.values)
    wordings: tuple[tuple[bool, Literal["mcp", "mcp-stripped"]], ...] = (
        (False, "mcp"),
        (True, "mcp-stripped"),
    )
    for stripped, where in wordings:
        group = UnsetListedNames(
            tuple(name for name in unset.inherit if (name in RUNNER_STRIPPED_ENV) is stripped),
            tuple(name for name in unset.passthrough if (name in RUNNER_STRIPPED_ENV) is stripped),
        )
        if (sentence := unset_listed_sentence(group, where=where)) is not None:
            warnings.append(sentence)
    return warnings


def _run_elapsed_seconds(
    handle: RunHandle, state: str, terminal_status: Mapping[str, object] | None
) -> int | None:
    """Return a run's wall seconds: since launch while running, to its ``ended_at`` once ended.

    :param RunHandle handle: The run.
    :param str state: The run's derived state.
    :param Mapping[str, object] | None terminal_status: The status that state was derived from.
    :return int | None: Whole seconds, or ``None`` when an endpoint is unreadable.
    """
    started = parse_utc_iso(handle.started_at)
    if started is None:
        return None
    ended: datetime | None
    if state == "running":
        ended = datetime.now(UTC)
    else:
        ended = parse_utc_iso(terminal_status.get("ended_at")) if terminal_status else None
    if ended is None:
        return None
    return max(0, round((ended - started).total_seconds()))


class _RunRead(NamedTuple):
    """One run's resolved handle and the status and winners read for it."""

    handle: RunHandle
    view: RunnerView
    observation: RunObservation  # the observation the result source was chosen from
    experiment: Experiment | None  # the run's config snapshot, when the read loaded it
    status: StatusSnapshot
    winners: Sequence[WinnerSnapshot]
    source: ResultSource
    # The refusal of this read's own catalog reread; another call can change the shared one.
    refusal: _CatalogReloadRefusal | None


@dataclass(frozen=True)
class _CatalogReloadRefusal:
    """Why launches are refused until a catalog reread succeeds."""

    reason: CatalogReloadRefusal
    detail: str
    failed_ids: tuple[str, ...]

    @classmethod
    def from_failures(cls, failures: Sequence[CatalogCheckEntry]) -> _CatalogReloadRefusal:
        """Refuse every launch for a catalog with an alias failure, naming each failed entry.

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

    def __init__(self, registry: Registry, runs: RunStore) -> None:
        """Bind the tools to a catalog and its run store, for this object's life.

        :param Registry registry: Loaded catalog registry, possibly with failed entries.
        :param RunStore runs: Detached-run store.
        """
        self._registry = registry
        self._state_dir = registry.state_dir
        # Tool calls run on worker threads; one lock serializes the edit check and swap.
        self._registry_lock = threading.Lock()
        self._reload_refusal: _CatalogReloadRefusal | None = (
            _CatalogReloadRefusal.from_failures(registry.failures)
            if registry.alias_failures
            else None
        )
        # The failed entries last logged, so a reread that changes nothing logs nothing.
        self._logged_failures = tuple(failure.error for failure in registry.failures)
        self._runs = runs

    def _refresh_registry(self) -> tuple[Registry, _CatalogReloadRefusal | None]:
        """Reread the catalog when it or a listed config changed, and return what to serve.

        A reread whose entries fail only on their own is swapped in, and its failed entries
        refuse only their own ids. An unreadable catalog, a changed ``state_dir`` or an
        alias failure keeps the held registry serving reads and returns the refusal that
        refuses every launch. It never raises.

        :return tuple[Registry, _CatalogReloadRefusal | None]: Registry to serve, and the
            latest reread's catalog-wide refusal or ``None``.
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
                reloaded = Registry.load(registry.catalog_path, bound_state_dir=self._state_dir)
            except Exception as exc:
                error = exc
                refusal = _CatalogReloadRefusal(
                    "state_dir_changed" if isinstance(exc, StateDirChangedError) else "invalid",
                    str(exc) if isinstance(exc, CatalogError) else repr(exc),
                    (),
                )
            else:
                if not reloaded.alias_failures:
                    self._registry = reloaded
                    self._reload_refusal = None
                    failed = tuple(failure.error for failure in reloaded.failures)
                    if failed and failed != self._logged_failures:
                        log.warning(
                            "catalog entries %s failed to load; only their own tools are "
                            "refused until `%s` passes: %s",
                            ", ".join(failure.experiment_id for failure in reloaded.failures),
                            command_line("mcp", "check", "--catalog", str(reloaded.catalog_path)),
                            "; ".join(error or "" for error in failed),
                        )
                    elif not failed:
                        log.info(
                            "reloaded catalog %s: %d experiments",
                            reloaded.catalog_path,
                            len(reloaded),
                        )
                    self._logged_failures = failed
                    return reloaded, None
                refusal = _CatalogReloadRefusal.from_failures(reloaded.failures)
            if refusal != self._reload_refusal:
                log.warning(
                    "catalog reload refused; launches are refused until %s: %s",
                    "the MCP server restarts"
                    if refusal.reason == "state_dir_changed"
                    else (
                        "`"
                        + command_line("mcp", "check", "--catalog", str(registry.catalog_path))
                        + "` passes"
                    ),
                    refusal.detail,
                    exc_info=None if error is None or isinstance(error, CatalogError) else error,
                )
            self._reload_refusal = refusal
            return registry, refusal

    @staticmethod
    def _catalog_status(
        refusal: _CatalogReloadRefusal | None, failed_ids: Sequence[str] = ()
    ) -> JsonObject:
        """Report whether responses come from a catalog whose reread was refused.

        :param _CatalogReloadRefusal | None refusal: The refusal of the reread this call made,
            so the status agrees with the capabilities built from that same reread.
        :param Sequence[str] failed_ids: Failed entries the response concerns, named in the
            remedy when no catalog-wide refusal does.
        :return JsonObject: Staleness, refusal reason and the operator's remedy.
        """
        if refusal is not None:
            remediation: str | None = str(refusal.error())
        elif failed_ids:
            remediation = " ".join(str(CatalogEntryInvalidError(item)) for item in failed_ids)
        else:
            remediation = None
        return {
            "stale": refusal is not None,
            "reload_refusal": refusal.reason if refusal is not None else None,
            "remediation": remediation,
        }

    def list_experiments(self) -> JsonObject:
        """Return the whole path-free catalog.

        :return JsonObject: The entries that loaded, and the catalog's freshness, whose remedy
            names each entry that failed to load.
        """
        registry, refusal = self._refresh_registry()
        failed = tuple(dict.fromkeys(failure.experiment_id for failure in registry.failures))
        return {
            "experiments": registry.summaries(launch_refused=refusal is not None),
            "catalog_status": self._catalog_status(refusal, failed),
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
            "warnings": list(_plan_warnings_for_agent(exp)),
            "catalog_status": self._catalog_status(refusal),
        }

    def latest_run(self, experiment_id: str) -> JsonObject:
        """Return an experiment's newest activity: its newest MCP run, or its sweep on disk.

        :param str experiment_id: Catalog experiment id.
        :raises UnknownExperimentError: The id is not cataloged.
        :raises LockProbeUnavailableError: Telling the two apart needs a lock probe that
            cannot run.
        :return JsonObject: The run, or ``found=false``.
        """
        # An entry that failed to load still has runs to report.
        registry, refusal = self._refresh_registry()
        entry: RegisteredExperiment | None = None
        failed: tuple[str, ...] = ()
        try:
            entry = registry.get(experiment_id)
        except CatalogEntryInvalidError:
            failed = (experiment_id,)
        root = None if entry is None else entry.artifact_root
        handle = self._runs.latest_run_for(experiment_id, root)
        outside = None if entry is None else newest_outside_sweep(self._runs, handle, entry)
        run: JsonObject | None
        if outside is not None:
            run = outside.run_payload(None)
        else:
            run = self._run_payload(handle) if handle is not None else None
        if run is None and root is not None:
            newest = self._runs.latest_run_for(experiment_id, None)
            if newest is not None:
                # "Not found" would deny runs the ID has under the root its entry named before.
                raise RunsUnderAnotherRootError(experiment_id, newest.run_id)
        return {
            "experiment_id": experiment_id,
            "found": run is not None,
            "run": run,
            "catalog_status": self._catalog_status(refusal, failed),
        }

    def _run_payload(
        self,
        handle: RunHandle,
        read: _RunRead | None = None,
    ) -> JsonObject:
        """Build the agent-visible state of one run.

        :param RunHandle handle: The run.
        :param _RunRead | None read: The response's result read, whose observation the state
            comes from and whose unavailable snapshot or publication verdict the failure
            reports, or ``None`` to observe the run here.
        :return JsonObject: Run id, state, launch time, recovery flag and failure.
        """
        if read is None:
            view = self._runs.runner_view(handle)
            observation = self._runs.observe(handle, view=view)
        else:
            view, observation = read.view, read.observation
        return {
            "run_id": handle.run_id,
            "state": observation.state,
            "started_at": handle.started_at,
            "recovery_required": observation.recovery_required,
            "failure": response_failure(
                self._runs,
                handle,
                view=view,
                observation=observation,
                force_snapshot_unavailable=(
                    read is not None and read.source == "terminal_snapshot_unavailable"
                ),
                publication_integrity=None if read is None else read.status.publication_integrity,
            ),
        }

    def status(self, run_id: str) -> JsonObject:
        """Return one run's per-phase progress, winner presence and process state.

        :param str run_id: Run id, or a catalog experiment id (:meth:`_run_reference`).
        :return JsonObject: The path-free status payload.
        """
        registry, refusal = self._refresh_registry()
        entry, run_id = self._run_reference(registry, run_id)
        if entry is not None:
            with self._naming_runs_elsewhere(entry.id):
                result = outside_status(entry)
            result["catalog_status"] = self._catalog_status(refusal)
            return result
        read = self._read_result(run_id, registry, refusal)
        handle = read.handle
        # The observation that chose the result source also gives the run's state.
        run = self._run_payload(handle, read)
        experiment = read.experiment
        delivery: DeliveryCounts | None = None
        if experiment is not None and experiment.mlflow is not None:
            from phasesweep.tracking.publication import delivery_counts

            live = (
                handle.run_id
                if run["state"] == "running" and not run["recovery_required"]
                else None
            )
            delivery = delivery_counts(experiment, handle.run_id, shared=True, live=live)
        result = status_payload(
            handle.experiment_id,
            read.status,
            run,
            tracking_delivery=delivery,
            result_source=read.source,
            elapsed_seconds=_run_elapsed_seconds(
                handle, read.observation.state, read.observation.terminal_status
            ),
        )
        result["catalog_status"] = self._catalog_status(read.refusal)
        return result

    async def await_run(
        self,
        run_id: str,
        timeout_seconds: int = AWAIT_DEFAULT_TIMEOUT_SECONDS,
    ) -> JsonObject:
        """Reread a run's status until it ends, needs recovery, gains a phase winner or times out.

        A read already running when the deadline passes is not interrupted.

        :param str run_id: Run id, or a catalog experiment id (:meth:`_run_reference`).
        :param int timeout_seconds: Longest wait; the tool's input schema bounds it to the
            ``AWAIT_*`` range.
        :return JsonObject: The status payload plus ``changed`` and ``reason``.
        """
        deadline = time.monotonic() + timeout_seconds
        baseline: tuple[JsonValue, JsonValue] | None = None
        won_before: set[str] = set()
        while True:
            read_started = time.monotonic()
            result = await asyncio.to_thread(self.status, run_id)
            read_seconds = time.monotonic() - read_started
            run = json_object(result["run"])
            phases = result["phases"]
            won = {
                json_required(phase["phase"], str, label="phase")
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
        :raises McpToolError: Records exist but no handle can be read.
        :return RunHandle: The handle.
        """
        handle = self._runs.get(run_id)
        if handle is None:
            if self._runs.has_run_records(run_id):
                raise McpToolError(
                    f"the record of run {run_id!r} in the MCP state directory is unreadable or "
                    "orphaned."
                )
            raise UnknownRunError(run_id)
        return handle

    def _read_result(
        self, run_id: str, registry: Registry, refusal: _CatalogReloadRefusal | None
    ) -> _RunRead:
        """Read one run's status and winners from its frozen snapshot or one live study read.

        :param str run_id: Run id.
        :param Registry registry: The catalog this call's reread serves.
        :param _CatalogReloadRefusal | None refusal: That reread's refusal, if any.
        :raises UnknownRunError: The run has no records.
        :raises McpToolError: The run has no readable handle.
        :raises RunSnapshotUnavailableError: The read needs the run's config snapshot and it
            is unusable.
        :raises RunPersistentStateUnavailableError: The live study read failed.
        :return _RunRead: The read; winners are empty when the publication is not usable.
        """
        handle = self._require_run_handle(run_id)
        view = self._runs.runner_view(handle)
        comparison: Experiment | None = None
        # The run's tree is read where the entry whose tree it is names it now, after the
        # project or its `workdir` moved alike.
        located: RegisteredExperiment | None = None
        try:
            entry = registry.get(handle.experiment_id)
            if handle_in_tree(handle, entry.artifact_root):
                comparison = entry.experiment
                located = entry
        except UnknownExperimentError:
            pass
        experiment: Experiment | None = None
        observation = self._runs.observe(handle, view=view)
        snapshot, source = self._result_source(observation)
        if snapshot is None:
            experiment = self._load_run_experiment(handle, located)
            selection = _read_generation_selection(experiment)
            owns_current = selection.current_id == run_id
            if source == "current_shared_study" or (observation.state == "failed" and owns_current):
                require_reachable_journal("run", handle.run_id, experiment)
                try:
                    live_status, views = read_result(
                        experiment,
                        generation_id=run_id,
                        comparison_experiment=comparison,
                        selection=selection,
                    )
                except (
                    ArtifactRootConflictError,
                    StudySchemaMismatchError,
                    StudyStorageUnavailableError,
                    WinnerIntegrityError,
                ) as exc:
                    log.info("persistent state read failed for run=%s: %s", handle.run_id, exc)
                    raise RunPersistentStateUnavailableError("run", handle.run_id) from None
                # A live read may span the runner's final snapshot write; a durable one wins.
                observation = self._runs.observe(handle, view=view)
                snapshot, source = self._result_source(observation)
                if snapshot is None and (
                    observation.runner_awaiting_terminal_status
                    or (
                        owns_current
                        and observation.state == "failed"
                        and _read_generation_selection(experiment).current_id == run_id
                    )
                ):
                    source = "current_shared_study"
                    if comparison is None:
                        live_status = replace(live_status, published_config_matches_current=None)
                    snapshot = run_result_snapshot(
                        live_status, views, represented_config_fingerprint=None
                    )
            if snapshot is None:
                # A runner killed before claiming the tree can still name the standing
                # publication. Never attribute a later run's publication to this handle.
                prior = handle.prior_generation_id
                snapshot = capture_pre_generation_result_snapshot(
                    experiment,
                    published_generation_id=(
                        selection.published_id
                        if prior is not None and selection.current_id == prior
                        else None
                    ),
                )
        else:
            # A frozen result survives a missing config, but delivery and visibility still
            # need the config to identify the experiment it belongs to.
            with contextlib.suppress(RunSnapshotUnavailableError):
                experiment = self._load_run_experiment(handle, located)
        status = snapshot.status
        if source != "current_shared_study":
            matches = None
            generation_id = status.represented_generation_id
            if (
                source == "frozen_run_snapshot"
                and comparison is not None
                and snapshot.represented_config_fingerprint is not None
                and generation_id is not None
                and SAFE_NAME_PATTERN.fullmatch(generation_id)
            ):
                matches = generation_config_matches(
                    comparison,
                    generation_id,
                    snapshot.represented_config_fingerprint,
                    phase_count=len(status.result_phase_plan),
                )
            status = status.model_copy(update={"published_config_matches_current": matches})
        return _RunRead(
            handle, view, observation, experiment, status, snapshot.winners, source, refusal
        )

    def _load_run_experiment(
        self, handle: RunHandle, located: RegisteredExperiment | None
    ) -> Experiment:
        """Load the config snapshot a run was launched with, addressing its tree where it is now.

        :param RunHandle handle: The run.
        :param RegisteredExperiment | None located: The catalog entry whose tree is the run's,
            or ``None`` to read the snapshot as the run launched it.
        :raises RunSnapshotUnavailableError: The snapshot is missing, invalid or does not match
            the handle's digest.
        :return Experiment: The run's config.
        """
        try:
            return self._runs.load_config_snapshot(handle, located)
        except (OSError, ValueError) as exc:
            log.info("invalid config snapshot for run=%s: %s", handle.run_id, exc)
            raise RunSnapshotUnavailableError(handle.run_id) from None

    def _current_visible_params(
        self, experiment_id: str, root: str, handle: RunHandle | None = None
    ) -> VisibleParamsPolicy:
        """Read the latest loaded policy for the experiment that supplied the results.

        :param str experiment_id: Entry whose sampled values the response may expose.
        :param str root: Artifact root of the result being read.
        :param RunHandle | None handle: The run that supplied it; its tree may since have moved
            to the entry's root.
        :return VisibleParamsPolicy: Current policy, or ``none`` for a removed or reassigned entry.
        """
        try:
            entry = self._registry.get(experiment_id)
        except UnknownExperimentError:
            return "none"
        if entry.artifact_root == root or (
            handle is not None and handle_in_tree(handle, entry.artifact_root)
        ):
            return entry.visible_params
        return "none"

    def _run_reference(
        self, registry: Registry, run_id: str
    ) -> tuple[RegisteredExperiment | None, str]:
        """Resolve a tool's ``run_id`` argument, reading an experiment id as ``get_latest_run`` does.

        An experiment id names the experiment's newest activity. When that is the newest MCP
        run, the call proceeds under that run's own id, so a run this server launched is read
        from its own record, stopped by its own handle and never described as a sweep the
        operator started.

        :param Registry registry: The catalog this call serves.
        :param str run_id: The ``run_id`` argument.
        :raises CatalogEntryInvalidError: The reference names a catalog entry that failed to load.
        :raises LockProbeUnavailableError: Telling the two apart needs a lock probe that cannot
            run.
        :return tuple[RegisteredExperiment | None, str]: The entry whose sweep on disk the call
            addresses, or ``None`` with the run id to use.
        """
        entry = outside_sweep_entry(registry, run_id)
        if entry is None:
            return None, run_id
        handle = self._runs.latest_run_for(entry.id, entry.artifact_root)
        if handle is not None and newest_outside_sweep(self._runs, handle, entry) is None:
            return None, handle.run_id
        return entry, run_id

    @contextlib.contextmanager
    def _naming_runs_elsewhere(self, experiment_id: str) -> Iterator[None]:
        """Replace "never run" for an ID whose MCP runs wrote to another artifact root.

        The entry's root changes when its ``workdir`` is edited or a symlink is repointed. Its
        earlier runs then belong to the other root, and the ID has still run.

        :param str experiment_id: Catalog id passed as the run id.
        :raises RunsUnderAnotherRootError: Nothing ran at the current root, but MCP runs exist.
        :return Iterator[None]: Context covering a read that can find nothing.
        """
        try:
            yield
        except NeverRunError:
            newest = self._runs.latest_run_for(experiment_id, None)
            if newest is None:
                raise
            raise RunsUnderAnotherRootError(experiment_id, newest.run_id) from None

    def winners(self, run_id: str, *, published_generation_id: str | None = None) -> JsonObject:
        """Return a run's phase winners under its parameter visibility policy.

        :param str run_id: Run id, or a catalog experiment id (:meth:`_run_reference`).
        :param str | None published_generation_id: Last successful publication to read.
        :return JsonObject: The path-free winners payload.
        """
        registry, refusal = self._refresh_registry()
        if published_generation_id is None:
            entry, run_id = self._run_reference(registry, run_id)
        else:
            entry = outside_sweep_entry(registry, run_id)
            if entry is None:
                handle = self._require_run_handle(run_id)
                entry = registry.get(handle.experiment_id)
                if not handle_in_tree(handle, entry.artifact_root):
                    raise McpToolError("The run's experiment is no longer at this catalog entry.")
                read = self._read_result(run_id, registry, refusal)
                if read.status.published_generation_id != published_generation_id:
                    raise McpToolError(
                        "This run did not report that publication. Use its experiment id to "
                        "read the current publication."
                    )
        if entry is not None:
            with self._naming_runs_elsewhere(entry.id):
                result = outside_winners(
                    entry,
                    lambda: self._current_visible_params(entry.id, entry.artifact_root),
                    published_generation_id=published_generation_id,
                )
            result["catalog_status"] = self._catalog_status(refusal)
            return result
        read = self._read_result(run_id, registry, refusal)
        status = read.status
        # A concurrent catalog reload can tighten the policy while the result is being read.
        current_policy: VisibleParamsPolicy = (
            self._current_visible_params(
                read.handle.experiment_id, read.handle.artifact_root, read.handle
            )
            if read.experiment is not None
            else "none"
        )
        result = winners_payload(
            read.handle.experiment_id,
            status,
            read.winners,
            result_source=read.source,
            run_id=run_id,
            visible_params=intersect_visible_params(
                read.handle.visible_params_at_launch, current_policy
            ),
        )
        result["failure"] = response_failure(
            self._runs,
            read.handle,
            view=read.view,
            observation=read.observation,
            force_snapshot_unavailable=read.source == "terminal_snapshot_unavailable",
            publication_integrity=status.publication_integrity,
        )
        result["catalog_status"] = self._catalog_status(read.refusal)
        return result

    @staticmethod
    def _result_source(
        observation: RunObservation,
    ) -> tuple[RunResultSnapshot | None, ResultSource]:
        """Decide whether a run's results come from its frozen or live study.

        :param RunObservation observation: Terminal status and liveness from one observation.
        :return tuple[RunResultSnapshot | None, ResultSource]: Frozen snapshot and result source.
        """
        terminal = observation.terminal_status
        if terminal is None or terminal.get("result_snapshot_state") == "pending":
            live = observation.runner_awaiting_terminal_status
        else:
            snapshot = parse_result_snapshot(terminal)
            live = observation.state == "running"
            if snapshot is not None:
                return snapshot, "frozen_run_snapshot"
        return None, "current_shared_study" if live else "terminal_snapshot_unavailable"

    def _sweeps_running(
        self, reg: RegisteredExperiment, handles: Sequence[RunHandle]
    ) -> SweepsRunningError | None:
        """Refuse, before a spawn, a launch the sweep guard would refuse in the runner.

        This state's live runners count as well as the markers, since one spawned a moment ago
        has not taken its marker yet. A dead runner counts while a trainer it started holds its
        marker, and no longer, as for a sweep started with ``phasesweep run``: what recovery
        still settles concerns its own experiment alone.

        :param RegisteredExperiment reg: The experiment to launch; only its config's setting counts.
        :param Sequence[RunHandle] handles: This state's runs, used to name blocking sweeps and
            find runners that have started but have yet to take their sweep marker.
        :raises McpToolError: The lock directory cannot be read.
        :return SweepsRunningError | None: The refusal, naming this state's runs by run id and
            catalog id, or ``None`` when the launch may start.
        """
        if reg.experiment.allow_concurrent_sweeps:
            return None
        # Read before the markers, so a run that ends in between holds neither.
        alive = {
            handle.run_id
            for handle in handles
            if handle.experiment_id != reg.id and self._runs.launch_lease_held(handle.run_id)
        }
        try:
            sweeps = running_sweeps(reg.experiment)
        except BUSY_PROBE_ERRORS as exc:
            log.info("sweep marker probe failed for experiment=%s: %s", reg.id, exc)
            raise McpToolError(LOCK_DIR_UNUSABLE) from None
        marked = {sweep.generation_id for sweep in sweeps}
        blockers = {
            handle.run_id: handle.experiment_id
            for handle in sorted(handles, key=lambda item: (item.started_at, item.run_id))
            if handle.run_id in alive | marked
        }
        others = [sweep.experiment for sweep in sweeps if sweep.generation_id not in blockers]
        if not blockers and not others:
            return None
        return SweepsRunningError(
            [*blockers.items(), *((None, name) for name in dict.fromkeys(others))],
            dead=[run_id for run_id in blockers if run_id not in alive],
        )

    def launch(self, experiment_id: str, from_phase: str | None = None) -> JsonObject:
        """Start an experiment as a detached run.

        :param str experiment_id: Catalog experiment id.
        :param str | None from_phase: Phase to resume from.
        :raises CatalogReloadRefusedError: The catalog file does not validate, names another
            ``state_dir``, or has two entries sharing one engine namespace.
        :raises CatalogEntryInvalidError: This experiment's own entry failed to load.
        :raises UnknownExperimentError: The id is not cataloged.
        :raises PermissionDeniedError: The entry allows no launch, or no ``from_phase``.
        :raises InvalidPhaseError: ``from_phase`` names no phase of the experiment.
        :raises ResumeNotReadyError: An earlier phase has no compatible winner.
        :raises ResumePublicationUnusableError: The publication does not validate or cannot
            be read.
        :raises LaunchInProgressError: Another launch holds the launch lock.
        :raises ExperimentBusyError: The experiment already has a live run, or another process
            holds its lock.
        :raises McpToolError: The entry's tree is a copy whose writes its standing original
            would meet, or a required directory is unusable, so the runner would fail its
            preflight.
        :raises LockProbeUnavailableError: The experiment's lock file cannot be read.
        :raises SweepsRunningError: Another sweep or a trainer it left runs on this machine, or
            another of this state's runners is alive, and the experiment's config does not set
            ``allow_concurrent_sweeps``.
        :raises RunStateUnknownError: A run record is unreadable.
        :raises ConfigChangedError: The config changed after this call's reread.
        :raises RunnerExitedBeforeReceiptError: The runner exited before its launch receipt.
        :raises RuntimeError: The runner's process identity could not be read.
        :return JsonObject: The run id, experiment id, ``running`` state, and a warning when
            this process runs in a sandbox whose end ends the run.
        """
        registry, refusal = self._refresh_registry()
        if refusal is not None:
            raise refusal.error()
        reg = registry.get(experiment_id)
        if not reg.allow_launch:
            raise PermissionDeniedError("launch", experiment_id)
        if from_phase is not None:
            if not reg.allow_from_phase:
                raise PermissionDeniedError("from_phase", experiment_id)
            if from_phase not in reg.phase_names:
                raise InvalidPhaseError(experiment_id, from_phase)
            self._require_resume_ready(reg, from_phase)
        # Hold the launch lock across inventory, the busy and sweep checks, and spawn.
        with self._runs.launch_lock() as acquired:
            if not acquired:
                raise LaunchInProgressError()
            handles, unreadable = self._runs.launch_inventory()
            abandoned = False
            for run_id in sorted(
                {handle.run_id for handle in handles}
                | {record.run_id for record in unreadable if record.run_id is not None}
            ):
                lease = self._runs.claim_pre_spawn_orphan(run_id)
                if lease is None:
                    continue
                abandoned = True
                recovered_log = self._runs.clear_pre_spawn_orphan(run_id, lease)
                if recovered_log is not None:
                    log.info("preserved abandoned launch log run=%s at %s", run_id, recovered_log)
            if abandoned:
                handles, unreadable = self._runs.launch_inventory()
            if unreadable:
                raise RunStateUnknownError(unreadable)
            for inventory_handle in handles:
                observation = self._runs.observe(inventory_handle)
                if observation.state != "running":
                    continue
                if inventory_handle.experiment_id == experiment_id:
                    raise ExperimentBusyError(
                        experiment_id,
                        inventory_handle.run_id,
                        recovery_required=observation.recovery_required,
                    )
            # Read before the lock probe, so any generation claimed after this read belongs to
            # a sweep that took the lock after the probe and is newer than this run. A missing
            # or damaged pointer reads as no generation and never stops the launch.
            prior_generation_id = _read_generation_selection(reg.experiment).current_id
            # The runner's lock refuses a copy before it waits on its original's lock or meets
            # the sweep guard, so neither is what this launch reports.
            try:
                copied = copy_refusal(reg.experiment)
            except BUSY_PROBE_ERRORS as exc:
                log.info("sweep marker probe failed for experiment=%s: %s", experiment_id, exc)
                raise McpToolError(LOCK_DIR_UNUSABLE) from None
            refused_copy = None if copied is None else copy_wording(copied)
            if refused_copy is not None:
                log.info("launch refused for experiment=%s: %s", experiment_id, copied)
                raise McpToolError(refused_copy)
            # A CLI sweep or a lock directory the runner cannot use would fail the runner at
            # preflight after this call reported it running; the runner's own acquisition
            # still covers a lock taken between this probe and its start.
            try:
                lock_held = probe_launch_locks(reg.experiment)
            except BUSY_PROBE_ERRORS as exc:
                log.info("lock probe failed for experiment=%s: %s", experiment_id, exc)
                # An OS error comes from the lock file itself, anything else from the lock
                # directory the sweep marker and GPU leases need.
                if isinstance(exc, OSError):
                    raise LockProbeUnavailableError(experiment_id) from None
                raise McpToolError(LOCK_DIR_UNUSABLE) from None
            if lock_held:
                raise ExperimentBusyError(experiment_id, None)
            # The runner's lock refuses both in this order (``unwritable_launch_directory``); a
            # path that cannot be reached needs a mount or a restore, not write access.
            unreachable = unreachable_launch_path(reg.experiment)
            if unreachable is not None:
                log.info("launch refused for experiment=%s: %s", experiment_id, unreachable)
                raise McpToolError(EXPERIMENT_PATH_UNREACHABLE)
            unwritable: Exception | None
            try:
                unwritable = unwritable_lock_directory(reg.experiment)
            except ConfigError as exc:
                unwritable = exc
            if unwritable is not None:
                log.info("launch refused for experiment=%s: %s", experiment_id, unwritable)
                raise McpToolError(EXPERIMENT_TREE_UNWRITABLE)
            # The runner's own marker would refuse it at preflight.
            sweeps_running = self._sweeps_running(reg, handles)
            if sweeps_running is not None:
                raise sweeps_running
            config_bytes = self._current_config_bytes(reg, refusal)
            # Persisted before the spawn, with no process identity yet.
            pending = RunHandle(
                run_id=self._runs.new_run_id(reg.id),
                experiment_id=reg.id,
                config_sha256=reg.config_sha256,
                config_path=str(reg.config_path),
                artifact_root=reg.artifact_root,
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
                prior_generation_id=prior_generation_id,
            )
            preparation = self._runs.prepare_launch(pending, config_bytes)
            try:
                handle = self._spawn(reg, from_phase, preparation)
            finally:
                self._runs.finish_launch_preparation(preparation)
        return {
            "run_id": handle.run_id,
            "experiment_id": experiment_id,
            "state": "running",
            "warning": None if in_initial_pid_namespace() else SANDBOXED_LAUNCH_WARNING,
        }

    def cancel(self, run_id: str) -> JsonObject:
        """Stop a running run: SIGTERM, a grace period, then SIGKILL to the runner's group.

        Trial groups are separate from the runner's, so cleanup is confirmed only by the
        runner's own terminal status or by recovery.

        :param str run_id: Run id, or a catalog experiment id (:meth:`_run_reference`).
        :raises CatalogEntryInvalidError: The id names a catalog entry that failed to load.
        :raises UnknownRunError: The run has no records.
        :raises McpToolError: Records exist but no handle can be read.
        :raises PermissionDeniedError: The run's catalog entry does not allow cancel now.
        :raises UnservedRunCancelDeniedError: The entry has left the catalog, names another
            experiment's output or fails to load, and cancel was not allowed at launch.
        :raises RunOfAnotherProjectError: The run's catalog entry names a copy of the project
            the run launched in, which still stands.
        :raises RunLaunchUnsettledError: The launch has no process identity yet.
        :raises RunNamespaceMismatchError: The runner lives in another PID namespace.
        :raises McpToolError: Cleanup needs operator recovery.
        :raises OutsideSweepCancelRefusedError: The id names an experiment's sweep on disk,
            which this server did not start.
        :raises NeverRunError: The id names an experiment that never ran.
        :raises LockProbeUnavailableError: The id names an experiment whose lock cannot be
            probed.
        :return JsonObject: The final state, cleanup confirmation and recovery flag.
        """
        # A refused reread keeps the last valid catalog, so a typo cannot strand a live run.
        registry, _refusal = self._refresh_registry()
        entry, run_id = self._run_reference(registry, run_id)
        if entry is not None:
            # As the reads do, so an experiment that never ran is not called a sweep on disk.
            with self._naming_runs_elsewhere(entry.id):
                sweep = probe_outside_sweep(entry)
                if not sweep.found:
                    raise NeverRunError(run_id)
            raise OutsideSweepCancelRefusedError(run_id, running=sweep.busy)
        handle = self._require_run_handle(run_id)
        # The operator's current allow.cancel decides, so a grant or a revocation reaches a live
        # run, but only from the entry whose tree is the run's: an id since pointed at another
        # experiment's output says nothing about this one. Such a run, like a decataloged one,
        # has no current entry and keeps its launch-time permission; an entry that failed to
        # load grants it only with that permission and while every entry with that id declares
        # allow.cancel. An entry naming a copy of the run's still-standing tree is another
        # project's, whose catalog would stop a sweep it never started.
        unserved: Literal["gone", "failed"] | None = None
        try:
            current = registry.get(handle.experiment_id)
            if handle_in_tree(handle, current.artifact_root):
                allowed = current.allow_cancel
            elif holds_run_generation(handle, current.artifact_root):
                raise RunOfAnotherProjectError(run_id)
            else:
                unserved, allowed = "gone", handle.allow_cancel
        except CatalogEntryInvalidError:
            unserved = "failed"
            allowed = handle.allow_cancel and registry.failed_entry_allows_cancel(
                handle.experiment_id
            )
        except UnknownExperimentError:
            unserved, allowed = "gone", handle.allow_cancel
        if not allowed:
            if unserved is not None and not handle.allow_cancel:
                raise UnservedRunCancelDeniedError(run_id, unserved)
            raise PermissionDeniedError("cancel", handle.experiment_id)
        view = self._runs.runner_view(handle)
        observation = self._runs.observe(handle, view=view)
        if observation.state == "running":
            with self._runs.transition_lock(handle):
                handle = self._require_run_handle(run_id)
                view = self._runs.runner_view(handle)
                observation = self._runs.observe(handle, view=view)
                if observation.state == "running":
                    if handle.launch_state == "launching":
                        raise RunLaunchUnsettledError(run_id)
                    if observation.recovery_required and (
                        view.visibility != "observable"
                        or not observation.runner_awaiting_terminal_status
                    ):
                        failure = diagnose(
                            self._runs, handle, view=view, observation=observation
                        ).failure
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
            # A prior boot ("gone") proves the trials gone too. Only a same-boot, observable
            # PID is safe to signal; a free lease proves only the runner process gone, so its
            # group is left to recovery's host-side proof.
            runner_group_gone = gone or (
                same_boot
                and view.visibility == "observable"
                and kill_stale_group(
                    identity.pid,
                    identity.pid_starttime,
                    pgid=identity.pgid,
                    grace_seconds=RUNNER_STOP_GRACE_SECONDS,
                )
            )
            with self._runs.transition_lock(handle):
                terminal_status = self._runs.recorded_terminal_status(handle)
                cleanup_recovered = self._runs.cleanup_recovery(handle) is not None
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
                    failure = diagnose(
                        self._runs, handle, view=view, observation=observation
                    ).failure
                    if failure is None:
                        failure = cleanup_uncertain_payload(handle.run_id)
                        if observation.runner_awaiting_terminal_status:
                            failure["remediation"] = (
                                f"Cancellation could not stop runner PID {identity.pid}. "
                                "Ask the user to check the runner where it started and, "
                                f"after it exits, {recover_run_step(handle.run_id)}."
                            )
                    if observation.terminal_status is None:
                        self._runs.mark_cleanup_uncertain(handle, failure=failure)
                    raise McpToolError(str(failure["remediation"]))
        if (
            after == "failed"
            and observation.terminal_status is None
            and view.visibility == "observable"
        ):
            try:
                held = sweep_marker_held(handle.artifact_root, generation_id=run_id)
            except BUSY_PROBE_ERRORS as exc:
                log.info("sweep marker probe failed for run=%s: %s", run_id, exc)
                raise McpToolError(LOCK_DIR_UNUSABLE) from None
            if held:
                raise McpToolError(
                    "The runner exited and processes from this run still hold its sweep lock. "
                    f"Ask the user to {recover_run_step(run_id)}. Add `--confirm` to stop them."
                )
        result: JsonObject = {
            "run_id": run_id,
            "state": after,
            "cleanup_confirmed": confirmed,
            "recovery_required": recovery_required,
        }
        if recovery_required:
            result["failure"] = response_failure(
                self._runs, handle, view=view, observation=observation
            )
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
                return ResumeNotReadyError(
                    reg.id, from_phase, phase_name, "has no published winner", restart=True
                )
            if isinstance(exc, ResumeSelectionChangedError):
                return ResumeNotReadyError(
                    reg.id,
                    from_phase,
                    phase_name,
                    f"was selected under {exc.selected_under}",
                    # This check reads no ledger, so the run may refuse the phase's study too.
                    restart="a different config" not in exc.changed,
                )
            if isinstance(exc, WinnerIntegrityError) and exc.action is OperatorAction.FIX_CONFIG:
                # The one winner a config key refuses; every other is a damaged record.
                return ResumeNotReadyError(
                    reg.id,
                    from_phase,
                    phase_name,
                    "has an incomplete result, and allow_incomplete_on_timeout is false",
                    restart=True,
                )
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
                    "has no winner this config can reuse",
                    restart=False,
                )
            return exc

        # The runner repeats this check with the ledger read and warns there.
        _preflight_skipped_winners(
            reg.experiment,
            from_phase=from_phase,
            run_deadline=None,
            studies=None,
            error_mapper=refusal,
        )

    @staticmethod
    def _current_config_bytes(
        reg: RegisteredExperiment, refusal: _CatalogReloadRefusal | None
    ) -> bytes:
        """Read a cataloged config, refusing when it no longer holds the bytes the registry loaded.

        :param RegisteredExperiment reg: Catalog entry.
        :param _CatalogReloadRefusal | None refusal: This call's reread refusal, if any.
        :raises CatalogReloadRefusedError: The file changed and the reread was refused.
        :raises ConfigChangedError: The file changed after the reread.
        :return bytes: The config bytes.
        """
        try:
            data = reg.config_path.read_bytes() if reg.paths_unchanged() else None
        except (OSError, RuntimeError) as exc:
            log.info("cannot read cataloged config for experiment=%s: %s", reg.id, exc)
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != reg.config_sha256:
            if refusal is not None:
                raise refusal.error()
            raise ConfigChangedError(reg.id)
        return data

    def _record_launch_failure(
        self,
        pending: RunHandle,
        *,
        cleanup_confirmed: bool,
        error: BaseException,
    ) -> None:
        """Write a failed launch's terminal status, logging rather than raising on failure.

        :param RunHandle pending: The launch's pre-spawn handle.
        :param bool cleanup_confirmed: Whether any spawned runner group is confirmed gone.
        :param BaseException error: The launch failure; a runner's early exit is recorded in the
            words the refusal gives the agent.
        """
        error_class = type(error).__name__
        try:
            # A runner that already wrote its own terminal status keeps it.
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
                    "failure": failure_payload(
                        "internal_error",
                        "preflight",
                        str(error)
                        if isinstance(error, RunnerExitedBeforeReceiptError)
                        else f"Run {pending.run_id} did not start ({error_class}); no trial ran.",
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
        :raises RuntimeError: The spawned runner's identity or receipt cannot be read.
        :return RunHandle: The spawned run's handle, which the runner persisted before its
            receipt.
        """
        pending = preparation.handle
        run_id = pending.run_id
        ready_read = ready_write = ack_read = ack_write = -1
        proc: subprocess.Popen[bytes] | None = None
        pid_starttime: int | None = None
        boot_id: str | None = None
        pid_namespace: str | None = None
        handle: RunHandle | None = None
        runner_acknowledged = False
        try:
            pid_namespace = read_pid_namespace()
            assert pid_namespace is not None, "every catalog load requires a readable namespace"
            ready_read, ready_write = os.pipe()
            ack_read, ack_write = os.pipe()
            cmd = [
                sys.executable,
                # The runner must import the PhaseSweep this server imported, so it keeps or drops
                # the user site as this server does.
                *(["-s"] if sys.flags.no_user_site else []),
                # Ignore PYTHONPATH at startup while keeping it in the ambient trainer environment.
                # Keep the script's own directory off sys.path too.
                "-E",
                "-P",
                str(RUNNER_SCRIPT_PATH),
                "--run-id",
                run_id,
                "--state-dir",
                str(self._state_dir),
                "--launch-ready-fd",
                str(ready_write),
                "--launch-ack-fd",
                str(ack_read),
                "--launch-lease-fd",
                str(preparation.lease_fd),
                "--cwd",
                str(reg.cwd),
            ]
            if from_phase is not None:
                cmd += ["--from-phase", from_phase]
            ensure_private_dir(self._state_dir)
            with open_private_text(self._runs.log_path(run_id), "w") as log_file:
                proc = subprocess.Popen(  # argv list, no shell, server-controlled
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # own session/pgid; survives restart; signal as a group
                    cwd=str(self._state_dir),
                    env=_runner_environment(),
                    pass_fds=(ready_write, ack_read, preparation.lease_fd),
                )
                pid_starttime = read_proc_starttime(proc.pid)
                boot_id = read_boot_id()
                handle = pending.spawned(
                    proc.pid, pid_starttime, boot_id, pid_namespace, pgid=proc.pid
                )
                os.close(ready_write)
                ready_write = -1
                os.close(ack_read)
                ack_read = -1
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
            # Only a launch that never created a process has nothing to clean up.
            cleanup_confirmed = proc is None
            if proc is not None:
                if pid_starttime is None:
                    # Nothing has waited on the child, so its PID is still its own and a late
                    # read of its start time identifies it; without one nothing is signalled.
                    try:
                        pid_starttime = read_proc_starttime(proc.pid)
                    except Exception:
                        log.exception("cannot read the start time of runner run_id=%s", run_id)
                cleanup_confirmed = self._terminate_failed_spawn(
                    pending.spawned(proc.pid, pid_starttime, boot_id, pid_namespace, pgid=proc.pid),
                    exc,
                    acknowledged=runner_acknowledged,
                )
            self._record_launch_failure(pending, cleanup_confirmed=cleanup_confirmed, error=exc)
            raise
        finally:
            for fd in (ready_read, ready_write, ack_read, ack_write):
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)
