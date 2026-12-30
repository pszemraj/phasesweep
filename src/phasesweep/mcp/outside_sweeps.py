"""Read an experiment's sweep that no MCP run record describes, such as one ``phasesweep run`` started.

A tool's run reference equal to a catalog experiment id names that experiment's sweep on disk
whenever that, not an MCP run, is the experiment's newest activity (:func:`newest_outside_sweep`).
The catalog refuses ids that end like a minted run id, so such a reference never also names a
run. The sweep's state comes from what CLI ``status`` reads, the experiment lock and the
current-generation pointer, and its results from the same live read an MCP run gets, on the
generation the pointer names and with that generation's own recorded config.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from phasesweep.config.common import VisibleParamsPolicy
from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import _read_artifact_root_binding
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    BudgetBelowOneTrialError,
    PhaseTimeoutError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    WinnerIntegrityError,
)
from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint
from phasesweep.engine.ledger import resolved_ledger_path
from phasesweep.engine.locking import (
    BUSY_PROBE_ERRORS,
    experiment_is_busy,
    unreachable_launch_path,
)
from phasesweep.engine.paths import (
    _artifact_root_binding_path,
    _artifact_root_identity,
    _experiment_dir,
)
from phasesweep.engine.provenance import _load_generation_provenance
from phasesweep.engine.read import (
    GenerationSelection,
    _read_generation_selection,
    generation_config_matches,
    read_result,
)
from phasesweep.mcp.errors import (
    CatalogEntryInvalidError,
    JournalLeftBehindByMoveError,
    LockProbeUnavailableError,
    McpToolError,
    NeverRunError,
    RunPersistentStateUnavailableError,
    UnknownExperimentError,
)
from phasesweep.mcp.failures import OutsideSweepOutcome, outside_sweep_failure
from phasesweep.mcp.redaction import intersect_visible_params, status_payload, winners_payload
from phasesweep.mcp.registry import RegisteredExperiment, Registry
from phasesweep.mcp.runs import RunHandle, RunState, RunStore
from phasesweep.mcp.snapshots import (
    McpPublicationState,
    StatusSnapshot,
    WinnerSnapshot,
    capture_pre_generation_result_snapshot,
    parse_result_snapshot,
    run_result_snapshot,
)
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.shutdown import PhaseSweepShutdown

log = logging.getLogger("phasesweep.mcp.server")

#: What the engine records on the current-generation pointer for a sweep a shutdown signal
#: stopped: the handler's exit for SIGINT, SIGTERM and SIGHUP alike, or Python's own for a
#: Ctrl-C that arrives where PhaseSweep does not own SIGINT.
_SIGNAL_ERROR_CLASSES = frozenset({PhaseSweepShutdown.__name__, KeyboardInterrupt.__name__})

_OUTCOME_STATES: dict[OutsideSweepOutcome, RunState] = {
    "running": "running",
    "published": "succeeded",
    "signal": "cancelled",
    "timeout": "failed",
    "budget_below_one_trial": "failed",
    "error": "failed",
    "no_outcome": "failed",
}


def outside_sweep_entry(registry: Registry, reference: str) -> RegisteredExperiment | None:
    """Resolve a tool's run reference: a catalog experiment id names that experiment, not a run.

    This is the one rule that tells the two apart; any other reference is a run id. Whether the
    experiment's sweep on disk or its newest MCP run answers is :func:`newest_outside_sweep`'s.

    :param Registry registry: The catalog this call serves.
    :param str reference: The ``run_id`` argument.
    :raises CatalogEntryInvalidError: The reference names a catalog entry that failed to load.
    :return RegisteredExperiment | None: The entry, or ``None`` when the reference is a run id.
    """
    try:
        return registry.get(reference)
    except CatalogEntryInvalidError:
        raise
    except UnknownExperimentError:
        return None


@dataclass(frozen=True)
class OutsideSweep:
    """An experiment's sweep on disk: whether something holds its lock, and its pointer."""

    entry: RegisteredExperiment
    busy: bool
    selection: GenerationSelection

    @property
    def found(self) -> bool:
        """Whether anything ever ran: the lock is held or a generation was claimed."""
        return self.busy or self.selection.current_id is not None

    @property
    def outcome(self) -> OutsideSweepOutcome:
        """Classify the sweep as CLI ``status`` does: a held lock is a running operation."""
        if self.busy:
            return "running"
        state = self.selection.current_state
        if state == "published":
            return "published"
        if state in ("failed", "publication_failed"):
            if self.selection.current_error_class in _SIGNAL_ERROR_CLASSES:
                return "signal"
            if self.selection.current_error_class == PhaseTimeoutError.__name__:
                return "timeout"
            if self.selection.current_error_class == BudgetBelowOneTrialError.__name__:
                return "budget_below_one_trial"
            return "error"
        # A pointer still ``running`` under a free lock: its process ended without a word.
        return "no_outcome"

    def run_payload(self, publication_integrity: McpPublicationState | None) -> JsonObject:
        """Build the agent-visible run state, with the experiment id as its run id.

        Nothing on disk records when a CLI sweep started, and only its own shell can stop it,
        so it has no start time and never needs recovery here.

        :param McpPublicationState | None publication_integrity: The response's publication
            verdict, or ``None`` when it reports none.
        :return JsonObject: Run id, state, null start time, recovery flag and failure.
        """
        outcome = self.outcome
        return {
            "run_id": self.entry.id,
            "state": _OUTCOME_STATES[outcome],
            "started_at": None,
            "recovery_required": False,
            "failure": outside_sweep_failure(outcome, publication_integrity),
        }


def _outside_sweep_is_busy(entry: RegisteredExperiment) -> bool:
    """Probe the experiment lock, redacting the path if it cannot be read.

    :param RegisteredExperiment entry: The experiment.
    :raises LockProbeUnavailableError: The experiment's lock file cannot be probed.
    :return bool: Whether the lock is held.
    """
    try:
        return experiment_is_busy(entry.experiment, root_only=True)
    except BUSY_PROBE_ERRORS as exc:
        log.info("lock probe failed for experiment=%s: %s", entry.id, exc)
        raise LockProbeUnavailableError(entry.id) from None


def require_reachable_journal(
    kind: Literal["run", "experiment"], name: str, experiment: Experiment
) -> None:
    """Refuse a live read of a journal that cannot be reached, which CLI ``status`` refuses too.

    Read anyway, a journal behind a dangling link or missing from a started tree holds no
    trials (:func:`phasesweep.engine.locking.unreachable_launch_path`).

    :param Literal["run", "experiment"] kind: Whether the read named an MCP run or an
        experiment's sweep on disk.
    :param str name: The run id or the experiment id.
    :param Experiment experiment: The config whose journal the read uses.
    :raises RunPersistentStateUnavailableError: The journal cannot be reached.
    """
    unreachable = unreachable_launch_path(experiment)
    if unreachable is not None:
        log.info("persistent state read failed for %s=%s: %s", kind, name, unreachable)
        raise RunPersistentStateUnavailableError(kind, name)


def probe_outside_sweep(entry: RegisteredExperiment) -> OutsideSweep:
    """Read the current-generation pointer, checking the writer's lock on either side.

    A held lock on either probe reports a running sweep, even if a writer starts or ends
    during the pointer read. The probe reads the lock and the pointer only, never the journal,
    so a sweep whose journal cannot be reached still has a state, and an MCP run that owns the
    current generation still answers from its frozen snapshot; the reads of its trials refuse
    that journal (:func:`require_reachable_journal`).

    :param RegisteredExperiment entry: The experiment.
    :raises LockProbeUnavailableError: The experiment's lock file cannot be probed, so a running
        sweep would read as stopped.
    :raises RunPersistentStateUnavailableError: The binding is unreadable, malformed or in
        another format.
    :return OutsideSweep: The probe and the pointer.
    """
    busy = _outside_sweep_is_busy(entry)
    # The catalog locates the tree. Only the generation's own config can validate its ledger.
    try:
        _read_artifact_root_binding(
            _artifact_root_binding_path(entry.experiment),
            record=f"Artifact root for experiment {entry.id!r}",
        )
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        log.info("artifact-root binding read failed for experiment=%s: %s", entry.id, exc)
        raise RunPersistentStateUnavailableError("experiment", entry.id) from None
    selection = _read_generation_selection(entry.experiment)
    return OutsideSweep(entry, _outside_sweep_is_busy(entry) or busy, selection)


def newest_outside_sweep(
    runs: RunStore, handle: RunHandle | None, entry: RegisteredExperiment
) -> OutsideSweep | None:
    """Return the experiment's sweep on disk when it, not the newest MCP run, is the newest activity.

    An MCP launch in progress or a live runner is the newest. A run that remains reserved for
    recovery can be older than a sweep on disk. The sweep on disk is newer when its lock is
    held or its pointer has moved away from the latest MCP run's generation at closeout, even
    if a replay restored an earlier MCP publication. Without closeout evidence, compare with
    the generation seen at launch, and keep the MCP run if it still owns the current generation.

    :param RunStore runs: The server's run store.
    :param RunHandle | None handle: The experiment's newest MCP run, if any.
    :param RegisteredExperiment entry: The experiment.
    :raises LockProbeUnavailableError: The answer needs a lock probe that cannot run.
    :return OutsideSweep | None: The sweep, or ``None`` to report the MCP run or nothing.
    """
    terminal = None
    if handle is not None:
        observation = runs.observe(handle)
        if observation.runner_awaiting_terminal_status or (
            handle.launch_state == "launching"
            and observation.state == "running"
            and runs.launch_lease_held(handle.run_id) is not False
        ):
            return None
        terminal = observation.terminal_status
    sweep = probe_outside_sweep(entry)
    if not sweep.found:
        return None
    if handle is None or sweep.busy:
        return sweep
    current = sweep.selection.current_id
    if current is None or current == handle.run_id:
        return None
    snapshot = None if terminal is None else parse_result_snapshot(terminal)
    seen = None if snapshot is None else snapshot.status.current_generation_id
    return None if current == (seen or handle.prior_generation_id) else sweep


@dataclass(frozen=True)
class _OutsideRead:
    """One read of a sweep on disk: its probe, status and winners."""

    sweep: OutsideSweep
    status: StatusSnapshot
    winners: Sequence[WinnerSnapshot]
    visible_params_at_launch: VisibleParamsPolicy | None


def _read_outside_sweep(
    entry: RegisteredExperiment, *, published_generation_id: str | None = None
) -> _OutsideRead:
    """Read the sweep's status and winners on the generation its pointer names.

    The generation's recorded config addresses its study, so a sweep started from another
    directory or with ``--set`` overrides reads its own trials, and its labels compare with
    the catalog's config.

    :param RegisteredExperiment entry: The experiment.
    :param str | None published_generation_id: Publication to read instead of current activity.
    :raises LockProbeUnavailableError: The experiment's lock file cannot be probed.
    :raises NeverRunError: Nothing holds the lock and no generation was ever claimed.
    :raises JournalLeftBehindByMoveError: The generation's config records its journal where the
        project stood before it moved, and the catalog's config names it elsewhere now.
    :raises RunPersistentStateUnavailableError: The study or the generation's config is
        unreadable, or the journal that config names cannot be reached.
    :return _OutsideRead: The read.
    """
    sweep = probe_outside_sweep(entry)
    if (
        published_generation_id is not None
        and sweep.selection.published_id != published_generation_id
    ):
        raise McpToolError(
            "That generation is no longer the experiment's available publication. "
            "Read get_run_status by experiment id for the current publication."
        )
    if not sweep.found:
        raise NeverRunError(entry.id)
    generation_id = published_generation_id or sweep.selection.current_id
    catalog_experiment = entry.experiment
    visible_params_at_launch: VisibleParamsPolicy | None = None
    if generation_id is None:
        # Something holds the lock before any generation exists, so no study can be read yet.
        snapshot = capture_pre_generation_result_snapshot(catalog_experiment)
    else:
        left_behind = False
        try:
            generation = _load_generation_provenance(
                _experiment_dir(catalog_experiment), generation_id
            )
            experiment, visible_params_at_launch = generation.experiment, generation.visible_params
            if _artifact_root_identity(experiment) != entry.artifact_root:
                raise WinnerIntegrityError("The recorded workdir points to another artifact root")
            # The snapshot keeps the journal's absolute place while the tree is re-rooted, so
            # after the project moved with its journal the read addresses the old place.
            left_behind = generation.recorded_root != entry.artifact_root and resolved_ledger_path(
                experiment
            ) != resolved_ledger_path(catalog_experiment)
            # The generation's own config names the journal holding its trials, which can
            # differ from the catalog's, as with --set.
            require_reachable_journal("experiment", entry.id, experiment)
            live_status, views = read_result(
                experiment,
                generation_id=generation_id,
                comparison_experiment=catalog_experiment,
                selection=sweep.selection,
            )
        except (
            ArtifactRootConflictError,
            RunPersistentStateUnavailableError,
            StudySchemaMismatchError,
            StudyStorageUnavailableError,
            WinnerIntegrityError,
        ) as exc:
            log.info("persistent state read failed for experiment=%s: %s", entry.id, exc)
            if left_behind:
                raise JournalLeftBehindByMoveError(entry.id) from None
            raise RunPersistentStateUnavailableError("experiment", entry.id) from None
        snapshot = run_result_snapshot(live_status, views, represented_config_fingerprint=None)
        if snapshot.status.published_config_matches_current is None:
            # Before its summary exists, the generation's own config is the producing one.
            plan_length = len(snapshot.status.result_phase_plan)
            matches = generation_config_matches(
                catalog_experiment,
                generation_id,
                _experiment_semantic_fingerprint(experiment, phase_count=plan_length),
                phase_count=plan_length,
                load=lambda _: generation,
            )
            snapshot = snapshot.model_copy(
                update={
                    "status": snapshot.status.model_copy(
                        update={"published_config_matches_current": matches}
                    )
                }
            )
    return _OutsideRead(sweep, snapshot.status, snapshot.winners, visible_params_at_launch)


def outside_status(entry: RegisteredExperiment) -> JsonObject:
    """Build the ``get_run_status`` payload of an experiment's sweep on disk.

    :param RegisteredExperiment entry: The experiment.
    :raises LockProbeUnavailableError: The experiment's lock file cannot be probed.
    :raises NeverRunError: The experiment never ran.
    :raises JournalLeftBehindByMoveError: Its generation recorded its journal before the
        project moved.
    :raises RunPersistentStateUnavailableError: Its persistent state is unreadable.
    :return JsonObject: The payload, without ``catalog_status``.
    """
    read = _read_outside_sweep(entry)
    return status_payload(
        entry.id,
        read.status,
        read.sweep.run_payload(read.status.publication_integrity),
        tracking_delivery=None,
        result_source="current_shared_study",
        elapsed_seconds=None,
        run_generation=read.sweep.selection.current_id,
    )


def outside_winners(
    entry: RegisteredExperiment,
    current_policy: Callable[[], VisibleParamsPolicy],
    *,
    published_generation_id: str | None = None,
) -> JsonObject:
    """Build the ``get_run_results`` payload of an experiment's sweep on disk.

    An MCP generation's provenance keeps its launch policy even when the server's run state
    has been replaced. A plain CLI generation has no launch policy to restrict the catalog's.

    :param RegisteredExperiment entry: The experiment to read.
    :param Callable[[], VisibleParamsPolicy] current_policy: Policy getter evaluated after the result read.
    :param str | None published_generation_id: Publication to read instead of current activity.
    :raises LockProbeUnavailableError: The experiment's lock file cannot be probed.
    :raises NeverRunError: The experiment never ran.
    :raises JournalLeftBehindByMoveError: Its generation recorded its journal before the
        project moved.
    :raises RunPersistentStateUnavailableError: Its persistent state is unreadable.
    :return JsonObject: The payload, without ``catalog_status``.
    """
    read = _read_outside_sweep(entry, published_generation_id=published_generation_id)
    visible_params = current_policy()
    result = winners_payload(
        entry.id,
        read.status,
        read.winners,
        result_source="current_shared_study",
        run_id=entry.id,
        visible_params=(
            visible_params
            if read.visible_params_at_launch is None
            else intersect_visible_params(read.visible_params_at_launch, visible_params)
        ),
        run_generation=read.sweep.selection.current_id,
    )
    result["failure"] = (
        read.sweep.run_payload(read.status.publication_integrity)["failure"]
        if published_generation_id is None
        else outside_sweep_failure("published", read.status.publication_integrity)
    )
    return result
