"""Persist detached run identities, logs and terminal status.

Run state is derived from process visibility and recorded evidence; reads write nothing.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Literal,
    NotRequired,
    TypeAlias,
    TypeGuard,
)
from uuid import UUID, uuid4

from pydantic import (
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
)
from typing_extensions import TypedDict

from phasesweep.config.common import SAFE_NAME_PATTERN, is_sha256_hex
from phasesweep.config.io import load_experiment_snapshot
from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import _tree_still_at
from phasesweep.engine.paths import _artifact_root_identity, _generation_dir
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.formats import CLEANUP_UNCERTAINTY_SCHEMA_VERSION, MCP_STATE_FORMAT_VERSION
from phasesweep.runtime.files import (
    ensure_private_dir,
    entry_exists,
    fsync_directory,
    open_lock_file,
    private_atomic_create_text,
    private_atomic_write_text,
    try_flock,
    try_lock_file,
    unlink_durably,
    unlock_file,
)
from phasesweep.runtime.json import (
    RecordFormatError,
    json_text,
    strict_json_loads,
    versioned_object,
)
from phasesweep.runtime.reaper import (
    guardian_exit_timeout,
    identity_from_earlier_boot,
    is_pid_namespace,
    is_same_live_process,
    read_boot_id,
    reap_child,
    same_pid_namespace,
)
from phasesweep.runtime.time import parse_utc_iso

if TYPE_CHECKING:
    # The registry builds on this module's run store.
    from phasesweep.mcp.registry import RegisteredExperiment

RunState = Literal["running", "succeeded", "failed", "cancelled"]
RunLaunchState = Literal["launching", "spawned"]
#: How this process can see a run's runner. ``observable``: its PID and start
#: time can be probed here. ``gone``: its boot ended, so neither it nor any trial
#: it started remains. A runner recorded in another PID namespace, whose PID
#: numbers name unrelated processes here, is never probed or signalled; the
#: kernel lock it holds on its lease for its whole life answers instead:
#: ``unobservable`` while it is held, ``absent`` once it is free. An absent
#: runner is dead, but its trials may not be, so only recovery settles it.
RunnerVisibility: TypeAlias = Literal["observable", "absent", "gone", "unobservable"]

# phasesweep.mcp.runner writes
# LAUNCH_READY_BYTE once its process identity is durable, and
# phasesweep.mcp.tools writes LAUNCH_ACK_BYTE once it has recorded that
# receipt, settling ownership of the spawned process.
LAUNCH_READY_BYTE = b"R"
LAUNCH_ACK_BYTE = b"A"
#: How long a SIGTERMed runner group gets before SIGKILL. A runner confirms its
#: trials' cleanup by waiting for their guardians, and a guardian whose trainer root
#: had just exited finishes its helper settle and SIGTERM grace first. The runner allows
#: that guardian :func:`~phasesweep.runtime.reaper.guardian_exit_timeout`; this grace adds
#: room for the runner's ledger and status writes after that wait. It is fixed at import:
#: the runner and its guardians are other processes, timed by the guardian's own constants,
#: so a test that shortens them in this process leaves the runner's needs unchanged.
RUNNER_STOP_GRACE_SECONDS = guardian_exit_timeout() + 15.0

log = logging.getLogger("phasesweep.mcp.runs")


_RUN_EVIDENCE_SUFFIXES = (
    ".config.yaml",
    ".status.json",
    ".log",
    ".cleanup_uncertain.json",
    ".cleanup_recovery.json",
    ".launch.lock",
    ".transition.lock",
)
# Every record of a run is a file named after it, and a filename holds at most 255 bytes.
_MAX_RUN_ID_LENGTH = 255 - max(len(suffix) for suffix in (".json", *_RUN_EVIDENCE_SUFFIXES))


def _is_run_id(value: str) -> bool:
    """Return whether ``value`` can name a run: safe characters, short enough for its records.

    :param str value: Candidate run id, from an agent or a filename.
    :return bool: Whether every record of a run with that id fits in one filename.
    """
    return len(value) <= _MAX_RUN_ID_LENGTH and SAFE_NAME_PATTERN.fullmatch(value) is not None


def ends_like_minted_run_id(value: str) -> bool:
    """Return whether ``value`` ends as every minted run id does: ``-`` and 32 lowercase hex digits.

    The catalog refuses such ids, so a catalog id never equals a run id minted for any entry,
    and a tool reference that is a catalog id can only name that experiment.

    :param str value: Candidate catalog id.
    :return bool: Whether it has the suffix :meth:`RunStore.new_run_id` appends.
    """
    _head, dash, tail = value.rpartition("-")
    return bool(dash) and len(tail) == 32 and all(char in "0123456789abcdef" for char in tail)


#: The operator's step for a state directory in another format, which nothing migrates.
FRESH_STATE_DIR_STEP = "Point the catalog's `state_dir` at a new directory."
_STATE_FORMAT_MARKER_NAME = ".phasesweep-format.json"
_STATE_FORMAT_MARKER_PAYLOAD = {"schema_version": MCP_STATE_FORMAT_VERSION}
_UNMARKED_RUNS = "it holds runs but no format marker"


@dataclass(frozen=True)
class UnreadableRecord:
    """A persisted run record :meth:`RunStore.launch_inventory` cannot read."""

    run_id: str | None
    """The run the record belongs to, or ``None`` for a handle file whose stem is no run id."""
    label: str
    """How the operator finds it: the run id, or ``runs/<file name>``."""


class UnsupportedStateFormatError(ValueError):
    """An MCP state directory uses an unsupported format and requires a fresh state directory."""

    def __init__(self, state_dir: Path, detail: str) -> None:
        """Name the state directory and what its format check found.

        :param Path state_dir: The MCP state directory.
        :param str detail: What is wrong with its format.
        """
        super().__init__(f"MCP state directory {state_dir}: {detail}.")


class DamagedStateError(PhaseSweepError):
    """An MCP state directory in the current format is missing a part or holds an unreadable marker."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_TREE


def _read_json_object(path: Path) -> dict[str, object] | None:
    """Read a JSON object, returning ``None`` for missing or malformed files.

    :param Path path: JSON file to read.
    :return dict[str, object] | None: Parsed object, or ``None`` when unavailable or invalid.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def write_status_file(status_path: Path, payload: dict[str, object]) -> None:
    """Atomically write a detached-run terminal status payload.

    :param Path status_path: Destination ``status.json`` path for the run.
    :param dict[str, object] payload: JSON-serializable terminal status payload.
    """
    private_atomic_write_text(status_path, json_text(payload, indent=2, sort_keys=False))


def write_status_file_if_absent(status_path: Path, payload: dict[str, object]) -> bool:
    """Atomically create a server failure only while no runner status exists.

    :param Path status_path: Destination ``status.json`` path for the run.
    :param dict[str, object] payload: JSON-serializable server failure payload.
    :return bool: Whether this call created the status; ``False`` if one already exists.
    """
    try:
        private_atomic_create_text(status_path, json_text(payload, indent=2, sort_keys=False))
    except FileExistsError:
        return False
    return True


@dataclass(frozen=True)
class ProcessIdentity:
    """Persisted process identity used for PID-reuse-safe runner cleanup."""

    pid: int | None
    pgid: int | None
    pid_starttime: int | None
    boot_id: str | None = None
    pid_namespace: str | None = None


@dataclass(frozen=True)
class RunnerView:
    """Runner visibility derived once and reused within one state decision."""

    visibility: RunnerVisibility


class TerminalStatus(TypedDict):
    """Validated current-format terminal fields; unrelated JSON fields remain intact."""

    run_id: str
    returncode: int
    cleanup_confirmed: bool
    error_class: NotRequired[str | None]
    failure: NotRequired[dict[str, object] | None]
    ended_at: NotRequired[str | None]
    result_snapshot_state: NotRequired[Literal["pending", "complete", "failed"] | None]
    result_snapshot: NotRequired[object]
    result_publication_state: NotRequired[Literal["prepared", "committed"] | None]
    result_publication_generation_id: NotRequired[str | None]
    result_snapshot_error: NotRequired[str | None]
    recovered_attempt_ids: NotRequired[list[Annotated[str, Field(min_length=1)]] | None]
    recovered_attempt_generations: NotRequired[
        dict[Annotated[str, Field(min_length=1)], Annotated[str, Field(min_length=1)]] | None
    ]
    uncertain_attempt_ids: NotRequired[list[Annotated[str, Field(min_length=1)]] | None]


class RecoveredAttemptLocation(TypedDict):
    """Validated trial location named by operator cleanup evidence."""

    phase: Annotated[str, Field(min_length=1)]
    trial_number: Annotated[int, Field(ge=0)]
    generation_id: Annotated[str, Field(min_length=1)]


class CleanupRecovery(TypedDict):
    """Validated recovery evidence bound to one run and configuration digest."""

    run_id: str
    config_sha256: str
    # Only JSON true: Literal[True] would also accept 1 and 1.0, which equal True.
    cleanup_confirmed: Annotated[StrictBool, Field(gt=False)]
    reaped_attempt_ids: list[Annotated[str, Field(min_length=1)]]
    reaped_attempt_locations: dict[Annotated[str, Field(min_length=1)], RecoveredAttemptLocation]


_TERMINAL_STATUS_ADAPTER: TypeAdapter[TerminalStatus] = TypeAdapter(TerminalStatus)
_CLEANUP_RECOVERY_ADAPTER: TypeAdapter[CleanupRecovery] = TypeAdapter(CleanupRecovery)


@dataclass(frozen=True)
class RunObservation:
    """One coherent run decision from terminal, cleanup and process evidence.

    The terminal status is reread after a dead-runner probe. Reuse this
    observation within one payload, and obtain a new one after acquiring a
    transition lock, performing cleanup or reading mutable result artifacts.
    """

    state: RunState
    recovery_required: bool
    cleanup_recovery_required: bool
    snapshot_recovery_required: bool
    terminal_status: TerminalStatus | None
    #: Whether an absent or pending terminal record still has a live runner.
    runner_awaiting_terminal_status: bool


@dataclass(frozen=True)
class RunHandle:
    """Immutable, on-disk identity of one detached sweep."""

    __pydantic_config__ = ConfigDict(extra="forbid")

    run_id: StrictStr
    experiment_id: StrictStr
    config_sha256: StrictStr
    # Absolute path of the cataloged config file. The run's config snapshot
    # lives in the state directory, so its relative paths resolve against this
    # file's directory, never the snapshot's own location, and the recorded
    # trainer code revision leaves this file out.
    config_path: StrictStr
    # The resolved root at launch. Reopening the same config can follow a repointed link.
    artifact_root: StrictStr
    pid: StrictInt | None
    pgid: StrictInt | None
    # Native process start time; None only before spawn.
    pid_starttime: StrictInt | None
    started_at: StrictStr  # ISO-8601 UTC
    visible_params_at_launch: Literal["none", "all"] | list[StrictStr]
    launch_state: RunLaunchState = "spawned"
    allow_cancel: StrictBool = False
    # Boot that numbered the PID; None only before spawn.
    boot_id: StrictStr | None = None
    # Platform PID-space identity; None only before spawn.
    pid_namespace: StrictStr | None = None
    # The experiment's current generation as the launch read it, None when no pointer named a
    # safe id: a sweep on disk supersedes this run only with a generation written later.
    prior_generation_id: StrictStr | None = None

    def spawned(
        self,
        pid: int,
        pid_starttime: int | None,
        boot_id: str | None,
        pid_namespace: str | None,
        *,
        pgid: int,
    ) -> RunHandle:
        """Bind the runner identity observed during launch to this handle.

        The runner persists only a complete identity. The server also needs a handle
        for cleanup if reading that identity failed partway through launch.

        :param int pid: Runner PID.
        :param int | None pid_starttime: Process start time, if read.
        :param str | None boot_id: Host boot ID, if read.
        :param str | None pid_namespace: PID namespace, if read.
        :param int pgid: Runner process group, its PID when starting a new session.
        :return RunHandle: The spawned handle.
        """
        return replace(
            self,
            pid=pid,
            pgid=pgid,
            pid_starttime=pid_starttime,
            launch_state="spawned",
            boot_id=boot_id,
            pid_namespace=pid_namespace,
        )

    @property
    def process_identity(self) -> ProcessIdentity:
        """Return the recorded runner identity, including unset pre-spawn fields."""
        return ProcessIdentity(
            pid=self.pid,
            pgid=self.pgid,
            pid_starttime=self.pid_starttime,
            boot_id=self.boot_id,
            pid_namespace=self.pid_namespace,
        )


_RUN_HANDLE_ADAPTER: TypeAdapter[RunHandle] = TypeAdapter(RunHandle)


def holds_run_generation(handle: RunHandle, artifact_root: str) -> bool:
    """Tell whether the artifact tree at ``artifact_root`` holds the run's generation directory.

    :param RunHandle handle: The run, whose id names its generation.
    :param str artifact_root: Resolved artifact root of the tree in question.
    :return bool: Whether that directory is there; a copy of the run's tree holds one too.
    """
    return _generation_dir(Path(artifact_root), handle.run_id).is_dir()


def holds_run_or_prior_generation(handle: RunHandle, artifact_root: str) -> bool:
    """Tell whether a tree holds the run's generation or the one current at its launch.

    A runner killed before its claim leaves no generation of its own, so the one current at its
    launch is what marks its tree, when there was one. Every copy taken before the run holds
    that one too, so it proves only the tree standing where the run launched.

    :param RunHandle handle: The run, whose id and ``prior_generation_id`` name the generations.
    :param str artifact_root: Resolved artifact root of the tree in question.
    :return bool: Whether either directory is there; a copy of the run's tree holds them too.
    """
    prior = handle.prior_generation_id
    return holds_run_generation(handle, artifact_root) or (
        prior is not None and _generation_dir(Path(artifact_root), prior).is_dir()
    )


def handle_in_tree(handle: RunHandle, artifact_root: str) -> bool:
    """Tell whether the artifact tree now at ``artifact_root`` is the run's tree.

    The run's tree is the one it launched in while that tree still stands there: a copy holds
    the run's generation too, but the run's runner and trainers are the original's. A tree
    elsewhere that holds the generation is the run's once no tree holding it stands at the
    launch root, because the tree moved there; a new project at the old path holds none. A
    run killed before its claim has no generation, and the one current at its launch is also in
    every copy taken before the run, so no tree elsewhere is that run's.

    :param RunHandle handle: The run.
    :param str artifact_root: Resolved artifact root of the tree in question.
    :return bool: Whether the run launched there, or its tree moved there.
    """
    launched = handle.artifact_root
    if launched == artifact_root:
        return True
    return holds_run_generation(handle, artifact_root) and not (
        _tree_still_at(launched, artifact_root) and holds_run_generation(handle, launched)
    )


@dataclass
class PreparedRun:
    """Owned pre-spawn launch preparation and its inherited kernel lease."""

    handle: RunHandle
    lease: IO[str]

    @property
    def lease_fd(self) -> int:
        """Return the lease descriptor the runner inherits and holds until it exits."""
        return self.lease.fileno()

    def close(self) -> None:
        """Release this server process's copy of the lease; the runner's copy keeps it held."""
        self.lease.close()


class RunStore:
    """Filesystem store for run handles, logs, and status files under a state dir."""

    def __init__(self, state_dir: Path, *, existing: bool = False) -> None:
        """Bind the store to ``state_dir``, creating and marking a fresh layout unless ``existing``.

        :param Path state_dir: Root directory for runs, logs, config snapshots and the launch lock.
        :param bool existing: Open a recorded layout without creating paths or changing modes.
        :raises UnsupportedStateFormatError: The marker names another format, or durable run
            data has no marker.
        :raises DamagedStateError: The marker is unreadable or malformed, or the marker exists
            and a layout directory is missing.
        :raises ValueError: ``existing`` is set and ``state_dir`` is not an MCP state directory.
        """
        self._runs_dir = state_dir / "runs"
        self._logs_dir = state_dir / "logs"
        self._launch_lock_path = state_dir / ".launch.lock"
        self._format_marker_path = state_dir / _STATE_FORMAT_MARKER_NAME
        if existing:
            self._require_existing_layout(state_dir)
            return
        fresh = not entry_exists(self._format_marker_path)
        if not fresh:
            self._require_current_marker()
        elif self._has_durable_state_evidence():
            raise UnsupportedStateFormatError(state_dir, _UNMARKED_RUNS)
        for directory in (state_dir, self._runs_dir, self._logs_dir):
            ensure_private_dir(directory)
        if fresh:
            try:
                private_atomic_create_text(
                    self._format_marker_path,
                    json_text(_STATE_FORMAT_MARKER_PAYLOAD, sort_keys=False),
                )
            except FileExistsError:
                # A concurrent initializer won the create.
                self._require_current_marker()

    def _require_existing_layout(self, state_dir: Path) -> None:
        """Require a recorded, marked store layout at ``state_dir``.

        :param Path state_dir: Candidate MCP state directory.
        :raises UnsupportedStateFormatError: The marker names another format, or durable run
            data has no marker.
        :raises DamagedStateError: The marker exists and the layout is damaged.
        :raises ValueError: ``state_dir`` is not an MCP state directory.
        """
        try:
            os.lstat(self._format_marker_path)
        except (FileNotFoundError, NotADirectoryError):
            if self._has_durable_state_evidence():
                raise UnsupportedStateFormatError(state_dir, _UNMARKED_RUNS) from None
            # A missing state directory already says its subdirectories are missing.
            layout = (self._runs_dir, self._logs_dir) if state_dir.is_dir() else (state_dir,)
            missing = [str(path) for path in layout if not path.is_dir()]
            detail = (
                "expected directories are missing: " + ", ".join(missing)
                if missing
                else f"it has no format marker and no run data under {state_dir}"
            )
            raise ValueError(f"not an existing MCP state directory; {detail}.") from None
        except OSError:
            # Marker presence is unknown until directory validation succeeds.
            pass
        missing = [
            str(path) for path in (state_dir, self._runs_dir, self._logs_dir) if not path.is_dir()
        ]
        if missing:
            raise DamagedStateError(
                f"MCP state directory {state_dir} has its format marker but is missing "
                f"{', '.join(missing)}."
            )
        self._require_current_marker()

    def _require_current_marker(self) -> None:
        """Require the exact current format marker.

        :raises UnsupportedStateFormatError: The marker declares another format.
        :raises DamagedStateError: The marker is unreadable or malformed.
        """
        marker = self._format_marker_path
        try:
            raw = marker.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise DamagedStateError(
                f"MCP state format marker {marker} cannot be read: {exc}."
            ) from exc
        try:
            payload = versioned_object(
                strict_json_loads(raw), record="format marker", version=MCP_STATE_FORMAT_VERSION
            )
        except RecordFormatError as exc:
            raise UnsupportedStateFormatError(marker.parent, str(exc)) from exc
        except ValueError:
            payload = None
        if payload != _STATE_FORMAT_MARKER_PAYLOAD:
            raise DamagedStateError(f"MCP state format marker {marker} is damaged.")

    def _has_durable_state_evidence(self) -> bool:
        """Return whether the layout holds any run or log entry.

        :return bool: Whether run-store data is present.
        :raises DamagedStateError: A run or log directory cannot be listed.
        """
        for directory in (self._runs_dir, self._logs_dir):
            if not directory.is_dir():
                continue
            try:
                with os.scandir(directory) as entries:
                    if next(entries, None) is not None:
                        return True
            except OSError as exc:
                raise DamagedStateError(f"cannot list {directory}: {exc}") from exc
        return False

    @contextlib.contextmanager
    def launch_lock(self) -> Iterator[bool]:
        """Try, without blocking, to hold the launch lock across the launch checks and spawn.

        The file lock serializes threads and servers sharing this state directory.

        :return Iterator[bool]: Context manager yielding True when the lock was acquired.
        """
        handle = try_lock_file(self._launch_lock_path)
        try:
            yield handle is not None
        finally:
            if handle is not None:
                unlock_file(handle)

    @contextlib.contextmanager
    def transition_lock(self, handle: RunHandle | str) -> Iterator[None]:
        """Serialize cancellation markers with confirmed recovery for one run, across processes.

        Only writers take it; deriving state never does.

        :param RunHandle | str handle: Run or run id whose cleanup transition is protected.
        :return Iterator[None]: Context manager holding the lock until exit.
        """
        import fcntl

        run_id = handle if isinstance(handle, str) else handle.run_id
        lock_handle = open_lock_file(self._logs_dir / f"{run_id}.transition.lock")
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX)
            yield
        finally:
            unlock_file(lock_handle)

    @staticmethod
    def new_run_id(experiment_id: str) -> str:
        """Mint a fresh, collision-resistant run id prefixed with the experiment id.

        :param str experiment_id: Catalog id to include in the run id prefix.
        :return str: Newly generated safe run id, which :func:`ends_like_minted_run_id`.
        """
        return f"{experiment_id}-{uuid4().hex}"

    def log_path(self, run_id: str) -> Path:
        """Return the operator-only captured stdout/stderr log path.

        :param str run_id: Run whose log is located.
        :return Path: Captured output path in the store's log directory.
        """
        return self._logs_dir / f"{run_id}.log"

    def status_path(self, run_id: str) -> Path:
        """Return the operator-only runner terminal-status path.

        :param str run_id: Run whose terminal status is located.
        :return Path: Terminal-status JSON path in the store's log directory.
        """
        return self._logs_dir / f"{run_id}.status.json"

    def config_snapshot_path(self, run_id: str) -> Path:
        """Return the operator-only immutable runner config path.

        :param str run_id: Run whose immutable config is located.
        :return Path: Config snapshot YAML path in the store's log directory.
        """
        return self._logs_dir / f"{run_id}.config.yaml"

    def load_config_snapshot(
        self, handle: RunHandle, entry: RegisteredExperiment | None = None
    ) -> Experiment:
        """Load the run's config snapshot, verified against the digest its handle records.

        Relative paths in the snapshot resolve against the cataloged config's directory. With
        the catalog entry whose tree is the run's, the snapshot takes the entry's ``workdir``
        and ``storage`` so both still reach the run's records after a move. The engine checks
        whether the journal belongs to the tree. Taking the entry's own ``workdir`` keeps an
        experiment directory that is itself a link addressed through that link.

        :param RunHandle handle: Run whose snapshot and digest are read.
        :param RegisteredExperiment | None entry: The catalog entry whose tree is the run's
            (:func:`handle_in_tree`), or ``None`` to read the snapshot as the run launched it.
        :raises OSError: If the snapshot cannot be read.
        :raises ValueError: If the snapshot is invalid, its digest differs or it resolves to
            a tree that does not hold the run.
        :return Experiment: Parsed experiment from the verified snapshot bytes.
        """
        experiment = load_experiment_snapshot(
            self.config_snapshot_path(handle.run_id),
            handle.config_sha256,
            source=f"run snapshot {handle.run_id}",
            config_dir=(
                Path(handle.config_path).parent if entry is None else entry.config_path.parent
            ),
        )
        if entry is not None:
            experiment = experiment.model_copy(
                update={"workdir": entry.experiment.workdir, "storage": entry.experiment.storage}
            )
        root = _artifact_root_identity(experiment)
        if not handle_in_tree(handle, root):
            raise ValueError(
                f"the run's config resolves to {root} instead of its launch artifact root "
                f"{handle.artifact_root}"
            )
        return experiment

    def cleanup_uncertain_path(self, run_id: str) -> Path:
        """Return the operator-only unconfirmed-cleanup marker path.

        :param str run_id: Run whose cleanup marker is located.
        :return Path: Unconfirmed-cleanup JSON path in the store's log directory.
        """
        return self._logs_dir / f"{run_id}.cleanup_uncertain.json"

    def cleanup_recovery_path(self, run_id: str) -> Path:
        """Return the operator-only cleanup recovery evidence path.

        :param str run_id: Run whose cleanup recovery evidence is located.
        :return Path: Cleanup recovery JSON path in the store's log directory.
        """
        return self._logs_dir / f"{run_id}.cleanup_recovery.json"

    def launch_lease_path(self, run_id: str) -> Path:
        """Return the private lease path, which the run's runner keeps locked while it lives.

        :param str run_id: Run whose lease is located.
        :return Path: Launch lock path in the store's log directory.
        """
        return self._logs_dir / f"{run_id}.launch.lock"

    def prepare_launch(self, handle: RunHandle, config_bytes: bytes) -> PreparedRun:
        """Reserve and durably prepare one run without spawning a process.

        :param RunHandle handle: Launching-state handle to prepare.
        :param bytes config_bytes: Exact verified configuration bytes for the runner.
        :return PreparedRun: Owned preparation whose lease must cross ``Popen``.
        :raises ValueError: If ``handle`` is not a pre-spawn handle.
        """
        import fcntl

        if handle.launch_state != "launching":
            raise ValueError("a launch preparation requires a launching-state handle")
        config_text = config_bytes.decode("utf-8")
        lease_path = self.launch_lease_path(handle.run_id)
        snapshot_path = self.config_snapshot_path(handle.run_id)
        created: list[Path] = []
        lease: IO[str] | None = None
        try:
            private_atomic_create_text(lease_path, "")
            created.append(lease_path)
            lease = open_lock_file(lease_path)
            fcntl.flock(lease, fcntl.LOCK_EX)
            private_atomic_create_text(snapshot_path, config_text)
            created.append(snapshot_path)
            self.create(handle)
            created.append(self._runs_dir / f"{handle.run_id}.json")
            return PreparedRun(handle=handle, lease=lease)
        except BaseException:
            if lease is not None:
                lease.close()
            cleanup_failed = False
            for path in reversed([path for path in created if path != lease_path]):
                try:
                    unlink_durably(path)
                except OSError:
                    cleanup_failed = True
                    log.exception("failed to roll back pre-spawn artifact %s", path)
            unpublished_survivor = any(
                entry_exists(path)
                for path in (snapshot_path, self._runs_dir / f"{handle.run_id}.json")
            )
            if lease_path in created and not cleanup_failed and not unpublished_survivor:
                try:
                    unlink_durably(lease_path)
                except OSError:
                    log.exception("failed to roll back pre-spawn artifact %s", lease_path)
            raise

    def finish_launch_preparation(self, preparation: PreparedRun) -> None:
        """Release this server's copy of a preparation's lease, and the lease once the run ended.

        :param PreparedRun preparation: Preparation returned by :meth:`prepare_launch`.
        """
        try:
            preparation.close()
        except OSError:
            log.warning(
                "could not close completed launch lease for run %s",
                preparation.handle.run_id,
                exc_info=True,
            )
        handle = self.get(preparation.handle.run_id) or preparation.handle
        # A spawned runner holds the lease until it exits, and a preparation without terminal
        # bookkeeping keeps it for orphan recovery.
        self.remove_settled_lease(handle)

    def remove_settled_lease(self, handle: RunHandle) -> None:
        """Remove a run's lease once its final terminal status makes liveness irrelevant.

        Readers consult the lease only while a run has no status or a pending one.

        :param RunHandle handle: Run whose lease may be removed.
        """
        status = self._read_status(handle)
        if status is not None and status.get("result_snapshot_state") != "pending":
            self.remove_launch_lease(handle.run_id)

    def remove_launch_lease(self, run_id: str) -> None:
        """Best-effort remove a run's lease file; a holder keeps its lock on the unlinked file.

        :param str run_id: Run whose lease no reader needs any more.
        """
        try:
            unlink_durably(self.launch_lease_path(run_id))
        except OSError:
            log.warning(
                "could not remove completed launch lease for run %s",
                run_id,
                exc_info=True,
            )

    def create(self, handle: RunHandle) -> None:
        """Atomically claim and strictly persist a new run identity.

        :param RunHandle handle: Complete handle to publish without replacement.
        """
        target = self._runs_dir / f"{handle.run_id}.json"
        private_atomic_create_text(target, json_text(asdict(handle), indent=2, sort_keys=False))

    def update(self, handle: RunHandle) -> None:
        """Replace a launching handle with its runner's spawned identity.

        Only the runner calls this, while it holds the launch lease, so nothing else can
        change or remove the handle under it.

        :param RunHandle handle: The spawned identity of an already-created run.
        """
        target = self._runs_dir / f"{handle.run_id}.json"
        private_atomic_write_text(target, json_text(asdict(handle), indent=2, sort_keys=False))

    def get(self, run_id: str) -> RunHandle | None:
        """Load a run handle, returning ``None`` for missing, unreadable or path-unsafe IDs.

        :param str run_id: Agent-supplied run id to look up.
        :return RunHandle | None: Persisted handle when present and well-shaped, otherwise ``None``.
        """
        if not _is_run_id(run_id):
            return None
        path = self._runs_dir / f"{run_id}.json"
        if not path.is_file():
            return None
        return self._load_handle(path, expected_run_id=run_id)

    def has_run_records(self, run_id: str) -> bool:
        """Distinguish an absent run id from one with unreadable or orphaned evidence.

        :param str run_id: Looked-up run id with no readable handle.
        :return bool: Whether a handle entry or sibling launch evidence exists.
        """
        if not _is_run_id(run_id):
            return False
        paths = (
            self._runs_dir / f"{run_id}.json",
            *(self._logs_dir / f"{run_id}{suffix}" for suffix in _RUN_EVIDENCE_SUFFIXES),
        )
        return any(entry_exists(path) for path in paths)

    def launch_inventory(self) -> tuple[list[RunHandle], set[UnreadableRecord]]:
        """Load every readable handle and name the records no handle accounts for.

        A launch holds :meth:`launch_lock` across this scan and its spawn.

        :return tuple[list[RunHandle], set[UnreadableRecord]]: Readable handles, and the
            malformed handles and orphaned log evidence.
        """
        handles: list[RunHandle] = []
        unreadable: set[UnreadableRecord] = set()
        for path in self._runs_dir.glob("*.json"):
            handle = self._load_handle(path, expected_run_id=path.stem)
            if handle is not None:
                handles.append(handle)
            elif _is_run_id(path.stem):
                unreadable.add(UnreadableRecord(path.stem, path.stem))
            else:
                unreadable.add(UnreadableRecord(None, f"runs/{path.name}"))
        readable_ids = {handle.run_id for handle in handles}
        for path in self._logs_dir.iterdir():
            for suffix in _RUN_EVIDENCE_SUFFIXES:
                if not path.name.endswith(suffix):
                    continue
                run_id = path.name[: -len(suffix)]
                if _is_run_id(run_id) and run_id not in readable_ids:
                    unreadable.add(UnreadableRecord(run_id, run_id))
                break
        return handles, unreadable

    def is_pre_spawn_orphan(self, run_id: str) -> bool:
        """Return whether a free inherited lease proves this preparation abandoned.

        The runner holds the lease until it exits, and records its spawned identity first
        thing, so a free lease beside a still-launching handle means no runner lives.

        :param str run_id: Candidate orphan run identity.
        :return bool: Whether the preparation is safe to remove automatically.
        """
        lease = self.claim_pre_spawn_orphan(run_id)
        if lease is None:
            return False
        lease.close()
        return True

    def claim_pre_spawn_orphan(self, run_id: str) -> IO[str] | None:
        """Lock and revalidate one transactional pre-spawn preparation.

        The held lease is the proof :meth:`clear_pre_spawn_orphan` takes.

        :param str run_id: Candidate prepared run identity.
        :return IO[str] | None: Held lease when the preparation is abandoned.
        """
        if not _is_run_id(run_id):
            return None
        lease_path = self.launch_lease_path(run_id)
        if not lease_path.is_file():
            return None
        lease = try_lock_file(lease_path)
        if lease is None:
            return None
        handle_path = self._runs_dir / f"{run_id}.json"
        handle = self.get(run_id)
        terminal_evidence = (
            self.status_path(run_id),
            self.cleanup_uncertain_path(run_id),
            self.cleanup_recovery_path(run_id),
        )
        invalid = any(entry_exists(path) for path in terminal_evidence)
        if entry_exists(handle_path):
            invalid = invalid or handle is None or handle.launch_state != "launching"
        elif entry_exists(self.log_path(run_id)):
            # A log without its handle prevents a stale lease from proving abandonment.
            invalid = True
        if invalid:
            lease.close()
            return None
        return lease

    def clear_pre_spawn_orphan(self, run_id: str, lease: IO[str]) -> Path | None:
        """Preserve any runner log, remove an abandoned preparation durably and release its lease.

        :param str run_id: Run id of the abandoned launch preparation.
        :param IO[str] lease: Its lease, as :meth:`claim_pre_spawn_orphan` returned it.
        :return Path | None: Preserved runner log path, or None when no log existed.
        """
        try:
            with self.transition_lock(run_id):
                orphan_log = self.orphan_log(run_id)
                if orphan_log is not None:
                    log_path, archive = orphan_log
                    # Archive diagnostics durably before removing the reservation.
                    log_path.rename(archive)
                    fsync_directory(self._logs_dir)
                paths = (
                    self._runs_dir / f"{run_id}.json",
                    self._logs_dir / f"{run_id}.transition.lock",
                    self.config_snapshot_path(run_id),
                    self.launch_lease_path(run_id),
                )
                for path in paths:
                    unlink_durably(path)
        finally:
            lease.close()
        return None if orphan_log is None else orphan_log[1]

    def orphan_log(self, run_id: str) -> tuple[Path, Path] | None:
        """Return an abandoned preparation's runner log and the path it is archived at.

        :param str run_id: Run id of the abandoned launch preparation.
        :return tuple[Path, Path] | None: The log and its archive path, or ``None`` when the
            runner left no log.
        """
        log_path = self.log_path(run_id)
        return (
            (log_path, log_path.with_suffix(".log.recovered")) if entry_exists(log_path) else None
        )

    def _load_handle(self, path: Path, *, expected_run_id: str) -> RunHandle | None:
        """Load and normalize one run handle, returning ``None`` when malformed.

        :param Path path: Persisted run-handle JSON path to read.
        :param str expected_run_id: Run id implied by the filename.
        :return RunHandle | None: Normalized handle, or ``None`` when validation fails.
        """
        if not _is_run_id(expected_run_id) or (payload := _read_json_object(path)) is None:
            return None
        try:
            handle = _RUN_HANDLE_ADAPTER.validate_python(payload)
        except ValidationError:
            return None
        if handle.run_id != expected_run_id or not SAFE_NAME_PATTERN.fullmatch(
            handle.experiment_id
        ):
            return None
        if (
            not is_sha256_hex(handle.config_sha256)
            or "\0" in handle.config_path
            or not Path(handle.config_path).is_absolute()
            or parse_utc_iso(handle.started_at) is None
        ):
            return None
        visible = handle.visible_params_at_launch
        if isinstance(visible, list) and (
            len(visible) != len(set(visible))
            or any(not key or key != key.strip() for key in visible)
        ):
            return None
        identity = asdict(handle.process_identity)
        if _recorded_process_identity(identity) is None:
            return None
        # A launching handle has no process identity yet; a spawned one has all of it.
        present = sum(value is not None for value in identity.values())
        if present != (0 if handle.launch_state == "launching" else len(identity)):
            return None
        return handle

    def observe(self, handle: RunHandle, *, view: RunnerView | None = None) -> RunObservation:
        """Read and classify one run without mutating its persisted evidence.

        A dead or unverifiable runner without terminal evidence stays running until recovery
        reconciles its cleanup: its trials may still run after its locks are gone, so it keeps
        blocking a launch of its experiment. Another experiment waits only for its trainers,
        which hold its sweep marker.

        :param RunHandle handle: Run whose state and recovery facts are needed.
        :param RunnerView | None view: Runner visibility already derived for this decision.
        :return RunObservation: State, recovery requirements, the same terminal
            status, and whether a live runner may still write it.
        """
        if view is None:
            view = self.runner_view(handle)
        if handle.pid is not None and view.visibility == "observable":
            reap_child(handle.pid)
        status = self._read_status(handle)
        gone = view.visibility == "gone"
        runner_alive = False
        if status is None or status.get("result_snapshot_state") == "pending":
            runner_alive = (
                handle.launch_state == "spawned"
                and not gone
                and self.runner_may_be_alive(handle, view=view)
            )
            if not runner_alive:
                # The runner may finish its terminal write while the probe observes its exit.
                latest_status = self._read_status(handle)
                if latest_status is not None:
                    status = latest_status
        cleanup_confirmed = None if status is None else status["cleanup_confirmed"]
        marker_reserves = (
            cleanup_confirmed is not True
            and not (gone and cleanup_confirmed is not False)
            and self.cleanup_uncertain(handle)
        )
        needs_recovery_evidence = cleanup_confirmed is False or (
            status is None and handle.launch_state == "spawned" and not runner_alive and not gone
        )
        cleanup_recovered = needs_recovery_evidence and self.cleanup_recovery(handle) is not None
        terminal_cleanup_uncertain = cleanup_confirmed is False and not cleanup_recovered
        cleanup_recovery = marker_reserves or terminal_cleanup_uncertain
        snapshot_recovery = (
            status is not None
            and status.get("result_snapshot_state") == "pending"
            and not runner_alive
        )
        launch_outcome_unknown = handle.launch_state == "launching" and status is None
        dead_without_status = (
            handle.launch_state == "spawned"
            and status is None
            and view.visibility in {"observable", "absent"}
            and not runner_alive
        )
        if cleanup_recovery and not gone:
            state: RunState = "running"
        elif status is not None:
            if status.get("result_snapshot_state") == "pending":
                state = "running"
            elif status["returncode"] == 0:
                state = "succeeded"
            elif status.get("error_class") == "cancelled":
                # The runner records every shutdown signal it honours this way, with
                # returncode 128 plus the signal; nothing else writes "cancelled".
                state = "cancelled"
            else:
                state = "failed"
        elif launch_outcome_unknown or runner_alive:
            state = "running"
        else:
            state = "failed" if gone or cleanup_recovered else "running"
        return RunObservation(
            state,
            launch_outcome_unknown or dead_without_status or cleanup_recovery or snapshot_recovery,
            cleanup_recovery,
            snapshot_recovery,
            status,
            runner_alive,
        )

    def recorded_terminal_status(self, handle: RunHandle) -> dict[str, object] | None:
        """Return the runner-written terminal status payload, if readable.

        :param RunHandle handle: Run handle whose terminal status should be returned.
        :return dict[str, object] | None: Decoded status payload, or ``None`` when absent or malformed.
        """
        status = self._read_status(handle)
        return None if status is None else dict(status)

    def mark_cleanup_uncertain(
        self, handle: RunHandle, *, failure: Mapping[str, object] | None = None
    ) -> None:
        """Persist unconfirmed process-group cleanup, so the run keeps blocking launches until it is settled.

        :param RunHandle handle: Run handle whose cleanup is uncertain.
        :param Mapping[str, object] | None failure: Operator failure retained for readers that cannot inspect the runner.
        """
        marker = (
            self._read_cleanup_marker(handle)
            if handle.launch_state == "launching" or failure is None
            else None
        )
        identity = (
            marker[0]
            if marker is not None and handle.launch_state == "launching"
            else handle.process_identity
        )
        payload = {
            "schema_version": CLEANUP_UNCERTAINTY_SCHEMA_VERSION,
            "run_id": handle.run_id,
            "config_sha256": handle.config_sha256,
            **asdict(identity),
            "cleanup_confirmed": False,
            "failure": dict(failure) if failure is not None else marker[1] if marker else None,
        }
        private_atomic_write_text(
            self.cleanup_uncertain_path(handle.run_id),
            json_text(payload, indent=2, sort_keys=False),
        )

    def cleanup_failure(self, handle: RunHandle) -> object:
        """Read the failure attached to this run's valid cleanup marker.

        :param RunHandle handle: Run whose cleanup failure should be read.
        :return object: Recorded failure for validation by the tool layer, or None.
        """
        marker = self._read_cleanup_marker(handle)
        return None if marker is None else marker[1]

    def clear_cleanup_uncertain(self, handle: RunHandle) -> None:
        """Clear a previously persisted cleanup uncertainty marker.

        :param RunHandle handle: Run handle whose process group is now confirmed gone.
        """
        unlink_durably(self.cleanup_uncertain_path(handle.run_id))

    def cleanup_uncertain(self, handle: RunHandle) -> bool:
        """Return whether a valid cleanup uncertainty marker exists for ``handle``.

        :param RunHandle handle: Run handle whose cleanup marker should be checked.
        :return bool: Whether a valid cleanup uncertainty marker exists.
        """
        return self._read_cleanup_marker(handle) is not None

    def cleanup_identity(self, handle: RunHandle) -> ProcessIdentity:
        """Return the runner identity: a pre-spawn handle's cleanup marker's, else the handle's.

        :param RunHandle handle: Run handle whose runner identity is needed.
        :return ProcessIdentity: The marker's identity for a launching handle with a valid
            marker, otherwise the handle's.
        """
        if handle.launch_state == "launching":
            marker = self._read_cleanup_marker(handle)
            if marker is not None:
                return marker[0]
        return handle.process_identity

    def runner_view(self, handle: RunHandle) -> RunnerView:
        """Classify the strongest runner identity in this boot and PID namespace.

        ``gone`` proves its boot ended, including descendants. For a runner in another
        namespace, ``unobservable`` (alive) and ``absent`` (exited) come from its lease and
        forbid local probes or signals; ``absent`` says nothing of its trials.

        :param RunHandle handle: Run handle whose recorded boot and namespace are checked.
        :return RunnerView: ``gone``, ``absent``, ``unobservable`` or ``observable``.
        """
        identity = self.cleanup_identity(handle)
        if identity_from_earlier_boot(identity.boot_id, read_boot_id()):
            return RunnerView("gone")
        namespace = identity.pid_namespace
        # Validation records a namespace with every PID, so only a run that
        # never had a runner identity lacks both.
        if identity.pid is None or namespace is None or same_pid_namespace(namespace):
            return RunnerView("observable")
        return RunnerView("unobservable" if self.launch_lease_held(handle.run_id) else "absent")

    def launch_lease_held(self, run_id: str) -> bool | None:
        """Check whether the server or its runner holds the launch lease, without waiting.

        The launcher takes the exclusive lock before writing the handle and the runner
        inherits it. Shared probes create nothing and do not conflict with each other.
        A launch's momentary orphan claim reads as held.

        :param str run_id: Run whose lease is probed.
        :return bool | None: Whether the lease is held, or None if missing or unreadable.
        """
        try:
            with self.launch_lease_path(run_id).open(encoding="utf-8") as lease:
                return not try_flock(lease, shared=True)
        except OSError:
            return None

    def latest_run_for(self, experiment_id: str, artifact_root: str | None) -> RunHandle | None:
        """Return the newest persisted handle for an experiment deterministically.

        The result is computed from validated durable launch timestamps, with
        ``run_id`` as a stable tie-breaker.

        :param str experiment_id: Catalog id whose latest run should be found.
        :param str | None artifact_root: Resolved catalog root, or None for an unloadable entry.
        :return RunHandle | None: Newest persisted handle, or ``None`` when the
            experiment has no recorded MCP runs.
        """
        return max(
            (
                handle
                for handle in self.launch_inventory()[0]
                if handle.experiment_id == experiment_id
                and (artifact_root is None or handle_in_tree(handle, artifact_root))
            ),
            key=lambda handle: (datetime.fromisoformat(handle.started_at), handle.run_id),
            default=None,
        )

    def cleanup_recovered_attempt_evidence(
        self, handle: RunHandle, status: TerminalStatus | None
    ) -> tuple[set[str], dict[str, tuple[str, int, str]]]:
        """Return recovered attempt IDs and locations from one evidence snapshot.

        Runner status contributes attempt IDs only when its generation map binds
        them to this run. Operator evidence contributes IDs and authorizes only
        the locations whose IDs appear in that same recovery record.

        :param RunHandle handle: Run whose cleanup recovery evidence should be read.
        :param TerminalStatus | None status: The run's terminal status, as just observed.
        :return tuple: Reaped attempt identities and operator-authorized locations.
        """
        attempt_ids: set[str] = set()
        if status is not None:
            generations = status.get("recovered_attempt_generations")
            recovered_ids = status.get("recovered_attempt_ids")
            if generations is not None and recovered_ids is not None:
                attempt_ids.update(
                    attempt_id
                    for attempt_id in recovered_ids
                    if generations.get(attempt_id) == handle.run_id
                )
        payload = self.cleanup_recovery(handle)
        if payload is None:
            return attempt_ids, {}
        authorized = set(payload["reaped_attempt_ids"])
        locations = payload["reaped_attempt_locations"]
        attempt_ids.update(authorized)
        return attempt_ids, {
            attempt_id: (raw["phase"], raw["trial_number"], raw["generation_id"])
            for attempt_id, raw in locations.items()
            if attempt_id in authorized
        }

    def runner_may_be_alive(self, handle: RunHandle, *, view: RunnerView | None = None) -> bool:
        """Return whether a spawned handle may still identify a live runner.

        :param RunHandle handle: Persisted runner identity.
        :param RunnerView | None view: The caller's derivation of the runner,
            or ``None`` to derive it here.
        :return bool: True when PID and starttime still identify a process that has
            not exited, by :func:`phasesweep.runtime.supervisor.has_exited`, in the boot
            and PID namespace the handle was written under, or when a runner in another
            PID namespace still holds its lease. False when it is gone, its lease is free
            or missing, or it observably exited.
        """
        if handle.launch_state != "spawned" or handle.pid is None or handle.pid_starttime is None:
            return False
        if view is None:
            view = self.runner_view(handle)
        if view.visibility != "observable":
            return view.visibility == "unobservable"
        return is_same_live_process(handle.pid, handle.pid_starttime)

    def _read_status(self, handle: RunHandle) -> TerminalStatus | None:
        """Read the runner-written terminal status payload.

        :param RunHandle handle: Run handle whose status file should be read.
        :return TerminalStatus | None: Validated JSON fields, or ``None`` when absent or malformed.
        """
        payload = _read_json_object(self.status_path(handle.run_id))
        return payload if payload is not None and _valid_terminal_status(payload, handle) else None

    def cleanup_recovery(self, handle: RunHandle) -> CleanupRecovery | None:
        """Read operator cleanup evidence bound to this run and its config digest.

        :param RunHandle handle: Run whose recovery evidence is read.
        :return CleanupRecovery | None: The validated record, or ``None`` when absent or invalid.
        """
        payload = _read_json_object(self.cleanup_recovery_path(handle.run_id))
        if payload is None or (payload.get("run_id"), payload.get("config_sha256")) != (
            handle.run_id,
            handle.config_sha256,
        ):
            return None
        try:
            return _CLEANUP_RECOVERY_ADAPTER.validate_python(payload, strict=True)
        except ValidationError:
            return None

    def _read_cleanup_marker(self, handle: RunHandle) -> tuple[ProcessIdentity, object] | None:
        """Read this run's cleanup uncertainty marker.

        :param RunHandle handle: Run whose marker is read.
        :return tuple[ProcessIdentity, object] | None: The marker's runner identity and recorded
            failure, or ``None`` when absent or invalid.
        """
        try:
            payload = versioned_object(
                _read_json_object(self.cleanup_uncertain_path(handle.run_id)),
                record="cleanup marker",
                version=CLEANUP_UNCERTAINTY_SCHEMA_VERSION,
            )
        except ValueError:
            return None
        if payload.get("cleanup_confirmed") is not False or (
            payload.get("run_id"),
            payload.get("config_sha256"),
        ) != (handle.run_id, handle.config_sha256):
            return None
        identity = _recorded_process_identity(payload)
        if identity is None:
            return None
        # A PID means nothing without the namespace that numbers it.
        if (identity.pid is None) != (identity.pid_namespace is None):
            return None
        if identity.pid is None:
            if identity.pgid is not None or identity.pid_starttime is not None:
                return None
        elif identity.pgid is None:
            return None
        if handle.launch_state == "spawned":
            durable_identity = asdict(handle.process_identity)
            if any(
                value is not None and value != durable_identity[name]
                for name, value in asdict(identity).items()
            ):
                return None
        return identity, payload.get("failure")


def _valid_terminal_status(
    payload: dict[str, object], handle: RunHandle
) -> TypeGuard[TerminalStatus]:
    """Validate the terminal fields of a status that names this run.

    :param dict[str, object] payload: Decoded terminal JSON, including unrelated extra fields.
    :param RunHandle handle: Run identity that the terminal record must name.
    :return bool: Whether the record names the run and its terminal fields have their types.
    """
    if payload.get("run_id") != handle.run_id:
        return False
    try:
        _TERMINAL_STATUS_ADAPTER.validate_python(payload, strict=True)
    except ValidationError:
        return False
    return True


def _recorded_process_identity(payload: Mapping[str, object]) -> ProcessIdentity | None:
    """Read the process-identity fields a run handle or cleanup marker records.

    Each field may be absent; which combinations a record allows is its caller's rule.

    :param Mapping[str, object] payload: Decoded run handle or cleanup marker JSON.
    :return ProcessIdentity | None: The recorded identity, or ``None`` if any field is malformed.
    """
    pid, pgid = payload.get("pid"), payload.get("pgid")
    pid_starttime, boot_id = payload.get("pid_starttime"), payload.get("boot_id")
    pid_namespace = payload.get("pid_namespace")
    if not (
        _valid_positive_optional_int(pid)
        and _valid_positive_optional_int(pgid)
        and _valid_positive_optional_int(pid_starttime)
        and _valid_optional_boot_id(boot_id)
        and (pid_namespace is None or is_pid_namespace(pid_namespace))
    ):
        return None
    return ProcessIdentity(
        pid=pid,
        pgid=pgid,
        pid_starttime=pid_starttime,
        boot_id=boot_id,
        pid_namespace=pid_namespace,
    )


def _valid_positive_optional_int(value: object) -> TypeGuard[int | None]:
    """Accept None or a positive integer, excluding booleans.

    :param object value: Candidate optional integer.
    :return TypeGuard[int | None]: Whether the value is None or a positive built-in integer.
    """
    return value is None or (type(value) is int and value > 0)


def _valid_optional_boot_id(value: object) -> TypeGuard[str | None]:
    """Accept None or canonical lowercase boot UUID text.

    :param object value: Candidate optional boot identifier.
    :return TypeGuard[str | None]: Whether the value is None or canonical UUID text.
    """
    if value is None:
        return True
    if type(value) is not str:
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False
