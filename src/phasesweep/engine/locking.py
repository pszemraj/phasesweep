"""Cross-process locking for experiments."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import secrets
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from phasesweep.config.io import ConfigError
from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import (
    _check_artifact_root_binding,
    absent_tree_journal,
    refuse_copy_sharing_original,
    study_started,
)
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    ConcurrentSweepError,
    ExperimentLockBusyError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import ensure_ledger_directory, refuse_missing_tree
from phasesweep.engine.paths import _artifact_root_identity, _experiment_dir
from phasesweep.errors import (
    FRESH_STUDY,
    OperatorAction,
    PhaseSweepError,
    operator_step,
    with_fix,
)
from phasesweep.runtime.files import (
    PlatformCapabilityError,
    UnsafeLockPathError,
    broken_symlink_detail,
    create_artifact_dir,
    file_url_path,
    journal_file_path,
    lock_dir,
    require_writable_lock_dir,
    try_flock,
    try_lock_file,
    unlock_file,
)
from phasesweep.runtime.json import (
    JsonValue,
    canonical_json_sha256,
    json_text,
    strict_json_loads,
)

log = logging.getLogger("phasesweep.engine.locking")

#: How long a run-style acquisition keeps retrying a held experiment lock before it
#: refuses as busy. ``flock`` cannot test a lock without taking it, so a ``status``
#: read (:func:`experiment_is_busy`) holds the lock for the microseconds its probe
#: takes; this bound outlasts such a probe many times over, while a real holder is
#: still refused after a wait nobody notices.
_PROBE_OUTLAST_SECONDS = 0.1

#: The experiment lock inside its artifact root. A phase name cannot start with a dot, so the
#: name never meets a phase directory, and ownership checks ignore entries they do not name.
EXPERIMENT_LOCK_FILENAME = ".phasesweep.lock"


def _journal_lock_path(experiment: Experiment, journal: Path) -> Path:
    """Name the lock beside a journal that guards this experiment's studies in it.

    Experiments with different names keep different studies in one journal, so each has its
    own lock there. The lock's directory identifies the journal's, so the digest covers only
    the journal's file name, which tells journals in one directory apart and keeps the name
    within 255 bytes for the longest experiment name. The name is case-folded: a
    case-insensitive filesystem, the macOS default, reaches one journal through spellings that
    differ in case, and they must reach one lock.

    :param Experiment experiment: Experiment whose studies the lock guards.
    :param Path journal: The journal, as :func:`journal_file_path` resolves it.
    :return Path: ``.phasesweep-<experiment>-<digest>.lock`` beside the journal.
    """
    name = experiment.experiment
    digest = canonical_json_sha256({"journal": journal.name.casefold(), "experiment": name})[:22]
    return journal.parent / f".phasesweep-{name}-{digest}.lock"


def _run_lock_paths(experiment: Experiment, *, root_only: bool = False) -> list[Path]:
    """Return the experiment's lock in its artifact root and, with a journal, its lock beside the journal.

    The locks live with the state they guard, so every process that addresses that state meets
    them, whatever its ``PHASESWEEP_LOCK_DIR``. The journal's lock is taken wherever the journal
    sits, the artifact root included: a second configuration that names the same journal from
    another artifact root shares no root lock with this one, and the journal's is then the lock
    the two have in common.

    :param Experiment experiment: Experiment whose locks are named.
    :param bool root_only: Omit the journal lock when identifying the active root, defaults to False.
    :return list[Path]: The lock files, sorted by path.
    """
    # Single-node assumption: a flock beside the state excludes only processes on this kernel;
    # a second host mounting the same tree is not excluded. See "Single-node assumptions" in
    # docs/development.md.
    root = Path(_artifact_root_identity(experiment))
    paths = [root / EXPERIMENT_LOCK_FILENAME]
    storage = None if root_only else experiment.resolved_storage
    if storage is not None:
        paths.append(_journal_lock_path(experiment, journal_file_path(storage)))
    return sorted(paths, key=str)


#: What :func:`experiment_is_busy` raises when the probe cannot run, which a reader that
#: can go on without the answer catches.
BUSY_PROBE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    UnsafeLockPathError,
    PlatformCapabilityError,
)
#: How a preview reports a lock probe that could not run, the lock directory's refusal after it.
BUSY_PROBE_FAILED = "could not check whether the experiment is active: %s"


def experiment_is_busy(experiment: Experiment, *, root_only: bool = False) -> bool:
    """Probe an experiment's existing locks with a shared lock, creating nothing.

    A missing lock file or experiment directory means nothing holds the lock.

    :param Experiment experiment: Experiment whose locks are probed.
    :param bool root_only: Identify activity under this root alone, ignoring conflicts
        with other roots using the same journal, defaults to False.
    :raises OSError: A lock file cannot be read.
    :return bool: Whether a probed lock is held exclusively.
    """
    return any(_lock_held(path) for path in _run_lock_paths(experiment, root_only=root_only))


def experiment_lock_held(root: Path) -> bool:
    """Probe the experiment lock in an artifact root with a shared lock, creating nothing.

    :param Path root: The artifact root, which need not exist.
    :raises OSError: The lock file cannot be read.
    :return bool: Whether a process holds the lock exclusively.
    """
    return _lock_held(root / EXPERIMENT_LOCK_FILENAME)


def _lock_held(path: Path) -> bool:
    """Probe one lock file with a shared lock; a missing file or directory means nothing holds it.

    :param Path path: The lock file, opened for reading only.
    :raises OSError: The lock file cannot be read.
    :return bool: Whether a process holds the lock exclusively.
    """
    try:
        with path.open() as handle:
            return not try_flock(handle, shared=True)
    except (FileNotFoundError, NotADirectoryError):
        return False


def probe_launch_locks(experiment: Experiment) -> bool:
    """Probe an experiment's locks as a launch would need them, creating nothing.

    Unlike :func:`experiment_is_busy`, which serves reads, this also refuses a lock directory
    the launch could not take its sweep marker or GPU leases in.

    :param Experiment experiment: Experiment whose locks are probed.
    :raises UnsafeLockPathError: The lock directory is unusable or not writable by this user.
    :raises OSError: A lock file cannot be read.
    :return bool: Whether another process holds either lock.
    """
    require_writable_lock_dir()
    return experiment_is_busy(experiment)


def unreachable_launch_path(experiment: Experiment) -> PhaseSweepError | None:
    """Name, creating nothing, a configured artifact or journal path that cannot be reached.

    Each configured path is checked in full before it is resolved: resolved through a dangling
    link, as on a drive that is not mounted, it names the link's missing target, where creating
    it would make an empty tree or journal directory and reading it finds nothing. The journal
    file is part of its path. A started tree's journal that is simply gone
    (:func:`absent_tree_journal`), as when its path lies on such a drive with no link on it, is
    refused the same way: read, it holds no trials, and a run would create its directory there.

    :param Experiment experiment: Experiment whose configured paths are checked.
    :return PhaseSweepError | None: The refusal naming the link and its target, or the missing
        journal and the step to restore it, or ``None``.
    """
    path = Path(experiment.workdir).expanduser().absolute() / experiment.experiment
    detail = broken_symlink_detail(Path(path.anchor), path.relative_to(path.anchor))
    if detail is not None:
        return ArtifactRootConflictError(
            f"Cannot use artifact root: {detail}.", action=OperatorAction.RESTORE_TREE
        )
    if experiment.storage not in (None, "auto"):
        ledger = Path(file_url_path(experiment.storage)).expanduser().absolute()
        detail = broken_symlink_detail(
            Path(ledger.anchor), ledger.relative_to(ledger.anchor), require_file=True
        )
        if detail is not None:
            return PhaseSweepError(
                f"Cannot use storage ledger: {detail}.", action=OperatorAction.RESTORE_TREE
            )
    journal = absent_tree_journal(experiment)
    if journal is not None:
        # A `storage:` path that names the journal outright still names the old place after
        # the project moved with its journal; one inside the tree under `auto` moves with it.
        moved = (
            ""
            if experiment.storage == "auto"
            else " if the journal moved with the project, set `storage:` to its new path;"
        )
        return PhaseSweepError(
            f"Cannot use storage ledger: artifact root {_artifact_root_identity(experiment)} "
            f"was started with {journal}, which is missing.",
            action=OperatorAction.RESTORE_LEDGER,
            remediation=f"Mount or restore what holds {journal}, then retry;{moved} if it was "
            f"deleted, {FRESH_STUDY}.",
        )
    return None


def unwritable_launch_directory(
    experiment: Experiment, *, check_access: bool = True
) -> PhaseSweepError | None:
    """Name, creating nothing, the refusal a launch meets where it creates its experiment locks.

    A path that cannot be reached is refused first (:func:`unreachable_launch_path`), since
    creating the workdir or an explicit journal's directory through a dangling link, or a
    started tree's missing journal directory, would silently create it on a different disk;
    then a directory this user cannot write (:func:`unwritable_lock_directory`).

    :param Experiment experiment: Experiment about to launch.
    :param bool check_access: Whether to predict permission failures for a read-only probe.
    :raises ConfigError: A file occupies a required directory path.
    :return PhaseSweepError | None: The refusal, or ``None`` when it can write both directories.
    """
    return unreachable_launch_path(experiment) or unwritable_lock_directory(
        experiment, check_access=check_access
    )


def unwritable_lock_directory(
    experiment: Experiment, *, check_access: bool = True
) -> PhaseSweepError | None:
    """Name, creating nothing, the artifact root or journal directory a launch cannot write.

    For a caller that has already found every configured path reachable
    (:func:`unreachable_launch_path`) and words the two refusals apart, as MCP ``launch_run``
    does; every other caller takes both through :func:`unwritable_launch_directory`.

    :param Experiment experiment: Experiment about to launch, its paths reachable.
    :param bool check_access: Whether to predict permission failures for a read-only probe.
    :raises ConfigError: A file occupies a required directory path.
    :return PhaseSweepError | None: The refusal, or ``None`` when it can write both directories.
    """
    root = Path(_artifact_root_identity(experiment))
    # The artifact root first, as the launch creates it first.
    directories = {path.parent for path in _run_lock_paths(experiment)}
    for directory in sorted(directories, key=lambda directory: directory != root):
        try:
            existing = next(parent for parent in (directory, *directory.parents) if parent.exists())
            is_file = existing.is_file()
        except PermissionError:
            if check_access:
                raise
            # The actual lock operation can diagnose inaccessible paths.
            continue
        if is_file:
            key = "workdir" if directory == root else "storage"
            raise ConfigError(
                f"Invalid `{key}`. `{existing}` is a file where a directory is required."
            )
        if not check_access or os.access(existing, os.W_OK | os.X_OK):
            continue
        name = "Artifact root" if directory == root else "Storage ledger directory"
        message = (
            f"{name} {directory} is not writable by this user."
            if existing == directory
            else f"{name} {directory} cannot be created: {existing} is not writable by this user."
        )
        error = ArtifactRootConflictError if directory == root else PhaseSweepError
        return error(message, action=OperatorAction.RESTORE_TREE)
    return None


def copy_refusal(experiment: Experiment) -> ArtifactRootConflictError | None:
    """Judge, writing nothing, whether a write is refused as a copy of a standing original.

    A binding a write would refuse is left to the ledger read, which refuses it with its own
    step; ``validate`` reads no binding.

    :param Experiment experiment: Experiment whose tree is judged.
    :raises UnsafeLockPathError: The lock directory holding the sweep markers is unusable.
    :return ArtifactRootConflictError | None: The refusal any write meets first
        (:func:`refuse_copy_sharing_original`), or ``None``.
    """
    try:
        recorded_root = _check_artifact_root_binding(experiment).recorded_root
    except PhaseSweepError:
        return None
    try:
        refuse_copy_sharing_original(experiment, recorded_root)
    except ArtifactRootConflictError as exc:
        return exc
    return None


def preview_busy(experiment: Experiment, *, counts: bool) -> bool | None:
    """Probe an experiment's locks and the sweep guard for a preview, warning instead of refusing.

    An unusable lock directory refuses every launch, so ``validate`` and a dry run both report it
    with the step the launch's own refusal would print; they report a launch that could not
    write its artifact root or journal directory, or that the sweep guard would refuse, the
    same way. A copy sharing what it writes or signals with its standing original is refused
    before its original's lock or sweep is probed, as the launch's lock refuses it: ``validate``
    warns of that refusal, and a dry run, which cannot count such a tree's trials, is refused.
    So is a dry run of a started tree whose journal cannot be reached
    (:func:`unreachable_launch_path`), whose trials would count as none.

    :param Experiment experiment: Experiment whose locks are probed.
    :param bool counts: Whether the caller prints trial counts after the warning, as a dry run
        does and ``validate`` does not.
    :raises ConfigError: A file occupies a required directory path.
    :raises ArtifactRootConflictError: With ``counts``, the tree is a copy refused from its
        binding (:func:`refuse_copy_sharing_original`), or access to it is denied.
    :raises PhaseSweepError: With ``counts``, a started tree's journal cannot be reached.
    :return bool | None: Whether another process holds either lock, ``None`` when the probe
        could not run.
    """
    unreachable = unreachable_launch_path(experiment)
    if counts and unreachable is not None and study_started(experiment):
        # ``status`` refuses the same tree (:func:`phasesweep.engine.read.require_study`).
        raise unreachable
    try:
        # A file in a directory's place is a config error even if another launch check fails.
        refusal = unwritable_launch_directory(experiment)
        # The launch's lock refuses such a copy first (:func:`_experiment_lock`), so a lock or a
        # sweep its original holds is not what the preview reports.
        copied = None if refusal is not None else copy_refusal(experiment)
        if copied is not None and counts:
            # The dry run's ledger read refuses it too; a warning would print the error twice.
            raise copied
        if copied is None and probe_launch_locks(experiment):
            log.warning(
                "another operation is active. Counts below assume a restart from this "
                "snapshot. In-flight trials can still finish without a rerun."
                if counts
                else "another operation is active. A run started now is refused until it ends."
            )
            return True
        refusal = refusal or copied or concurrent_sweep_refusal(experiment)
    except BUSY_PROBE_ERRORS as exc:
        step = operator_step(exc) if isinstance(exc, PhaseSweepError) else None
        log.warning("%s", with_fix(BUSY_PROBE_FAILED % exc, step))
        return None
    if refusal is not None:
        log.warning("%s", with_fix(f"a launch would be refused: {refusal}", operator_step(refusal)))
    return False


#: A sweep's marker in the lock directory, named after a token no other sweep shares.
_SWEEP_MARKER_PREFIX = "sweep-"
_SWEEP_MARKER_SUFFIX = ".lock"
_SWEEP_MARKER_TOKEN_BYTES = 8
#: The only names the guard probes or removes: another tool's ``sweep-*.lock`` in a shared
#: lock directory is not a sweep, and removing it would break that tool's locking.
_SWEEP_MARKER_NAME = re.compile(
    rf"{re.escape(_SWEEP_MARKER_PREFIX)}[0-9a-f]{{{2 * _SWEEP_MARKER_TOKEN_BYTES}}}"
    rf"{re.escape(_SWEEP_MARKER_SUFFIX)}"
)


@dataclass(frozen=True)
class RunningSweep:
    """A sweep whose marker another process holds."""

    #: The experiment the marker names.
    experiment: str
    #: The generation the sweep asked for, which an MCP run sets to its run id.
    generation_id: str | None
    #: The sweep's resolved artifact root, or ``None`` when the marker records none.
    artifact_root: str | None


def _read_marker(handle: IO[str]) -> RunningSweep:
    """Read what a held marker records, naming a marker that records nothing usable.

    :param IO[str] handle: The marker, open for reading.
    :return RunningSweep: The sweep it names.
    """
    record: JsonValue = None
    with contextlib.suppress(OSError, ValueError):
        record = strict_json_loads(handle.read())
    if isinstance(record, dict):
        experiment, generation = record.get("experiment"), record.get("generation_id")
        root = record.get("artifact_root")
        if isinstance(experiment, str):
            return RunningSweep(
                experiment,
                generation if isinstance(generation, str) else None,
                root if isinstance(root, str) else None,
            )
    return RunningSweep("<unnamed>", None, None)


def _probe_sweep_marker(path: Path, *, remove_stale: bool) -> RunningSweep | None:
    """Read a held marker, or optionally remove it once no sweep or guardian holds it.

    :param Path path: Marker to probe through a separate open file description.
    :param bool remove_stale: Whether to remove a marker whose exclusive lock has cleared.
    :return RunningSweep | None: The sweep holding the marker, if any.
    """
    try:
        handle = path.open(encoding="utf-8")
    except FileNotFoundError:
        return None
    with handle:
        if not try_flock(handle, shared=True):
            return _read_marker(handle)
        if remove_stale:
            path.unlink(missing_ok=True)
    return None


def _held_sweep_markers(*, own: Path | None, remove_stale: bool) -> Iterator[RunningSweep]:
    """Probe every sweep marker in the lock directory, creating nothing.

    Each marker is probed with a shared lock, which only its sweep's exclusive lock refuses,
    so two probers never take each other for a sweep.

    :param Path | None own: The caller's own marker, left out.
    :param bool remove_stale: Remove markers no sweep or guardian holds; reads leave them for
        the next sweep.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :raises OSError: The lock directory or a marker cannot be read.
    :return Iterator[RunningSweep]: The sweeps holding their markers, in marker-name order.
    """
    directory = lock_dir(create=False)
    for path in sorted(directory.glob(f"{_SWEEP_MARKER_PREFIX}*{_SWEEP_MARKER_SUFFIX}")):
        if path == own or not _SWEEP_MARKER_NAME.fullmatch(path.name):
            continue
        sweep = _probe_sweep_marker(path, remove_stale=remove_stale)
        if sweep is not None:
            yield sweep


def running_sweeps(
    launching: Experiment, *, own: Path | None = None, remove_stale: bool = False
) -> list[RunningSweep]:
    """List the held sweep markers a launch of ``launching`` competes with, creating nothing.

    A held marker of the launching experiment's own artifact root is left out. A live sweep
    there holds the experiment lock, which refuses the launch before the guard; with that lock
    free, the marker is held by the guardian of a trainer that outlived the run, and the
    launch's own recovery stops that trainer.

    :param Experiment launching: The experiment to launch.
    :param Path | None own: The caller's own marker, left out.
    :param bool remove_stale: Remove markers no sweep or guardian holds; reads leave them for
        the next sweep.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :raises OSError: The lock directory or a marker cannot be read.
    :return list[RunningSweep]: The running sweeps, in marker-name order.
    """
    root = _artifact_root_identity(launching)
    return [
        sweep
        for sweep in _held_sweep_markers(own=own, remove_stale=remove_stale)
        if sweep.artifact_root != root
    ]


def sweep_marker_held(root: str) -> bool:
    """Say whether a held sweep marker records an artifact root, creating nothing.

    A sweep's trainers hold its marker (:func:`held_sweep_marker_fds`), so this stays true
    while a trainer outlives the controller that released the experiment lock.

    :param str root: The resolved artifact root.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :raises OSError: The lock directory or a marker cannot be read.
    :return bool: Whether a process holds a marker recording that root.
    """
    return any(
        sweep.artifact_root == root for sweep in _held_sweep_markers(own=None, remove_stale=False)
    )


def concurrent_sweep_refusal(
    experiment: Experiment, *, own: Path | None = None, remove_stale: bool = False
) -> ConcurrentSweepError | None:
    """Decide whether the sweep guard refuses this experiment's launch now.

    :param Experiment experiment: The experiment to launch; only its own setting counts.
    :param Path | None own: The caller's own marker, left out.
    :param bool remove_stale: Remove markers no process holds.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :raises OSError: The lock directory or a marker cannot be read.
    :return ConcurrentSweepError | None: The refusal, or ``None`` when the launch may start.
    """
    if experiment.allow_concurrent_sweeps:
        return None
    sweeps = running_sweeps(experiment, own=own, remove_stale=remove_stale)
    if not sweeps:
        return None
    return ConcurrentSweepError.naming(tuple(dict.fromkeys(sweep.experiment for sweep in sweeps)))


#: The process's held markers by artifact root, whose experiment locks serialize ownership.
_held_marker_fds: dict[str, int] = {}


def held_sweep_marker_fds(experiment: Experiment) -> tuple[int, ...]:
    """Return the descriptor of this sweep's marker, if held by the controller.

    A trainer's guardian inherits its own sweep's marker with its GPU leases, so another
    sweep is still refused if this controller exits before the trainer ends.

    :param Experiment experiment: The sweep launching the trainer.
    :return tuple[int, ...]: The marker descriptor, empty outside that sweep.
    """
    fd = _held_marker_fds.get(_artifact_root_identity(experiment))
    return () if fd is None else (fd,)


@contextlib.contextmanager
def sweep_marker(experiment: Experiment, *, generation_id: str | None) -> Iterator[None]:
    """Hold this sweep's marker in the lock directory for its whole life, refused by the guard.

    The marker is complete and locked before its name enters the directory, so a prober never
    reads a half-written one or mistakes it for a stale one. It is taken before the other
    markers are probed, so two sweeps starting in the same instant may both refuse, and never
    both start.

    The sweep's trainers hold the marker too (:func:`held_sweep_marker_fds`), so it outlives a
    sweep that is killed while a trainer runs.

    :param Experiment experiment: The experiment the sweep runs.
    :param str | None generation_id: The generation the sweep asked for, if any.
    :raises ConcurrentSweepError: Another sweep holds its marker and the config does not opt in.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :return Iterator[None]: Context holding the marker.
    """
    # Single-node assumption: the guard sees only sweeps on this kernel that share this lock
    # directory. See "Single-node assumptions" in docs/development.md.
    directory = lock_dir()
    token = secrets.token_hex(_SWEEP_MARKER_TOKEN_BYTES)
    marker = directory / f"{_SWEEP_MARKER_PREFIX}{token}{_SWEEP_MARKER_SUFFIX}"
    staged = directory / f".{marker.name}.tmp"
    handle = try_lock_file(staged)
    if handle is None:
        raise UnsafeLockPathError(f"Sweep marker {staged} is held by another process.")
    try:
        root = _artifact_root_identity(experiment)
        handle.write(
            json_text(
                {
                    "experiment": experiment.experiment,
                    "generation_id": generation_id,
                    "artifact_root": root,
                }
            )
        )
        handle.flush()
        staged.rename(marker)
        refusal = concurrent_sweep_refusal(experiment, own=marker, remove_stale=True)
        if refusal is not None:
            raise refusal
        _held_marker_fds[root] = handle.fileno()
        try:
            yield
        finally:
            del _held_marker_fds[root]
    finally:
        # Close only our copy: LOCK_UN would release the guardian's lock too.
        with contextlib.suppress(OSError):
            handle.close()
        staged.unlink(missing_ok=True)
        _probe_sweep_marker(marker, remove_stale=True)


def _take_lock_file(path: Path, root: Path) -> IO[str] | None:
    """Open and try one experiment lock, naming the tree or ledger the OS refused.

    :param Path path: The lock file.
    :param Path root: The experiment's resolved artifact root.
    :raises ArtifactRootConflictError: The lock in the artifact root cannot be opened.
    :raises StudyStorageUnavailableError: The lock beside the journal cannot be opened.
    :return IO[str] | None: The held lock, or ``None`` while another process holds it.
    """
    try:
        return try_lock_file(path)
    except UnsafeLockPathError as exc:
        error = ArtifactRootConflictError if path.parent == root else StudyStorageUnavailableError
        raise error(
            f"{exc}.",
            action=OperatorAction.RESTORE_TREE if path.parent == root else None,
        ) from exc


@contextlib.contextmanager
def _experiment_lock(experiment: Experiment) -> Iterator[None]:
    """Hold an experiment's lock in its artifact root and, with a journal, its lock beside the journal.

    The artifact root and the journal's directory are created first, so the lock files have
    somewhere to live. Every command that writes takes this lock, so three refusals that hold
    whatever any lock holder does are made here first. Creating the configured paths through a
    dangling link, or a started tree's missing journal directory, would make an empty tree or
    journal directory under the mount point of a drive that is not mounted
    (:func:`unwritable_launch_directory`). A copy whose writes or signals would reach its
    standing original is refused from its own binding (:func:`refuse_copy_sharing_original`),
    before it waits on a journal lock its original's sweep holds or meets the sweep guard; the
    ledger read under the lock makes the same judgement again. A root holding no binding where
    the journal holds trials run in it lost
    its tree to a move, and creating it would leave an empty tree there that later commands
    take for the moved tree's original (:func:`refuse_missing_tree`). Only a root this call
    creates gets its ignore files here; an existing one gets them once the ledger claim finds
    it this experiment's. A root holding nothing but these files reads as never run.

    :param Experiment experiment: Experiment whose locks are taken.
    :raises ConfigError: A file occupies a required directory path.
    :raises ExperimentLockBusyError: Another process still holds a lock after a retry that
        outlasts a ``status`` probe.
    :raises ArtifactRootConflictError: A link on the artifact root's path dangles, the tree's
        binding is refused or marks a copy sharing what it writes or signals with its standing
        original, the tree is missing while its journal holds trials run in it, or the root or
        its lock cannot be created.
    :raises StudyStorageUnavailableError: The lock beside the journal cannot be opened.
    :raises PhaseSweepError: A link on the journal's path dangles, a started tree's journal is
        missing, or the journal's directory cannot be created.
    :return Iterator[None]: Context holding the locks.
    """
    refusal = unwritable_launch_directory(experiment, check_access=False)
    if refusal is not None:
        raise refusal
    recorded_root = _check_artifact_root_binding(experiment).recorded_root
    refuse_copy_sharing_original(experiment, recorded_root)
    if recorded_root is None:
        refuse_missing_tree(experiment)
    root = Path(_artifact_root_identity(experiment))
    paths = _run_lock_paths(experiment)
    try:
        create_artifact_dir(_experiment_dir(experiment))
    except OSError as exc:
        raise ArtifactRootConflictError(
            f"Cannot create artifact root {root}: {exc}.", action=OperatorAction.RESTORE_TREE
        ) from exc
    for path in paths:
        if path.parent != root:
            ensure_ledger_directory(path)
    handles: list[IO[str]] = []
    try:
        for path in paths:
            deadline = time.monotonic() + _PROBE_OUTLAST_SECONDS
            while (handle := _take_lock_file(path, root)) is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # The holder may run another config or an experiment name linked to
                    # the same directory, since the locks live with the state it uses.
                    raise ExperimentLockBusyError(
                        f"Another phasesweep process holds the lock experiment "
                        f"{experiment.experiment!r} needs (lock file: {path}).",
                        remediation=(
                            "Wait for the process that holds this experiment's lock to finish, "
                            "then retry."
                        ),
                    )
                time.sleep(min(0.002, remaining))
            handles.append(handle)
        yield
    finally:
        for handle in reversed(handles):
            unlock_file(handle)
