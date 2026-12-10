"""Cross-process locking for experiments."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import secrets
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    ConcurrentSweepError,
    ExperimentLockBusyError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import ensure_ledger_directory
from phasesweep.engine.paths import _artifact_root_identity, _experiment_dir
from phasesweep.errors import OperatorAction, PhaseSweepError, operator_step, with_fix
from phasesweep.evidence.models import compile_wandb_query
from phasesweep.runtime.files import (
    PlatformCapabilityError,
    UnsafeLockPathError,
    ensure_artifact_dir,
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
from phasesweep.runtime.remote_worker import WorkerPreparationError, worker_cache_directory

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


def _run_lock_paths(experiment: Experiment) -> list[Path]:
    """Return the experiment's lock in its artifact root and, with a journal, its lock beside the journal.

    The locks live with the state they guard, so every process that addresses that state meets
    them, whatever its ``PHASESWEEP_LOCK_DIR``. The journal's lock is taken wherever the journal
    sits, the artifact root included: a second configuration that names the same journal from
    another artifact root shares no root lock with this one, and the journal's is then the lock
    the two have in common.

    :param Experiment experiment: Experiment whose locks are named.
    :return list[Path]: The lock files, sorted by path.
    """
    # Single-node assumption: a flock beside the state excludes only processes on this kernel;
    # a second host mounting the same tree is not excluded. See "Single-node assumptions" in
    # docs/development.md.
    root = Path(_artifact_root_identity(experiment))
    paths = [root / EXPERIMENT_LOCK_FILENAME]
    storage = experiment.resolved_storage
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


def experiment_is_busy(experiment: Experiment) -> bool:
    """Probe an experiment's existing locks with a shared lock, creating nothing.

    A missing lock file or experiment directory means nothing holds the lock.

    :param Experiment experiment: Experiment whose locks are probed.
    :raises OSError: A lock file cannot be read.
    :return bool: Whether either lock is held exclusively.
    """
    for path in _run_lock_paths(experiment):
        try:
            with path.open() as handle:
                if not try_flock(handle, shared=True):
                    return True
        except (FileNotFoundError, NotADirectoryError):
            continue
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


def unwritable_launch_directory(experiment: Experiment) -> PhaseSweepError | None:
    """Name, creating nothing, an unwritable experiment lock or tracker cache directory.

    Each launch directory is judged by the nearest existing ancestor, as on a read-only mount
    or in a sandbox that cannot write there.

    :param Experiment experiment: Experiment about to launch.
    :return PhaseSweepError | None: The refusal the launch would raise, or ``None`` when it can
        write its launch directories.
    """
    root = Path(_artifact_root_identity(experiment))
    # The artifact root first, as the launch creates it first.
    lock_directories = sorted(
        {path.parent for path in _run_lock_paths(experiment)},
        key=lambda directory: directory != root,
    )
    directories = [(directory, False) for directory in lock_directories]
    if experiment.mlflow is not None:
        directories.append((worker_cache_directory("mlflow"), True))
    elif any(
        compile_wandb_query(experiment, phase.gates) is not None for phase in experiment.phases
    ):
        directories.append((worker_cache_directory("wandb"), True))
    for directory, worker_cache in directories:
        try:
            existing = next(
                parent
                for parent in (directory, *directory.parents)
                if parent.exists() or (worker_cache and parent.is_symlink())
            )
        except OSError as exc:
            if worker_cache:
                return WorkerPreparationError(directory, exc)
            raise
        if worker_cache and not existing.is_dir():
            return WorkerPreparationError(
                directory,
                NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(existing)),
            )
        if os.access(existing, os.W_OK | os.X_OK):
            continue
        if worker_cache:
            return WorkerPreparationError(
                directory, PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(existing))
            )
        name = "Artifact root" if directory == root else "Storage ledger directory"
        message = (
            f"{name} {directory} is not writable by this user."
            if existing == directory
            else f"{name} {directory} cannot be created: {existing} is not writable by this user."
        )
        error = ArtifactRootConflictError if directory == root else PhaseSweepError
        return error(message, action=OperatorAction.RESTORE_TREE)
    return None


def preview_busy(experiment: Experiment) -> bool | None:
    """Probe an experiment's locks and the sweep guard for a preview, warning instead of refusing.

    An unusable lock directory refuses every launch, so ``validate`` and a dry run both report it
    with the step the launch's own refusal would print; they report a launch that could not
    write its artifact root, journal directory or tracker worker cache, or that the sweep guard
    would refuse, the same way.

    :param Experiment experiment: Experiment whose locks are probed.
    :return bool | None: Whether another process holds either lock, ``None`` when the probe
        could not run.
    """
    try:
        busy = probe_launch_locks(experiment)
        # A busy experiment's own refusal comes first, so the sweep guard is reported only
        # for a launch that would reach it.
        refusal = (
            None
            if busy
            else unwritable_launch_directory(experiment) or concurrent_sweep_refusal(experiment)
        )
    except BUSY_PROBE_ERRORS as exc:
        step = operator_step(exc) if isinstance(exc, PhaseSweepError) else None
        log.warning("%s", with_fix(BUSY_PROBE_FAILED % exc, step))
        return None
    if refusal is not None:
        log.warning("%s", with_fix(f"a launch would be refused: {refusal}", operator_step(refusal)))
    return busy


#: A sweep's marker in the lock directory, named after a token no other sweep shares.
_SWEEP_MARKER_PREFIX = "sweep-"
_SWEEP_MARKER_SUFFIX = ".lock"


@dataclass(frozen=True)
class RunningSweep:
    """A sweep whose marker another process holds."""

    #: The experiment the marker names.
    experiment: str
    #: The generation the sweep asked for, which an MCP run sets to its run id.
    generation_id: str | None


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
        if isinstance(experiment, str):
            return RunningSweep(experiment, generation if isinstance(generation, str) else None)
    return RunningSweep("<unnamed>", None)


def running_sweeps(*, own: Path | None = None, remove_stale: bool = False) -> list[RunningSweep]:
    """List the sweeps that hold their markers in the lock directory, creating nothing.

    Each marker is probed with a shared lock, which only its sweep's exclusive lock refuses,
    so two probers never take each other for a sweep.

    :param Path | None own: The caller's own marker, left out.
    :param bool remove_stale: Remove markers no process holds, which only a sweep that died
        without removing its own leaves; reads leave them for the next sweep.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :raises OSError: The lock directory or a marker cannot be read.
    :return list[RunningSweep]: The running sweeps, in marker-name order.
    """
    found: list[RunningSweep] = []
    directory = lock_dir(create=False)
    for path in sorted(directory.glob(f"{_SWEEP_MARKER_PREFIX}*{_SWEEP_MARKER_SUFFIX}")):
        if path == own:
            continue
        try:
            handle = path.open(encoding="utf-8")
        except FileNotFoundError:
            continue
        with handle:
            if not try_flock(handle, shared=True):
                found.append(_read_marker(handle))
            elif remove_stale:
                path.unlink(missing_ok=True)
    return found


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
    sweeps = running_sweeps(own=own, remove_stale=remove_stale)
    if not sweeps:
        return None
    return ConcurrentSweepError.naming(tuple(dict.fromkeys(sweep.experiment for sweep in sweeps)))


@contextlib.contextmanager
def sweep_marker(experiment: Experiment, *, generation_id: str | None) -> Iterator[None]:
    """Hold this sweep's marker in the lock directory for its whole life, refused by the guard.

    The marker is complete and locked before its name enters the directory, so a prober never
    reads a half-written one or mistakes it for a stale one. It is taken before the other
    markers are probed, so two sweeps starting in the same instant may both refuse, and never
    both start.

    :param Experiment experiment: The experiment the sweep runs.
    :param str | None generation_id: The generation the sweep asked for, if any.
    :raises ConcurrentSweepError: Another sweep holds its marker and the config does not opt in.
    :raises UnsafeLockPathError: The lock directory is unusable.
    :return Iterator[None]: Context holding the marker.
    """
    # Single-node assumption: the guard sees only sweeps on this kernel that share this lock
    # directory. See "Single-node assumptions" in docs/development.md.
    directory = lock_dir()
    token = secrets.token_hex(8)
    marker = directory / f"{_SWEEP_MARKER_PREFIX}{token}{_SWEEP_MARKER_SUFFIX}"
    staged = directory / f".{marker.name}.tmp"
    handle = try_lock_file(staged)
    if handle is None:
        raise UnsafeLockPathError(f"Sweep marker {staged} is held by another process.")
    try:
        handle.write(
            json_text({"experiment": experiment.experiment, "generation_id": generation_id})
        )
        handle.flush()
        staged.rename(marker)
        refusal = concurrent_sweep_refusal(experiment, own=marker, remove_stale=True)
        if refusal is not None:
            raise refusal
        yield
    finally:
        # Removed before it is released, so a visible marker that is free is always stale.
        staged.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        unlock_file(handle)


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
    somewhere to live; an artifact root holding nothing but them reads as never run.

    :param Experiment experiment: Experiment whose locks are taken.
    :raises ExperimentLockBusyError: Another process still holds a lock after a retry that
        outlasts a ``status`` probe.
    :raises ArtifactRootConflictError: The artifact root or its lock cannot be created.
    :raises StudyStorageUnavailableError: The lock beside the journal cannot be opened.
    :raises PhaseSweepError: The journal's directory cannot be created.
    :return Iterator[None]: Context holding the locks.
    """
    root = Path(_artifact_root_identity(experiment))
    paths = _run_lock_paths(experiment)
    try:
        ensure_artifact_dir(_experiment_dir(experiment))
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
