"""Cross-process locking for experiments."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    ExperimentLockBusyError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import ensure_ledger_directory
from phasesweep.engine.paths import _artifact_root_identity, _experiment_dir
from phasesweep.errors import OperatorAction, PhaseSweepError, operator_step, with_fix
from phasesweep.runtime.files import (
    PlatformCapabilityError,
    UnsafeLockPathError,
    ensure_artifact_dir,
    journal_file_path,
    require_writable_lock_dir,
    try_flock,
    try_lock_file,
    unlock_file,
)
from phasesweep.runtime.json import canonical_json_sha256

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
    own lock there. The digest tells journals in one directory apart and keeps the name within
    255 bytes for the longest experiment name.

    :param Experiment experiment: Experiment whose studies the lock guards.
    :param Path journal: The journal, as :func:`journal_file_path` resolves it.
    :return Path: ``.phasesweep-<experiment>-<digest>.lock`` beside the journal.
    """
    name = experiment.experiment
    digest = canonical_json_sha256({"journal": str(journal), "experiment": name})[:22]
    return journal.parent / f".phasesweep-{name}-{digest}.lock"


def _run_lock_paths(experiment: Experiment) -> list[Path]:
    """Return the experiment's lock in its artifact root and, for a journal outside it, beside the journal.

    The locks live with the state they guard, so every process that addresses that state meets
    them, whatever its ``PHASESWEEP_LOCK_DIR``.

    :param Experiment experiment: Experiment whose locks are named.
    :return list[Path]: The lock files, sorted by path.
    """
    root = Path(_artifact_root_identity(experiment))
    paths = [root / EXPERIMENT_LOCK_FILENAME]
    storage = experiment.resolved_storage
    if storage is not None:
        journal = journal_file_path(storage)
        # A journal inside the root, as with storage: auto, is guarded by the root's lock.
        if not journal.is_relative_to(root):
            paths.append(_journal_lock_path(experiment, journal))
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
    """Probe an experiment's existing locks by taking each for an instant, creating nothing.

    A missing lock file or experiment directory means nothing holds the lock.

    :param Experiment experiment: Experiment whose locks are probed.
    :raises OSError: A lock file cannot be read.
    :return bool: Whether another process holds either lock.
    """
    for path in _run_lock_paths(experiment):
        try:
            with path.open() as handle:
                if not try_flock(handle):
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


def preview_busy(experiment: Experiment) -> bool | None:
    """Probe an experiment's locks for a preview, warning instead of refusing when the probe cannot run.

    An unusable lock directory refuses every launch, so ``validate`` and a dry run both report it
    with the step the launch's own refusal would print.

    :param Experiment experiment: Experiment whose locks are probed.
    :return bool | None: Whether another process holds either lock, ``None`` when the probe
        could not run.
    """
    try:
        return probe_launch_locks(experiment)
    except BUSY_PROBE_ERRORS as exc:
        step = operator_step(exc) if isinstance(exc, PhaseSweepError) else None
        log.warning("%s", with_fix(BUSY_PROBE_FAILED % exc, step))
        return None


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
    """Hold an experiment's lock in its artifact root and, for a journal outside it, beside the journal.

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
