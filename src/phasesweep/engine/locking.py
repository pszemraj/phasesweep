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
    ExperimentLockBusyError,
)
from phasesweep.engine.paths import _artifact_root_identity
from phasesweep.errors import PhaseSweepError, operator_step, with_fix
from phasesweep.runtime.files import (
    PlatformCapabilityError,
    UnsafeLockPathError,
    lock_dir,
    require_writable_lock_dir,
    storage_locator,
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


def _lock_path(name: str, material: dict[str, str], label: str, directory: Path) -> Path:
    """Name a lock file after a namespace identity.

    :param str name: Readable prefix derived from the identity.
    :param dict[str, str] material: Identity hashed into the filename.
    :param str label: ``"output"`` or ``"storage"``.
    :param Path directory: The lock directory.
    :return Path: The lock file, which is created when first taken.
    """
    return directory / f"{name}__{label}__{canonical_json_sha256(material)[:24]}.lock"


def _run_lock_paths(experiment: Experiment, *, read_only: bool = False) -> list[Path]:
    """Return an experiment's output lock and, for persistent storage, its storage lock.

    :param Experiment experiment: Experiment whose locks are named.
    :param bool read_only: Leave a missing default lock directory absent.
    :return list[Path]: The lock files, sorted by path.
    """
    directory = lock_dir(create=not read_only)
    output_identity = _artifact_root_identity(experiment)
    paths = [
        _lock_path(
            Path(output_identity).name,
            {"kind": "output", "experiment_dir": output_identity},
            "output",
            directory,
        )
    ]
    locator = storage_locator(experiment.resolved_storage)
    if locator is not None:
        material = {
            "kind": "persistent_storage",
            "storage": locator,
            "experiment": experiment.experiment,
        }
        paths.append(_lock_path(experiment.experiment, material, "storage", directory))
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

    :param Experiment experiment: Experiment whose locks are probed.
    :raises OSError: The lock directory or a lock file cannot be read.
    :return bool: Whether another process holds either lock.
    """
    for path in _run_lock_paths(experiment, read_only=True):
        try:
            with path.open() as handle:
                if not try_flock(handle):
                    return True
        except FileNotFoundError:
            continue
    return False


def probe_launch_locks(experiment: Experiment) -> bool:
    """Probe an experiment's locks as a launch would need them, creating nothing.

    Unlike :func:`experiment_is_busy`, which serves reads, this also refuses a lock directory
    the launch could not create its lock files in.

    :param Experiment experiment: Experiment whose locks are probed.
    :raises UnsafeLockPathError: The lock directory is unusable or not writable by this user.
    :raises OSError: The lock directory or a lock file cannot be read.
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


@contextlib.contextmanager
def _experiment_lock(experiment: Experiment) -> Iterator[None]:
    """Hold an experiment's output lock and, for persistent storage, its storage lock.

    :param Experiment experiment: Experiment whose locks are taken.
    :raises ExperimentLockBusyError: Another process still holds a lock after a retry that
        outlasts a ``status`` probe.
    :return Iterator[None]: Context holding the locks.
    """
    paths = _run_lock_paths(experiment)
    handles: list[IO[str]] = []
    try:
        for path in paths:
            deadline = time.monotonic() + _PROBE_OUTLAST_SECONDS
            while (handle := try_lock_file(path)) is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # The holder may run another config or an experiment name linked to
                    # the same directory, since both locks are keyed on what it uses.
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
