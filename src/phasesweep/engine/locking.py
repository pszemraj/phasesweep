"""Cross-process locking for experiments."""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import (
    ExperimentLockBusyError,
)
from phasesweep.engine.paths import _artifact_root_identity
from phasesweep.runtime.files import (
    PlatformCapabilityError,
    UnsafeLockPathError,
    canonical_storage_identity,
    try_flock,
    try_lock_file,
    unlock_file,
)
from phasesweep.runtime.files import (
    lock_dir as _lock_dir,
)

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
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return directory / f"{name}__{label}__{hashlib.sha256(encoded).hexdigest()[:24]}.lock"


def _run_lock_paths(experiment: Experiment, *, read_only: bool = False) -> list[Path]:
    """Return an experiment's output lock and, for persistent storage, its storage lock.

    :param Experiment experiment: Experiment whose locks are named.
    :param bool read_only: Leave a missing default lock directory absent.
    :return list[Path]: The lock files, sorted by path.
    """
    directory = _lock_dir(create=not read_only)
    output_identity = _artifact_root_identity(experiment)
    paths = [
        _lock_path(
            Path(output_identity).name,
            {"kind": "output", "experiment_dir": output_identity},
            "output",
            directory,
        )
    ]
    storage_identity = canonical_storage_identity(experiment.resolved_storage)
    if storage_identity is not None:
        material = {
            "kind": "persistent_storage",
            "storage": storage_identity,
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


def experiment_is_busy(experiment: Experiment) -> bool:
    """Probe the existing orchestration locks without creating directories or files.

    The probe takes each lock for an instant, because ``flock`` has no test that
    leaves it untaken; a run starting in that instant retries past it.

    :param Experiment experiment: Experiment whose output and storage namespaces are probed.
    :raises OSError: The lock directory or a lock file cannot be read; see
        :data:`BUSY_PROBE_ERRORS` for every error of a probe that could not run.
    :return bool: Whether another operation holds either lock at the instant of the probe.
    """
    for path in _run_lock_paths(experiment, read_only=True):
        try:
            with path.open() as handle:
                if not try_flock(handle):
                    return True
        except FileNotFoundError:
            continue
    return False


@contextlib.contextmanager
def _experiment_lock(experiment: Experiment) -> Iterator[None]:
    """Hold same-host advisory locks for the whole phase-chained experiment.

    Always lock the output namespace; also lock persistent storage. Either namespace
    may be shared by configs that differ on the other, so both constrain execution.

    :param Experiment experiment: Experiment whose complete lock set is acquired.
    :raises ExperimentLockBusyError: Another process still holds the output or storage
        lock after the brief retry that outlasts a ``status`` probe.
    :return Iterator[None]: Context manager iterator for the held lock set.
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
