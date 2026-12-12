"""Shared supervised launch mechanics for remote SDK workers.

Tracker SDK calls run in a killable process because a call blocked in an SDK's HTTP layer cannot
be cancelled in-process, so only killing the process enforces the absolute deadline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.runtime.files import cache_dir, ensure_private_dir, private_atomic_write_text
from phasesweep.runtime.json import json_object

if TYPE_CHECKING:
    from phasesweep.runtime.json import JsonObject
    from phasesweep.runtime.process import ProcessResult

log = logging.getLogger(__name__)

# Workers run SDK clients on the orchestrator's behalf, so its usage-telemetry
# opt-outs apply even when the composed trainer environment omits them.
_TELEMETRY_OPT_OUTS = ("DO_NOT_TRACK", "MLFLOW_DISABLE_TELEMETRY")
# How the interrupt line names each backend's running worker, which is no trial.
_BACKEND_NAMES = {"mlflow": "MLflow", "wandb": "W&B"}

WORKER_CACHE_STEP = "Make that directory writable or point `XDG_CACHE_HOME` at a writable directory, then run again."


class WorkerPreparationError(PhaseSweepError):
    """Preparing the worker's cache files failed before the request could be sent."""

    def __init__(self, directory: Path, cause: OSError) -> None:
        """Name the worker cache and what prevented its use.

        :param Path directory: Persistent cache directory that hosts the temporary worker files.
        :param OSError cause: Filesystem error encountered when preparing those files.
        """
        super().__init__(
            f"Tracker request was not sent: cannot prepare worker cache directory {directory} "
            f"({cause}).",
            action=OperatorAction.FIX_CONFIG,
            remediation=WORKER_CACHE_STEP,
        )


def worker_cache_directory(backend: str) -> Path:
    """Name the cache directory for a backend's per-request scratch directories.

    :param str backend: Backend name, such as ``mlflow`` or ``wandb``.
    :return Path: Directory below PhaseSweep's cache, whether or not it exists yet.
    """
    return cache_dir() / backend / "workers"


def serve_worker(
    description: str | None,
    respond: Callable[[Path], Mapping[str, object]],
    argv: list[str] | None = None,
) -> int:
    """Answer one private request file by writing a response file.

    :param str | None description: The backend module's docstring, shown by ``--help``.
    :param Callable[[Path], Mapping[str, object]] respond: Reads the request file and returns the response.
    :param list[str] | None argv: Request and response paths, defaults to ``sys.argv``.
    :return int: Zero once the response file is written, 130 on interruption.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args(argv)
    try:
        response = respond(args.request)
    except KeyboardInterrupt:
        return 130
    private_atomic_write_text(args.response, json.dumps(response, allow_nan=False))
    return 0


def error_chain(exc: BaseException) -> Iterator[BaseException]:
    """Walk active SDK causes, including the public CommError wrapper.

    :param BaseException exc: Outermost error raised by the SDK or transport.
    :return Iterator[BaseException]: ``exc`` and each distinct cause, context, or wrapped ``exc``
        attribute behind it, outermost first.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__context__ is not None and not current.__suppress_context__:
            current = current.__context__
        else:
            wrapped = getattr(current, "exc", None)
            current = wrapped if isinstance(wrapped, BaseException) else None


def http_status(exc: BaseException) -> int | None:
    """Read requests or SDK transport response status without private imports.

    :param BaseException exc: Error that may carry a transport ``response``.
    :return int | None: HTTP status code, or ``None`` when none is attached.
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(response, "http_status", None)
    return status if isinstance(status, int) else None


def report_reserve(budget_seconds: float, report_seconds: float) -> float:
    """Return how long before its deadline a polling worker stops polling.

    The reserve lets the final requests and report finish before the supervisor stops the worker.

    :param float budget_seconds: Time the worker has to poll and report.
    :param float report_seconds: Time the backend's last requests and report need.
    :return float: The reserve, at most half the budget so a short budget still polls.
    """
    return min(report_seconds, budget_seconds / 2)


def worker_environment(environment: Mapping[str, str] | None) -> dict[str, str]:
    """Retain composed credentials plus the orchestrator's Python bootstrap and opt-outs.

    :param Mapping[str, str] | None environment: Composed trainer environment, or ``None``.
    :return dict[str, str]: Environment whose ``PYTHON*`` variables match the orchestrator's.
    """
    worker_environment = dict(os.environ if environment is None else environment)
    # The worker runs the controller's interpreter and must import the SDK installation the
    # controller checked for. The composed trainer environment can differ, say by naming a
    # source checkout in PYTHONPATH, so each PYTHON* variable takes the controller's value, and
    # one the controller does not set is dropped.
    for name in set(worker_environment) | set(os.environ):
        if name.startswith("PYTHON"):
            if name in os.environ:
                worker_environment[name] = os.environ[name]
            else:
                worker_environment.pop(name, None)
    for name in _TELEMETRY_OPT_OUTS:
        if name in os.environ:
            worker_environment[name] = os.environ[name]
    return worker_environment


def run_worker(
    request: Mapping[str, object],
    worker_path: Path,
    backend: str,
    *,
    statuses: frozenset[str],
    run_id: str,
    attempt_dir: Path,
    environment: Mapping[str, str] | None,
    deadline: float,
) -> tuple[ProcessResult, JsonObject, Path | None]:
    """Run one supervised worker request in the attempt's process slot.

    :param Mapping[str, object] request: Backend request payload; it must serialize to JSON.
    :param Path worker_path: Backend worker entry point.
    :param str backend: Backend name for scratch files and diagnostics.
    :param frozenset[str] statuses: Response statuses the task can report.
    :param str run_id: Immutable attempt ID, also used by process recovery.
    :param Path attempt_dir: Existing attempt directory and durable process slot.
    :param Mapping[str, str] | None environment: Actual composed trainer environment.
    :param float deadline: Absolute ``time.monotonic()`` time the worker is stopped at.
    :return tuple[ProcessResult, JsonObject, Path | None]: Result, response, stderr path if kept.
    :raises WorkerPreparationError: when the cache directory or request files cannot be prepared.
    :raises UnsafeProcessCleanupError: when worker cleanup is uncertain.
    :raises ValueError: when the worker's response is not a JSON object.
    """
    from phasesweep.errors import UnsafeProcessCleanupError
    from phasesweep.runtime.process import run_supervised
    from phasesweep.runtime.reaper import PROCESS_IDENTITY_FILE

    diagnostic_path: Path | None = None
    worker_cache = worker_cache_directory(backend)
    backend_name = _BACKEND_NAMES.get(backend, backend)
    with ExitStack() as scratch:
        with ExitStack() as streams:
            try:
                ensure_private_dir(worker_cache)
                worker_dir = Path(
                    scratch.enter_context(TemporaryDirectory(prefix="operation-", dir=worker_cache))
                )
                request_path = worker_dir / "request.json"
                response_path = worker_dir / "response.json"
                stderr_path = worker_dir / "stderr.log"
                private_atomic_write_text(request_path, json.dumps(dict(request)))
                stdout = streams.enter_context(
                    (worker_dir / "stdout.log").open("w", encoding="utf-8")
                )
                stderr = streams.enter_context(stderr_path.open("w", encoding="utf-8"))
            except OSError as exc:
                raise WorkerPreparationError(worker_cache, exc) from exc
            # Never let a previous safe trainer identity hide a failed worker launch.
            (attempt_dir / PROCESS_IDENTITY_FILE).unlink(missing_ok=True)
            result = run_supervised(
                shlex.join(
                    [
                        sys.executable,
                        # A flag is not inherited as the PYTHON* variables are: the worker
                        # keeps or drops the user site as the controller does, so it imports
                        # the installation the controller checked for.
                        *(["-s"] if sys.flags.no_user_site else []),
                        "-P",
                        str(worker_path),
                        str(request_path),
                        str(response_path),
                    ]
                ),
                env=worker_environment(environment),
                stdout=stdout,
                stderr=stderr,
                timeout=max(0.0, deadline - time.monotonic()),
                wallclock_deadline=deadline,
                attempt_dir=attempt_dir,
                attempt_id=run_id,
                label=f"{backend_name} request",
            )
        for notice in result.notices:
            log.warning("%s", notice)
        if not result.cleanup_confirmed:
            raise UnsafeProcessCleanupError(
                f"{backend} worker cleanup is uncertain for attempt {run_id!r}; recover {attempt_dir}."
            )
        response = (
            json_object(json.loads(response_path.read_text(encoding="utf-8")))
            if response_path.is_file()
            else {}
        )
        if not result.timed_out and (
            result.return_code != 0
            or result.failure_reason is not None
            or response.get("status") not in statuses
        ):
            try:
                diagnostic = stderr_path.read_text(encoding="utf-8", errors="replace")
                if diagnostic:
                    destination = attempt_dir / f"{backend}-worker.stderr.log"
                    private_atomic_write_text(destination, diagnostic, private_dir=False)
                    diagnostic_path = destination
            except OSError as exc:
                log.warning("Could not save %s worker diagnostics (%s).", backend_name, exc)
    return result, response, diagnostic_path
