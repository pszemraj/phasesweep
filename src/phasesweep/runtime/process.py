"""Launch trainers in supervised process groups and record their attempt lifecycle."""

from __future__ import annotations

import contextlib
import errno
import logging
import math
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Literal, TypeGuard, get_args

from phasesweep.errors import OperatorAction, PhaseSweepError, UnsafeProcessCleanupError
from phasesweep.formats import ATTEMPT_LIFECYCLE_SCHEMA_VERSION, PROCESS_IDENTITY_SCHEMA_VERSION
from phasesweep.runtime import supervisor as _supervisor
from phasesweep.runtime.files import atomic_write_text
from phasesweep.runtime.json import (
    finite_nonnegative,
    json_text,
    strict_json_loads,
    versioned_object,
)
from phasesweep.runtime.reaper import (
    _KILL_GRACE_SECONDS,
    PROCESS_IDENTITY_FILE,
    READABLE_PID_NAMESPACE_STEP,
    StaleProcessIdentity,
    _terminate_process_groups,
    guardian_exit_timeout,
    read_boot_id,
    read_pid_namespace,
    read_proc_starttime,
)
from phasesweep.runtime.shutdown import (
    TRAINER_LABEL,
    PhaseSweepShutdown,
    ShutdownLaunchRefusedError,
    _launch_lock,
    _register,
    _unregister,
    defer_shutdown_signals,
    servicing_shutdown_signal,
)

log = logging.getLogger("phasesweep.runtime.process")

# How a trial's failure reason begins when the trainer is killed at its per-trial timeout.
# ``engine.optuna`` matches a recorded reason on this prefix to tell a timed-out phase from
# a crashed one, so the wording lives here once.
TIMEOUT_REASON_PREFIX = "timeout after "

_DIRECT_CHILD_REAP_TIMEOUT_SECONDS = 5.0
_SUPERVISOR_READY_TIMEOUT_SECONDS = 10.0
# poll() takes its timeout as a C int of milliseconds, about 24.8 days, and a
# trial timeout may be longer.
_POLL_MAX_MILLISECONDS = 2**31 - 1


_SUPERVISOR_SCRIPT_PATH = str(Path(_supervisor.__file__).resolve())


def _kill_group(
    proc: subprocess.Popen[bytes], pgid: int | None = None, *, cancel_signal: int = signal.SIGTERM
) -> bool:
    """Stop a trial's group through its guardian, reap the guardian, and unregister the group.

    :param subprocess.Popen[bytes] proc: The trial's guardian.
    :param int | None pgid: Registered trainer group, or ``None`` before the guardian reported one.
    :param int cancel_signal: Signal a live guardian gets, SIGTERM or the timeout cancel signal.
    :return bool: Whether the group is confirmed gone and the guardian reaped.
    """
    target = proc.pid if pgid is None else pgid
    cleanup_confirmed = _terminate_process_groups(
        (target,),
        grace_seconds=_KILL_GRACE_SECONDS,
        guardians=None if target == proc.pid or proc.poll() is not None else {target: proc},
        cancel_signal=cancel_signal,
    )[target]
    try:
        proc.wait(timeout=_DIRECT_CHILD_REAP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        log.error(
            "Guardian PID %d of group %d was not reaped within %.1fs; cleanup is unconfirmed",
            proc.pid,
            target,
            _DIRECT_CHILD_REAP_TIMEOUT_SECONDS,
        )
        cleanup_confirmed = False
    except ChildProcessError:
        pass  # Already reaped by a concurrent wait().
    if pgid is not None:
        _unregister(pgid)
    return cleanup_confirmed


def _wait_for_guardian_exit(proc: subprocess.Popen[bytes]) -> bool:
    """Wait for the lease guardian to exit within its cleanup allowance.

    An uncertain group cleanup leaves the guardian holding its leases; an expired wait must
    preserve that uncertainty.

    :param subprocess.Popen[bytes] proc: Guardian whose trainer-status pipe became ready or closed.
    :return bool: Whether the guardian exited inside its cleanup allowance.
    """
    timeout = guardian_exit_timeout()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        log.error(
            "Lease guardian PID %d did not finish descendant cleanup within %.1fs; "
            "returning cleanup uncertainty while it retains the GPU lease",
            proc.pid,
            timeout,
        )
        return False
    return True


def _guardian_return_code(proc: subprocess.Popen[bytes]) -> int:
    """Return the guardian's exit status, ``-9`` when it was never reaped.

    :param subprocess.Popen[bytes] proc: The trial's lease guardian.
    :return int: ``proc.returncode``, or ``-9`` while it is ``None``.
    """
    return proc.returncode if proc.returncode is not None else -9


# ---------------------------------------------------------------------------
# Supervised subprocess execution
# ---------------------------------------------------------------------------


@dataclass
class ProcessResult:
    """Result of a supervised subprocess execution."""

    #: The guardian's verdict, as its lifecycle record holds it: the root's exit status, but
    #: ``LEFTOVER_DESCENDANTS_RETURN_CODE`` for a root that exited 0 and left descendants the
    #: guardian had to terminate.
    return_code: int
    timed_out: bool
    pid: int
    duration_seconds: float
    failure_reason: str | None = None
    cleanup_confirmed: bool = True
    timeout_capped_by_wallclock: bool = False
    #: What the supervisor found worth a warning, for the caller that knows the trial to report.
    notices: tuple[str, ...] = ()


class _LaunchDeadlineExpired(Exception):
    """The launch deadline expired before the trainer payload was delivered."""

    def __init__(
        self,
        message: str,
        *,
        cleanup_confirmed: bool = True,
        pid: int = -1,
    ) -> None:
        """Record which launch stage expired and the cleanup already done.

        :param str message: Which launch stage expired.
        :param bool cleanup_confirmed: Whether the aborted supervisor's group is confirmed gone.
        :param int pid: PID of the aborted supervisor, or ``-1`` when unknown.
        """
        super().__init__(message)
        self.cleanup_confirmed = cleanup_confirmed
        self.pid = pid


def _write_process_identity(path: Path, identity: StaleProcessIdentity) -> None:
    """Atomically persist one complete process identity record.

    :param Path path: Destination ``process_identity.json`` path under the trial dir.
    :param StaleProcessIdentity identity: Complete identity record to serialize.
    """
    atomic_write_text(path, json_text(asdict(identity)))


ATTEMPT_LIFECYCLE_FILE = _supervisor.ATTEMPT_LIFECYCLE_FILE
_ATTEMPT_LIFECYCLE_STATES = frozenset({"allocated", "launching", "terminating", "exited"})
# How an attempt ended. ``trainer``: the root exited by itself, with any status or a signal
# PhaseSweep did not send. ``cancelled``: PhaseSweep stopped it for a shutdown, a deadline
# cap or recovery. ``timed_out``: its per-trial timeout. ``not_started``: the trainer never
# reached ``execve``. ``guardian_lost``: the guardian exited without leaving a verdict.
AttemptEnd = Literal["trainer", "cancelled", "timed_out", "not_started", "guardian_lost"]
_ATTEMPT_ENDINGS: frozenset[str] = frozenset(get_args(AttemptEnd))


def _is_attempt_end(value: object) -> TypeGuard[AttemptEnd]:
    """Return whether a recorded value is an :data:`AttemptEnd`.

    :param object value: The recorded value.
    :return bool: Whether it names an ending.
    """
    return isinstance(value, str) and value in _ATTEMPT_ENDINGS


@dataclass(frozen=True)
class AttemptLifecycle:
    """Durable launch state for one attempt.

    ``launching`` is recorded before spawning and the payload crosses only after the identity
    file is written, so ``launching`` without an identity means no worker received its payload
    and recovery settles it without signalling.
    """

    state: str
    ended_by: AttemptEnd | None
    return_code: int | None
    cleanup_confirmed: bool | None
    duration_seconds: float | None


def write_attempt_lifecycle(
    attempt_dir: Path,
    *,
    attempt_id: str,
    state: str,
    ended_by: AttemptEnd | None = None,
    return_code: int | None = None,
    cleanup_confirmed: bool | None = None,
    duration_seconds: float | None = None,
) -> None:
    """Atomically persist the attempt's coarse lifecycle state.

    :param Path attempt_dir: The attempt's own records directory.
    :param str attempt_id: Immutable attempt identity binding the record.
    :param str state: Allocated, launching, terminating, or exited.
    :param AttemptEnd | None ended_by: How the attempt ended, ``None`` until known.
    :param int | None return_code: The trainer root's return code, only with ``ended_by="trainer"``.
    :param bool | None cleanup_confirmed: Whether the whole group is confirmed gone.
    :param float | None duration_seconds: Time to the root's exit, or to cleanup after cancellation.
    :raises ValueError: When ``state`` is not a known lifecycle state.
    :raises OSError: When the record cannot be written.
    """
    if state not in _ATTEMPT_LIFECYCLE_STATES:
        raise ValueError(f"Unknown attempt lifecycle state {state!r}.")
    _supervisor.write_lifecycle_record(
        attempt_dir / ATTEMPT_LIFECYCLE_FILE,
        schema_version=ATTEMPT_LIFECYCLE_SCHEMA_VERSION,
        attempt_id=attempt_id,
        state=state,
        ended_by=ended_by,
        return_code=return_code,
        cleanup_confirmed=cleanup_confirmed,
        duration_seconds=duration_seconds,
    )


def read_attempt_lifecycle(
    attempt_dir: Path,
    *,
    expected_attempt_id: str,
) -> AttemptLifecycle | None:
    """Load and validate the attempt lifecycle record, if one exists.

    :param Path attempt_dir: Attempt directory that may contain ``attempt_lifecycle.json``.
    :param str expected_attempt_id: Attempt identity stored on the Optuna trial.
    :raises ValueError: When the record is invalid or belongs to another attempt; not absence.
    :return AttemptLifecycle | None: The validated record, or ``None`` when none exists.
    """
    path = attempt_dir / ATTEMPT_LIFECYCLE_FILE
    try:
        payload = versioned_object(
            strict_json_loads(path.read_text(encoding="utf-8")),
            record="the record",
            version=ATTEMPT_LIFECYCLE_SCHEMA_VERSION,
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Attempt lifecycle record at {path} cannot be read: {exc}") from exc
    if payload.get("attempt_id") != expected_attempt_id:
        raise ValueError(f"Attempt lifecycle record at {path} belongs to another attempt.")
    state = payload.get("state")
    if not isinstance(state, str) or state not in _ATTEMPT_LIFECYCLE_STATES:
        raise ValueError(f"Unknown attempt lifecycle state at {path}: {state!r}.")
    ended_by = payload.get("ended_by")
    if ended_by is not None and not _is_attempt_end(ended_by):
        raise ValueError(f"Attempt lifecycle field 'ended_by' is invalid at {path}.")
    return_code = payload.get("return_code")
    if return_code is not None and (type(return_code) is not int or ended_by != "trainer"):
        raise ValueError(f"Attempt lifecycle field 'return_code' is invalid at {path}.")
    cleanup_confirmed = payload.get("cleanup_confirmed")
    if cleanup_confirmed is not None and not isinstance(cleanup_confirmed, bool):
        raise ValueError(f"Attempt lifecycle field 'cleanup_confirmed' is invalid at {path}.")
    recorded_duration = payload.get("duration_seconds")
    duration = None if recorded_duration is None else finite_nonnegative(recorded_duration)
    if recorded_duration is not None and duration is None:
        raise ValueError(f"Attempt lifecycle field 'duration_seconds' is invalid at {path}.")
    return AttemptLifecycle(
        state=state,
        ended_by=ended_by,
        return_code=return_code,
        cleanup_confirmed=cleanup_confirmed,
        duration_seconds=duration,
    )


def _record_attempt_exited(
    attempt_dir: Path, *, attempt_id: str, ended_by: AttemptEnd
) -> str | None:
    """Best-effort persistence of confirmed process cleanup.

    The guardian's own recorded verdict outranks the controller's inference, which never
    carries a trainer's code. A write failure is returned as a notice, not raised, so the
    primary error survives.

    :param Path attempt_dir: Attempt directory holding the lifecycle record.
    :param str attempt_id: Immutable attempt identity binding the record.
    :param AttemptEnd ended_by: The controller's account of the ending, used when none is recorded.
    :return str | None: What to warn when the record could not be written, else ``None``.
    """
    try:
        lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_id)
        if (
            lifecycle is not None
            and lifecycle.state == "exited"
            and lifecycle.cleanup_confirmed
            and lifecycle.duration_seconds is not None
        ):
            return None
        recorded = (
            lifecycle
            if lifecycle is not None
            and lifecycle.state in {"terminating", "exited"}
            and lifecycle.ended_by is not None
            else None
        )
        write_attempt_lifecycle(
            attempt_dir,
            attempt_id=attempt_id,
            state="exited",
            ended_by=ended_by if recorded is None else recorded.ended_by,
            return_code=None if recorded is None else recorded.return_code,
            cleanup_confirmed=True,
            duration_seconds=None if lifecycle is None else lifecycle.duration_seconds,
        )
    except (OSError, ValueError):
        return (
            f"Could not persist the 'exited' lifecycle transition for attempt {attempt_id}; "
            "recovery will fall back to verifying the retained process identity."
        )
    return None


def fd_ready(fd: int, *, timeout: float, write: bool = False) -> bool:
    """Wait for a descriptor without a ``select`` FD_SETSIZE limit; EOF and errors are ready.

    :param int fd: Open file descriptor to wait on.
    :param float timeout: Longest wait in seconds; zero or less checks once.
    :param bool write: Wait for writability instead of readability.
    :return bool: Whether ``fd`` became ready within ``timeout``.
    :raises OSError: When ``fd`` is not an open descriptor.
    """
    deadline = time.monotonic() + timeout
    poller = select.poll()
    poller.register(fd, select.POLLOUT if write else select.POLLIN)
    while True:
        remaining_ms = max(0, math.ceil((deadline - time.monotonic()) * 1000))
        events = poller.poll(min(remaining_ms, _POLL_MAX_MILLISECONDS))
        if events:
            if any(mask & select.POLLNVAL for _, mask in events):
                raise OSError(errno.EBADF, os.strerror(errno.EBADF))
            return True
        if time.monotonic() >= deadline:
            return False


def _write_all(
    fd: int,
    data: bytes,
    *,
    deadline: float | None = None,
    pid: int = -1,
) -> None:
    """Write every byte of ``data`` without exceeding a launch deadline.

    :param int fd: Open file descriptor to write to.
    :param bytes data: Bytes to write in full.
    :param float | None deadline: Optional absolute ``time.monotonic`` deadline.
    :param int pid: Supervisor PID reported when ``deadline`` expires.
    :raises _LaunchDeadlineExpired: When the pipe cannot take the payload before ``deadline``.
    :raises OSError: When ``os.write`` fails.
    """
    view = memoryview(data)
    if deadline is not None:
        os.set_blocking(fd, False)
    while view:
        if deadline is not None and (
            not fd_ready(fd, timeout=deadline - time.monotonic(), write=True)
            or time.monotonic() >= deadline
        ):
            raise _LaunchDeadlineExpired(
                "trial launch deadline expired while delivering the trainer payload", pid=pid
            )
        try:
            written = os.write(fd, view)
        except BlockingIOError:
            continue
        view = view[written:]


def _spawn_blocked_supervisor(
    *,
    stdout: IO[str],
    stderr: IO[str],
    deadline: float | None = None,
    held_lock_fds: Collection[int] = (),
    lifecycle_args: tuple[str, str, str],
    label: str,
) -> tuple[subprocess.Popen[bytes], int, int, int]:
    """Spawn and register a supervisor whose trainer waits for a launch payload.

    ``status_read`` yields ``b"X"`` when the trainer root exits, then ``b"D"`` and the
    survivors' descriptions in one write if descendants were terminated, or EOF otherwise.

    :param IO[str] stdout: Already-open file handle that receives the subprocess stdout.
    :param IO[str] stderr: Already-open file handle that receives the subprocess stderr.
    :param float | None deadline: Absolute ``time.monotonic()`` launch deadline, or ``None``.
    :param Collection[int] held_lock_fds: Lock descriptors inherited only by the guardian.
    :param tuple[str, str, str] lifecycle_args: Attempt directory, identity, and start time.
    :param str label: What the interrupt line calls the registered group.
    :raises _LaunchDeadlineExpired: When readiness exceeds the deadline; the group is aborted.
    :raises RuntimeError: When readiness times out or the ready frame is invalid.
    :raises UnsafeProcessCleanupError: When a failed or interrupted launch leaves cleanup unsure.
    :return tuple[subprocess.Popen[bytes], int, int, int]: Guardian, group, ack pipe, status pipe.
    """
    ready_read, ready_write = os.pipe()
    ack_read, ack_write = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    pgid: int | None = None
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-S",
                _SUPERVISOR_SCRIPT_PATH,
                str(ready_write),
                str(ack_read),
                *lifecycle_args,
                str(ATTEMPT_LIFECYCLE_SCHEMA_VERSION),
            ],
            # The trainer's environment arrives with its payload, after its identity is durable.
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            pass_fds=(ready_write, ack_read, *held_lock_fds),
        )
        closed_fd = ready_write
        ready_write = -1
        os.close(closed_fd)
        closed_fd = ack_read
        ack_read = -1
        os.close(closed_fd)

        ready_deadline = time.monotonic() + _SUPERVISOR_READY_TIMEOUT_SECONDS
        if deadline is not None:
            ready_deadline = min(ready_deadline, deadline)
        ready_tag = (
            os.read(ready_read, 1)
            if fd_ready(ready_read, timeout=ready_deadline - time.monotonic())
            and time.monotonic() < ready_deadline
            else None
        )
        if ready_tag is None and deadline is not None and time.monotonic() >= deadline:
            raise _LaunchDeadlineExpired(
                "trial launch deadline expired while waiting for the supervisor",
                pid=proc.pid,
            )
        if ready_tag != _supervisor._READY_TAG:
            raise RuntimeError("trial supervisor did not become ready before launch")
        # The status pipe can carry an exit tag before readiness, but the readiness tag
        # and PID are written atomically. Only read the PID after seeing the readiness tag.
        pid_field = _supervisor.read_exact(ready_read, _supervisor._READY_PID_WIDTH)
        trainer_pid = int(pid_field) if pid_field is not None and pid_field.isdigit() else 0
        if trainer_pid <= 0:
            raise RuntimeError("trial supervisor reported an invalid trainer PID")
        pgid = trainer_pid
        _register(proc, label=label, pgid=pgid)
        status_read = ready_read
        ready_read = -1
        return proc, pgid, ack_write, status_read
    except BaseException as exc:
        if ack_write >= 0:
            closed_fd = ack_write
            ack_write = -1
            os.close(closed_fd)
        if proc is not None:
            confirmed = _kill_group(proc, pgid)
            if isinstance(exc, _LaunchDeadlineExpired):
                exc.cleanup_confirmed = confirmed
            elif not confirmed:
                raise UnsafeProcessCleanupError(
                    "Trial supervisor launch was interrupted after Popen, and cleanup "
                    "could not be confirmed."
                ) from exc
        raise
    finally:
        for fd in (ready_read, ready_write, ack_read):
            if fd >= 0:
                os.close(fd)


def run_supervised(
    cmd: str,
    *,
    env: dict[str, str],
    stdout: IO[str],
    stderr: IO[str],
    timeout: float | None,
    attempt_dir: Path,
    attempt_id: str,
    wallclock_deadline: float | None = None,
    cwd: str | None = None,
    held_lock_fds: Collection[int] = (),
    label: str = TRAINER_LABEL,
) -> ProcessResult:
    """Launch a shell command in its own process group with durable ownership.

    The identity is persisted before the trainer payload is delivered, so an earlier EOF
    prevents execution. Cleanup is outside the timeout and deadline budget.

    :param str cmd: Shell command run with ``/bin/sh``.
    :param dict[str, str] env: Full trainer environment.
    :param IO[str] stdout: Open stdout destination.
    :param IO[str] stderr: Open stderr destination.
    :param float | None timeout: Seconds from call entry, or ``None`` for no relative deadline.
    :param Path attempt_dir: Directory for ``process_identity.json`` and lifecycle records.
    :param str attempt_id: Attempt identity already persisted in Optuna.
    :param float | None wallclock_deadline: Absolute ``time.monotonic()`` phase/run deadline.
    :param str | None cwd: Trainer working directory; ``None`` retains invocation cwd.
    :param Collection[int] held_lock_fds: Lock descriptors inherited by the guardian alone, which holds them until the trainer's process group is gone: a trial's GPU leases and its sweep's marker.
    :param str label: What the interrupt line calls this process while it runs.
    :raises PhaseSweepError: When the PID namespace is unreadable; nothing is launched.
    :raises ShutdownLaunchRefusedError: When shutdown blocks launch; the attempt is recorded exited.
    :raises RuntimeError: When supervisor readiness fails before a process group exists.
    :raises OSError: When spawn or pipe creation fails, or I/O fails after confirmed cleanup.
    :raises UnsafeProcessCleanupError: When a post-launch failure leaves cleanup uncertain.
    :return ProcessResult: Return code, elapsed time, timeout attribution, reason and cleanup.
    """
    started = time.monotonic()
    deadline = None if timeout is None else started + timeout
    timeout_capped_by_wallclock = wallclock_deadline is not None and (
        deadline is None or wallclock_deadline <= deadline
    )
    if timeout_capped_by_wallclock:
        deadline = wallclock_deadline
    timeout_reason = (
        "phase/run wallclock deadline exceeded"
        if timeout_capped_by_wallclock
        else f"{TIMEOUT_REASON_PREFIX}{timeout}s"
    )

    # Defer signals before taking the launch lock, and release it before unmasking.
    # The handler takes the same lock; either reversed transition can self-deadlock.
    proc: subprocess.Popen[bytes] | None = None
    pgid: int | None = None
    ack_write: int | None = None
    status_read: int | None = None
    identity_path = attempt_dir / PROCESS_IDENTITY_FILE
    # Read the inherited PID namespace before writing or spawning; unreadable
    # identity must refuse launch without side effects.
    pid_namespace = read_pid_namespace()
    if pid_namespace is None:
        raise PhaseSweepError(
            "cannot launch a trial: this process's PID namespace cannot be read, so its "
            "processes could not be told apart from others later.",
            action=OperatorAction.FIX_CONFIG,
            remediation=READABLE_PID_NAMESPACE_STEP,
        )

    try:
        with defer_shutdown_signals(), _launch_lock:
            # The handler sets the servicing signal before it takes this lock
            # to snapshot children, so a launch past this check is in its
            # snapshot and one after it never starts a process.
            signum = servicing_shutdown_signal()
            if signum is not None:
                raise ShutdownLaunchRefusedError(signum)
            # Persist launching before Popen. Until the identity below is written no
            # payload has crossed, so recovery settles launching without an identity
            # without signalling; once it exists, recovery must validate and clean it.
            write_attempt_lifecycle(
                attempt_dir,
                attempt_id=attempt_id,
                state="launching",
            )
            proc, pgid, ack_write, status_read = _spawn_blocked_supervisor(
                stdout=stdout,
                stderr=stderr,
                deadline=deadline,
                held_lock_fds=held_lock_fds,
                lifecycle_args=(str(attempt_dir), attempt_id, str(started)),
                label=label,
            )
            identity = StaleProcessIdentity(
                schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
                attempt_id=attempt_id,
                pid=pgid,
                pgid=pgid,
                proc_starttime=read_proc_starttime(pgid),
                boot_id=read_boot_id(),
                pid_namespace=pid_namespace,
                guardian_pid=proc.pid,
                guardian_starttime=read_proc_starttime(proc.pid),
            )
            _write_process_identity(identity_path, identity)
            if deadline is not None and time.monotonic() >= deadline:
                # No payload was delivered; abort the blocked supervisor before execution.
                raise _LaunchDeadlineExpired(
                    "trial launch deadline expired before the trainer payload was delivered",
                    pid=pgid,
                )
            # Deliver the trainer payload only after _write_process_identity commits.
            _write_all(
                ack_write,
                _supervisor.encode_launch_payload(cmd, env, cwd),
                deadline=deadline,
                pid=pgid,
            )
            os.close(ack_write)
            ack_write = None
    except _LaunchDeadlineExpired as exc:
        if ack_write is not None:
            os.close(ack_write)
        if status_read is not None:
            os.close(status_read)
            status_read = None
        cleanup_confirmed = exc.cleanup_confirmed
        pid = exc.pid
        return_code = -9
        if proc is not None:
            # Raised at the pre-payload recheck or while the payload is written:
            # the supervisor is still blocked on its ack pipe; kill and reap it here.
            cleanup_confirmed = _kill_group(proc, pgid)
            pid = pgid if pgid is not None else proc.pid
            return_code = _guardian_return_code(proc)
        expired = [f"launch deadline expired before the trainer started (pid {pid}): {exc}"]
        if cleanup_confirmed and (
            unwritten := _record_attempt_exited(
                attempt_dir, attempt_id=attempt_id, ended_by="not_started"
            )
        ):
            expired.append(unwritten)
        return ProcessResult(
            return_code=return_code,
            timed_out=True,
            pid=pid,
            duration_seconds=time.monotonic() - started,
            failure_reason=f"{timeout_reason} before trainer launch",
            cleanup_confirmed=cleanup_confirmed,
            timeout_capped_by_wallclock=timeout_capped_by_wallclock,
            notices=tuple(expired),
        )
    except BaseException as exc:
        if ack_write is not None:
            os.close(ack_write)
        if status_read is not None:
            os.close(status_read)
            status_read = None
        if proc is None:
            if isinstance(exc, UnsafeProcessCleanupError):
                # The spawn helper owned a child before it could return the
                # Popen handle. Its failed cleanup is not
                # rewritten as a childless terminal attempt.
                raise
            # No child identity exists to support the best-effort fallback used
            # after a spawned group exits. This transition is the sole durable
            # proof that recovery may settle the childless attempt.
            try:
                write_attempt_lifecycle(
                    attempt_dir,
                    attempt_id=attempt_id,
                    state="exited",
                    ended_by="not_started",
                    cleanup_confirmed=True,
                )
            except OSError as write_error:
                raise write_error from exc
            raise
        if isinstance(exc, PhaseSweepShutdown):
            # The installed handler already made the authoritative cleanup
            # attempt. Remove its now-settled registry entry before preserving
            # the structured shutdown evidence unchanged.
            if pgid is not None:
                _unregister(pgid)
            raise
        control_flow_exception = not isinstance(exc, Exception)
        target_pgid = pgid if pgid is not None else proc.pid
        launch_failure_reason = (
            f"failed to persist process identity or deliver launch payload: {exc}"
        )
        log.exception(
            "Process PID %d (pgid %d) launched but identity persistence or launch payload "
            "delivery failed; terminating group",
            proc.pid,
            target_pgid,
        )
        cleanup_confirmed = _kill_group(proc, pgid)
        unwritten = (
            _record_attempt_exited(attempt_dir, attempt_id=attempt_id, ended_by="not_started")
            if cleanup_confirmed
            else None
        )
        if control_flow_exception:
            if unwritten is not None:
                # No result carries it past the raise below.
                log.warning(unwritten)
            if not cleanup_confirmed:
                raise UnsafeProcessCleanupError(
                    f"Trial launch was interrupted after starting process group "
                    f"{target_pgid}, and cleanup could not be confirmed."
                ) from exc
            raise
        duration = time.monotonic() - started
        return ProcessResult(
            return_code=_guardian_return_code(proc),
            timed_out=False,
            pid=pgid if pgid is not None else proc.pid,
            duration_seconds=duration,
            failure_reason=launch_failure_reason,
            cleanup_confirmed=cleanup_confirmed,
            timeout_capped_by_wallclock=timeout_capped_by_wallclock,
            notices=() if unwritten is None else (unwritten,),
        )

    assert proc is not None
    assert pgid is not None
    assert status_read is not None

    timed_out = False
    failure_reason: str | None = None
    # The guardian's verdict when it differs from its own exit status, which is the root's.
    verdict_code: int | None = None
    cleanup_confirmed = True
    notices: list[str] = []
    # How the attempt ended when the guardian left no verdict of its own.
    controller_ending: AttemptEnd = "guardian_lost"
    # The root-exit byte ends the trial's time. The guardian sends it as soon as a root exits
    # by itself, so the settle and cleanup after that stay teardown, as in its own record; it
    # sends it after confirmed cleanup when it cancelled the root.
    root_exited: float | None = None

    try:
        root_status: bytes | None = None
        if deadline is None:
            root_status = os.read(status_read, 1)
        elif (
            # An exit byte already waiting after the deadline does not make the trial in budget.
            time.monotonic() < deadline
            and fd_ready(status_read, timeout=deadline - time.monotonic())
            and time.monotonic() < deadline
        ):
            root_status = _supervisor.read_exact(status_read, 1)
        if root_status is None and deadline is not None and time.monotonic() >= deadline:
            timed_out = True
            failure_reason = timeout_reason
            # The caller reports the timeout in its own words (a trial's reason, a tracker
            # that did not answer), so this line is for run.log.
            log.info("Process PID %d (pgid %d) timed out — terminating group", pgid, pgid)
            # A per-trial timeout is the trial's own failure; a phase or run deadline cap
            # stops it like a shutdown does.
            controller_ending = "cancelled" if timeout_capped_by_wallclock else "timed_out"
            cleanup_confirmed = _kill_group(
                proc,
                pgid,
                cancel_signal=(
                    signal.SIGTERM
                    if timeout_capped_by_wallclock
                    else _supervisor.TIMEOUT_CANCEL_SIGNAL
                ),
            )
        else:
            # The trainer root exited within its budget. The helper settle and
            # descendant cleanup are lifecycle teardown, so the guardian's waits
            # must not retroactively turn this into a wallclock timeout.
            if root_status == _supervisor._TRAINER_ROOT_EXITED:
                root_exited = time.monotonic()
            guardian_exited = _wait_for_guardian_exit(proc)
            guardian_status = None
            if guardian_exited:
                # The guardian has exited, so its one survivor frame is complete.
                guardian_status = (
                    os.read(status_read, 4096)
                    if root_status == _supervisor._TRAINER_ROOT_EXITED
                    else root_status
                )
                os.close(status_read)
                status_read = None
            else:
                cleanup_confirmed = False
                failure_reason = (
                    f"trainer root exited, but lease guardian {proc.pid} could not "
                    "confirm descendant cleanup within its bounded allowance"
                )
            if guardian_status is not None and guardian_status.startswith(
                _supervisor._DESCENDANTS_REAPED
            ):
                settle = _supervisor._HELPER_SETTLE_SECONDS
                survivors = guardian_status[1:].decode("ascii", "replace")
                # run.log keeps the names. After a crash the trial reports the crash
                # itself; after exit 0 the trial line carries the names as its reason.
                log.info(
                    "Trainer root PID %d exited with code %s but the trainer still had "
                    "live descendants %gs later (%s); the lease guardian terminated them",
                    pgid,
                    proc.returncode,
                    settle,
                    survivors or "members could not be named",
                )
                if proc.returncode == 0:
                    # The result carries the code the guardian's lifecycle record holds, so
                    # nothing that reads the exit code alone, such as a re-read, sees a clean
                    # exit; the root's zero survives only in the reason.
                    verdict_code = _supervisor.LEFTOVER_DESCENDANTS_RETURN_CODE
                    named = f": {survivors}" if survivors else ""
                    failure_reason = (
                        "trainer root exited with code 0, but the trainer still had live "
                        f"descendants {settle:g}s later{named}. They were terminated. Make "
                        "the trainer wait for its children before exiting."
                    )
            # Root exit is insufficient: surviving descendants still require group cleanup.
            if failure_reason is None and _supervisor.group_alive(pgid):
                failure_reason = (
                    f"lease guardian {proc.pid} exited with code {proc.returncode}, "
                    f"but trainer process group {pgid} remained alive"
                )
                notices.append(
                    f"Lease guardian PID {proc.pid} exited with code {proc.returncode} but "
                    f"trainer process group {pgid} remained alive — terminating group"
                )
                write_attempt_lifecycle(
                    attempt_dir,
                    attempt_id=attempt_id,
                    state="terminating",
                    ended_by="guardian_lost",
                    cleanup_confirmed=False,
                )
                cleanup_confirmed = _kill_group(proc, pgid)

    except PhaseSweepShutdown:
        # The signal handler already made the authoritative cleanup attempt and
        # attached its evidence to this control-flow exception. Preserve it
        # unchanged; the engine uses that report when recording cancellation.
        raise
    except BaseException as exc:
        # After payload delivery, retain ownership and shutdown tracking until cleanup
        # proves the group gone, including when waiting raises.
        try:
            cleanup_confirmed = _kill_group(proc, pgid)
        except PhaseSweepShutdown:
            raise
        except BaseException:
            log.exception(
                "Unexpected failure while waiting for trial process group %d, followed by "
                "an exception during cleanup",
                pgid,
            )
            raise UnsafeProcessCleanupError(
                f"Unexpected failure while waiting for trial process group {pgid}; "
                "cleanup could not be confirmed."
            ) from exc
        if not cleanup_confirmed:
            raise UnsafeProcessCleanupError(
                f"Unexpected failure while waiting for trial process group {pgid}; "
                "cleanup could not be confirmed."
            ) from exc
        try:
            if unwritten := _record_attempt_exited(
                attempt_dir, attempt_id=attempt_id, ended_by="cancelled"
            ):
                # No result carries it past the raise below.
                log.warning(unwritten)
        except Exception:
            log.exception(
                "Trial process group %d was cleaned after an unexpected wait failure, but "
                "its exited lifecycle could not be persisted",
                pgid,
            )
        raise
    finally:
        if status_read is not None:
            with contextlib.suppress(OSError):
                os.close(status_read)
        _unregister(pgid)

    # Retain identity through the Optuna commit crash window. Persist exited only
    # after confirming the whole group is gone.
    # The guardian's own verdict, written before it exited, outranks this account.
    if cleanup_confirmed and (
        unwritten := _record_attempt_exited(
            attempt_dir, attempt_id=attempt_id, ended_by=controller_ending
        )
    ):
        notices.append(unwritten)

    duration = (time.monotonic() if root_exited is None else root_exited) - started
    return ProcessResult(
        return_code=_guardian_return_code(proc) if verdict_code is None else verdict_code,
        timed_out=timed_out,
        pid=pgid,
        duration_seconds=duration,
        failure_reason=failure_reason,
        cleanup_confirmed=cleanup_confirmed,
        timeout_capped_by_wallclock=timeout_capped_by_wallclock,
        notices=tuple(notices),
    )
