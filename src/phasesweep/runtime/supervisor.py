"""Block a trial command until the orchestrator commits its process identity.

Runs standalone under ``python -I -S``, so it may import only the standard library.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import FrameType

# Wire frame constants shared with phasesweep.runtime.process.
_HEADER_LEN = 10
_READY_PID_WIDTH = 10
_READY_TAG = b"R"
_TRAINER_ROOT_EXITED = b"X"
_DESCENDANTS_REAPED = b"D"
_GROUP_POLL_SECONDS = 0.05
_GROUP_MAX_POLL_SECONDS = 0.5
_GROUP_TERM_GRACE_SECONDS = 10.0
# Helpers that watch for their parent's death exit within milliseconds (CPython's
# resource tracker and forkserver exit on pipe end-of-file) or within one 5 s poll
# (an orphaned PyTorch DataLoader worker checks getppid() every
# MP_STATUS_CHECK_INTERVAL). Ten seconds is twice the slowest of them.
_HELPER_SETTLE_SECONDS = 10.0
# The survivor list follows the D byte in one write, kept under the POSIX minimum
# PIPE_BUF of 512 bytes: at most four ASCII entries of 100 characters each.
_SURVIVOR_ENTRY_CHARS = 100
_SURVIVOR_ENTRIES = 4
# prctl(2) option from <linux/prctl.h>.
_PR_SET_CHILD_SUBREAPER = 36
# The lifecycle record both the guardian and the controller write, shared with
# phasesweep.runtime.process like the wire constants above. Its schema version lives in
# phasesweep.formats, which this script cannot import, so the controller passes it in.
ATTEMPT_LIFECYCLE_FILE = "attempt_lifecycle.json"
# The controller cancels a trial at its per-trial timeout with this signal instead of
# SIGTERM, so the guardian can record the timeout apart from a shutdown or a deadline cap.
TIMEOUT_CANCEL_SIGNAL = signal.SIGUSR1
# What a service manager or an ending session sends every process it stops. One that kills the
# trainer root as the guardian's own cancellation arrives is that cancellation reaching the root
# first, not the trainer ending by itself. SIGKILL is left out: an OOM kill is a failure.
_SHUTDOWN_SIGNALS = frozenset({signal.SIGTERM, signal.SIGINT, signal.SIGHUP})
# The endings the guardian itself records as ``ended_by``, spelled as the package's
# ``runtime.process.AttemptEnd`` spells them. Only ``trainer`` carries a return code.
ENDED_BY_TRAINER = "trainer"
ENDED_BY_CANCELLED = "cancelled"
ENDED_BY_TIMED_OUT = "timed_out"
ENDED_BY_NOT_STARTED = "not_started"
# The return code the guardian records, and the controller reports, for a root that exited 0
# but left descendants the guardian had to terminate: the trainer did not finish cleanly.
LEFTOVER_DESCENDANTS_RETURN_CODE = 1
# The launch child writes ``P`` to the exec pipe once it holds the whole launch payload, and
# ``N`` when it fails before ``execve``, so ``P`` alone means the trainer was started.
_PAYLOAD_BYTE = b"P"
_NOT_STARTED_BYTE = b"N"


def write_lifecycle_record(
    path: Path,
    *,
    schema_version: int,
    attempt_id: str,
    state: str,
    ended_by: str | None,
    return_code: int | None,
    cleanup_confirmed: bool | None,
    duration_seconds: float | None,
) -> None:
    """Atomically persist lifecycle evidence from either supervisor or orchestrator.

    :param Path path: Existing attempt directory's lifecycle file.
    :param int schema_version: ``phasesweep.formats.ATTEMPT_LIFECYCLE_SCHEMA_VERSION``.
    :param str attempt_id: Immutable attempt identity.
    :param str state: Allocated, launching, terminating, or exited lifecycle state.
    :param str | None ended_by: How the attempt ended, ``None`` until that is known.
    :param int | None return_code: The trainer root's exit code, only when ``ended_by`` is trainer.
    :param bool | None cleanup_confirmed: Whether the whole group and adopted descendants exited.
    :param float | None duration_seconds: Time to the root's exit, or to cleanup if cancelled.
    :raises OSError: when the record could not be replaced.
    """
    payload = {
        "schema_version": schema_version,
        "attempt_id": attempt_id,
        "state": state,
        "ended_by": ended_by,
        "return_code": return_code,
        "cleanup_confirmed": cleanup_confirmed,
        "duration_seconds": duration_seconds,
    }
    fd, stage = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(stage, path)
        # The record is already visible, and some filesystems refuse a directory fsync outright.
        with contextlib.suppress(OSError):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(stage)


def read_exact(fd: int, size: int) -> bytes | None:
    """Read exactly ``size`` bytes from ``fd``, looping past partial reads.

    :param int fd: File descriptor to read from.
    :param int size: Exact number of bytes required.
    :return bytes | None: The bytes, or ``None`` at end-of-file before ``size`` bytes.
    """
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def encode_launch_payload(cmd: str, env: dict[str, str], cwd: str | None) -> bytes:
    """Encode a trainer launch as a decimal byte length then the UTF-8 JSON body.

    :param str cmd: Shell command the trainer runs with ``/bin/sh``.
    :param dict[str, str] env: Full trainer environment.
    :param str | None cwd: Trainer working directory, or ``None`` to keep the guardian's.
    :return bytes: The framed payload :func:`_read_launch_payload` reads.
    """
    payload: dict[str, str | dict[str, str]] = {"cmd": cmd, "env": env}
    if cwd is not None:
        payload["cwd"] = cwd
    body = json.dumps(payload).encode("utf-8")
    return f"{len(body):0{_HEADER_LEN}d}".encode("ascii") + body


def _read_launch_payload(ack_fd: int) -> tuple[str, dict[str, str], str | None] | None:
    """Read the payload :func:`encode_launch_payload` framed from the acknowledgement pipe.

    :param int ack_fd: Read end of the acknowledgement pipe.
    :return tuple[str, dict[str, str], str | None] | None: ``(cmd, env, cwd)``, or ``None``.
    """
    header = read_exact(ack_fd, _HEADER_LEN)
    if header is None or not header.isdigit():
        return None
    body = read_exact(ack_fd, int(header))
    if body is None:
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    cmd = payload.get("cmd")
    env = payload.get("env")
    cwd = payload.get("cwd")
    if not isinstance(cmd, str) or not isinstance(env, dict):
        return None
    if cwd is not None and (not isinstance(cwd, str) or not cwd):
        return None
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            return None
    return cmd, env, cwd


def has_exited(pid: int, state: str) -> bool:
    """Return whether a process whose ``stat`` reads ``state`` can no longer run.

    A leader ending with ``pthread_exit`` reads ``Z`` while its threads still run, so ``Z`` counts
    only once ``/proc/<pid>/task`` lists the leader alone.

    :param int pid: Process whose ``stat`` was read.
    :param str state: Its one-letter state.
    :return bool: Whether every thread of the process has exited.
    """
    if state == "X":
        return True
    if state != "Z":
        return False
    try:
        with os.scandir(f"/proc/{pid}/task") as tasks:
            return all(task.name == str(pid) for task in tasks)
    except (FileNotFoundError, ProcessLookupError):
        return True
    except OSError:
        return False


def stat_fields(pid: int) -> list[bytes]:
    """Return the fields of ``/proc/<pid>/stat`` after the command name, state first.

    :param int pid: Process whose ``stat`` is read.
    :return list[bytes]: The whitespace-separated fields after the last ``)``.
    :raises FileNotFoundError: when the process has vanished.
    :raises OSError: when the ``stat`` file cannot be read.
    """
    with open(f"/proc/{pid}/stat", "rb") as stat_file:
        data = stat_file.read()
    return data[data.rfind(b")") + 2 :].split()


def group_alive(pgid: int, members: list[int] | None = None) -> bool:
    """Return whether a process group still has a member that can run, or that is unknown.

    :param int pgid: Process group to probe.
    :param list[int] | None members: When given, each live or unreadable member's PID is appended.
    :return bool: ``True`` while a live member exists or absence is uncertain.
    """
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True

    try:
        entries = os.scandir("/proc")
    except OSError:
        return True

    complete = True
    found_member = False
    live_member = False
    with entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                fields = stat_fields(pid)
                state = fields[0].decode("ascii")
                member_pgid = int(fields[2])
            except FileNotFoundError:
                continue
            except (IndexError, OSError, ValueError):
                # getpgid answers without procfs.
                try:
                    if os.getpgid(pid) != pgid:
                        continue
                except ProcessLookupError:
                    continue
                except OSError:
                    complete = False
                    continue
            else:
                if member_pgid != pgid:
                    continue
                found_member = True
                if has_exited(pid, state):
                    continue
            live_member = True
            if members is None:
                return True
            members.append(pid)

    # A group killpg finds but whose members the scan missed or could not read stays alive.
    return live_member or not (found_member and complete)


def _children_remain() -> bool:
    """Reap every exited child of this process and return whether any child is left.

    :return bool: Whether at least one child has not exited.
    """
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return False
        if pid == 0:
            return True


def _adopted_children(root: int) -> list[int]:
    """List this process's children other than the trainer root, from procfs.

    :param int root: The trainer root's PID, which the group scan covers.
    :return list[int]: PIDs whose ``stat`` names this process as their parent.
    """
    guardian = os.getpid()
    children: list[int] = []
    try:
        entries = os.scandir("/proc")
    except OSError:
        return children
    with entries:
        for entry in entries:
            if not entry.name.isdigit() or entry.name == str(root):
                continue
            try:
                parent = int(stat_fields(int(entry.name))[1])
            except (IndexError, OSError, ValueError):
                continue
            if parent == guardian:
                children.append(int(entry.name))
    return children


def _trainer_alive(pgid: int, members: list[int] | None = None, *, adopts: bool) -> bool:
    """Return whether anything the trainer started can still run.

    Check the group first, then the adopted children: a group with no live member cannot gain
    one, and the kernel re-parents a dying process's children before it reads as exited, so no
    process leaves the group unseen between the checks.

    :param int pgid: Trainer process group, which is also the root's PID.
    :param list[int] | None members: When given, live group members and adopted children are added.
    :param bool adopts: Whether this process adopts the trainer's orphaned descendants.
    :return bool: ``True`` while something the trainer started may still run.
    """
    group_lives = group_alive(pgid, members)
    if not adopts:
        return group_lives
    children_alive = _children_remain()
    if children_alive and members is not None:
        members.extend(pid for pid in _adopted_children(pgid) if pid not in members)
    return group_lives or children_alive


def _describe_members(pids: list[int]) -> str:
    """Name surviving group members for the trial's failure reason.

    Only the executable's basename is read, because command arguments can contain credentials.

    :param list[int] pids: Live or unreadable members found by :func:`_trainer_alive`.
    :return str: Up to ``_SURVIVOR_ENTRIES`` entries, then ``+N more``, or ``""`` if empty.
    """
    entries: list[str] = []
    for pid in pids[:_SURVIVOR_ENTRIES]:
        entry = str(pid)
        with contextlib.suppress(OSError):
            executable = Path(os.readlink(f"/proc/{pid}/exe")).name
            name = "".join(char if " " <= char <= "~" else "?" for char in executable)
            room = _SURVIVOR_ENTRY_CHARS - len(entry) - len(" ()")
            if len(name) > room:
                name = name[: room - 3] + "..."
            entry = f"{entry} ({name})"
        entries.append(entry)
    if len(pids) > _SURVIVOR_ENTRIES:
        entries.append(f"+{len(pids) - _SURVIVOR_ENTRIES} more")
    return ", ".join(entries)


def _signal_members(pgid: int, members: list[int], signum: int, signalled: set[int]) -> None:
    """Send ``signum`` once to the trainer group and to each member's own group.

    A member outside the trainer group, such as a rank in its own session, gets its own group
    signalled so its children are reached. The guardian's own group is never signalled.

    :param int pgid: Trainer process group.
    :param list[int] members: Live members found by :func:`_trainer_alive`.
    :param int signum: Signal to send.
    :param set[int] signalled: Groups already sent ``signum``, extended here.
    """
    groups = {pgid}
    for pid in members:
        with contextlib.suppress(OSError):
            groups.add(os.getpgid(pid))
    for group in groups - signalled - {os.getpgrp()}:
        signalled.add(group)
        with contextlib.suppress(OSError):
            os.killpg(group, signum)


def _wait_for_group_exit(
    pgid: int, timeout: float | None, *, adopts: bool, signum: int | None = None
) -> bool:
    """Reap the trainer root while waiting for everything the trainer started to exit.

    :param int pgid: Group led by the guardian's child, which may already be reaped.
    :param float | None timeout: Maximum seconds to wait, or ``None`` for no deadline.
    :param bool adopts: Whether this process adopts the trainer's orphaned descendants.
    :param int | None signum: Signal sent once to each member's group; ``None`` only waits.
    :return bool: ``True`` once nothing the trainer started is left, ``False`` at the deadline.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    poll_seconds = _GROUP_POLL_SECONDS
    signalled: set[int] = set()
    while True:
        # Without procfs, killpg still sees our exited child until it is reaped.
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pgid, os.WNOHANG)
        members: list[int] | None = None if signum is None else []
        if not _trainer_alive(pgid, members, adopts=adopts):
            return True
        if signum is not None and members is not None:
            _signal_members(pgid, members, signum, signalled)
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(poll_seconds)
        poll_seconds = min(poll_seconds * 2, _GROUP_MAX_POLL_SECONDS)


def _reap_remaining_group(pgid: int, *, adopts: bool) -> str | None:
    """Terminate everything the trainer started while retaining inherited leases.

    :param int pgid: Trainer process group being cancelled or surviving its root.
    :param bool adopts: Whether this process adopts the trainer's orphaned descendants.
    :return str | None: ``None`` if no member was left, else the members as named before SIGTERM.
    """
    members: list[int] = []
    if not _trainer_alive(pgid, members, adopts=adopts):
        return None
    survivors = _describe_members(members)

    if _wait_for_group_exit(pgid, _GROUP_TERM_GRACE_SECONDS, adopts=adopts, signum=signal.SIGTERM):
        return survivors

    # There is nobody left upstream to protect this lease after an
    # orchestrator hard exit. If SIGKILL cannot be confirmed,
    # wait without a deadline rather than reopening the GPU to another run.
    _wait_for_group_exit(pgid, None, adopts=adopts, signum=signal.SIGKILL)
    return survivors


def _close_trainer_fds(exec_fd: int) -> None:
    """Close every non-stdio descriptor but the exec pipe before executing trainer code.

    Only open descriptors are closed, because ``os.closerange`` without ``close_range`` costs one
    ``close`` per possible descriptor, minutes at a 2**30 ``RLIMIT_NOFILE``.

    :param int exec_fd: Close-on-exec write end of the exec pipe, kept open to report a failure.
    """
    open_fds: list[int] | None = None
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            fds = [int(name) for name in os.listdir(directory) if name.isdigit()]
        except OSError:
            continue
        # A listing without exec_fd is not this process's (``/dev/fd`` without fdescfs).
        if exec_fd in fds:
            open_fds = fds
            break
    if open_fds is None:
        try:
            max_fd = int(os.sysconf("SC_OPEN_MAX"))
        except (OSError, TypeError, ValueError):
            max_fd = 1_048_576
        os.closerange(3, exec_fd)
        os.closerange(exec_fd + 1, max_fd)
        return
    for fd in open_fds:
        if fd > 2 and fd != exec_fd:
            # The listing's own descriptor is already closed.
            with contextlib.suppress(OSError):
                os.close(fd)


def _run_trainer(ready_fd: int, ack_fd: int, exec_fd: int) -> int:
    """Create the trainer session, cross the launch barrier, and exec it.

    :param int ready_fd: Descriptor used to publish the trainer process identity.
    :param int ack_fd: Descriptor carrying the committed launch payload.
    :param int exec_fd: Close-on-exec write end of the exec pipe, kept open until ``execve``.
    :return int: Error status when setup or ``execve`` fails; success does not return.
    """
    try:
        os.setsid()
    except OSError:
        return 74

    ready_frame = _READY_TAG + f"{os.getpid():0{_READY_PID_WIDTH}d}".encode("ascii")
    try:
        os.write(ready_fd, ready_frame)
    finally:
        os.close(ready_fd)

    try:
        payload = _read_launch_payload(ack_fd)
    finally:
        os.close(ack_fd)
    if payload is None:
        return 75
    os.write(exec_fd, _PAYLOAD_BYTE)
    cmd, env, cwd = payload

    if cwd is not None:
        try:
            os.chdir(cwd)
        except OSError:
            return 76

    # The interpreter ignores these two for itself, an ignored signal survives exec, and a
    # shell cannot restore one it inherited ignored. The trainer gets the defaults a program
    # started from a shell has, so a pipeline in its command ends when its reader does.
    for interpreter_ignored in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(interpreter_ignored, signal.SIG_DFL)
    _close_trainer_fds(exec_fd)
    try:
        os.execve("/bin/sh", ["/bin/sh", "-c", cmd], env)
    except OSError:
        return 77


def _return_child_status(status: int) -> int:
    """Return an exit status or reproduce the trainer root's signal.

    :param int status: Raw wait status returned for the trainer root.
    :return int: Root exit status, signal status if delivery returns, or ``70`` if unrecognized.
    """
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        terminating_signal = os.WTERMSIG(status)
        # SIGKILL and SIGSTOP already have immutable default dispositions;
        # asking signal.signal() to change either one raises EINVAL and would
        # corrupt the trainer's ``-signal`` return code into guardian exit 1.
        if terminating_signal not in {signal.SIGKILL, signal.SIGSTOP}:
            signal.signal(terminating_signal, signal.SIG_DFL)
        os.kill(os.getpid(), terminating_signal)
        return 128 + terminating_signal
    return 70


def _reports_shutdown_signal(status: int) -> bool:
    """Recognize a shutdown signal on the root or reported by its shell.

    A shell can reap the command and exit with 128 plus the signal number before the
    guardian handles the same stop. That code alone never establishes cancellation.

    :param int status: Raw wait status returned for the trainer root.
    :return bool: Whether the status indicates SIGTERM, SIGINT or SIGHUP.
    """
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status) - 128 in _SHUTDOWN_SIGNALS
    return os.WIFSIGNALED(status) and os.WTERMSIG(status) in _SHUTDOWN_SIGNALS


def _cancelled_ending(signum: int | None) -> str:
    """Return the ``ended_by`` a cancellation request records.

    :param int | None signum: The first request's signal, as the guardian recorded it.
    :return str: ``timed_out`` for the per-trial timeout's signal, else ``cancelled``.
    """
    return ENDED_BY_TIMED_OUT if signum == TIMEOUT_CANCEL_SIGNAL else ENDED_BY_CANCELLED


def _wait_for_root(root: int) -> int:
    """Block until the trainer root exits, reaping every other child that exits first.

    A subreaper gains children while the root runs, which would linger as zombies unreaped.

    :param int root: The trainer root, an unreaped child of this process.
    :return int: The root's raw wait status.
    """
    while True:
        pid, status = os.waitpid(-1, 0)
        if pid == root:
            return status


def _become_subreaper() -> bool:
    """Make the trainer's orphaned descendants re-parent to this process.

    Ranks a launcher started in their own sessions would otherwise re-parent to init and outlive
    the lease. Adoption is skipped when ``/proc`` cannot be listed, since an unfindable process
    cannot be signalled.

    :return bool: Whether the kernel accepted ``PR_SET_CHILD_SUBREAPER``.
    """
    if sys.platform != "linux":
        return False
    try:
        with os.scandir("/proc"):
            pass
        import ctypes

        result = ctypes.CDLL(None).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    except (AttributeError, ImportError, OSError):
        return False
    return isinstance(result, int) and result == 0


def main(argv: list[str] | None = None) -> int:
    """Fork a blocked trainer and guard its whole process group.

    :param list[str] | None argv: Launch descriptors and attempt details from the controller.
    :return int: ``64`` bad argv, ``75`` bad payload, ``76`` bad cwd, else the root's status.
    """
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 6:
        return 64
    ready, ack, attempt_dir, attempt_id, started, schema = args
    ready_fd, ack_fd = int(ready), int(ack)
    lifecycle_path = Path(attempt_dir) / ATTEMPT_LIFECYCLE_FILE
    schema_version = int(schema)
    adopts = _become_subreaper()
    cancel_signals = {signal.SIGTERM, TIMEOUT_CANCEL_SIGNAL}

    # A cancellation request must wait until the guardian can preserve its intent.
    signal.pthread_sigmask(signal.SIG_SETMASK, cancel_signals)
    # Both ends close on exec. The child keeps the write end open until ``execve``, writes one
    # byte when it holds its payload and another when setup fails (read after the root exits), so a
    # trainer that itself exits 75 is not read as unstarted.
    exec_read, exec_write = os.pipe()

    child_pid = os.fork()
    if child_pid == 0:
        status = 70
        try:
            signal.pthread_sigmask(signal.SIG_SETMASK, set())
            status = _run_trainer(ready_fd, ack_fd, exec_write)
        finally:
            with contextlib.suppress(OSError):
                os.write(exec_write, _NOT_STARTED_BYTE)
            os._exit(status)
    os.close(exec_write)
    os.set_blocking(exec_read, False)

    # cancel() reaps a root that had already exited and leaves its wait status here.
    reaped_root_status: int | None = None
    # The first cancellation request, kept after the root exits for the verdict to weigh.
    cancel_signum: int | None = None

    def cancel(signum: int, _frame: FrameType | None) -> None:
        """Interrupt supervision while the trainer root still runs, and record the request.

        A request that finds the root exited interrupts nothing: the root is reaped here, since
        ``os.waitid`` is missing on macOS before Python 3.13, and ``main`` ends its wait and
        decides from the root's status whether the request still ends the attempt.

        :param int signum: Cancellation request delivered to the guardian.
        :param FrameType | None _frame: Unused signal frame.
        :raises ChildProcessError: when the root had exited and is reaped here, its status kept.
        :raises SystemExit: when a running root needs durably recorded cancellation.
        """
        nonlocal reaped_root_status, cancel_signum
        for cancel_signal in cancel_signals:
            signal.signal(cancel_signal, signal.SIG_IGN)
        cancel_signum = signum
        try:
            reaped_pid, wait_status = os.waitpid(child_pid, os.WNOHANG)
        except ChildProcessError:
            return  # main() has just reaped the exited root.
        if reaped_pid == child_pid:
            reaped_root_status = wait_status
            raise ChildProcessError(f"trainer root {child_pid} was reaped by cancel()")
        raise SystemExit(128 + signum)

    def record_cancel(signum: int, _frame: FrameType | None) -> None:
        """Record a cancellation request that arrives after a shutdown signal killed the root.

        :param int signum: Cancellation request delivered to the guardian.
        :param FrameType | None _frame: Unused signal frame.
        """
        nonlocal cancel_signum
        if cancel_signum is None:
            cancel_signum = signum

    for cancel_signal in cancel_signals:
        signal.signal(cancel_signal, cancel)

    # The guardian is outside the trainer's new session and
    # process group. Group-directed SIGKILL can therefore never release its
    # inherited GPU leases before every trainer descendant is confirmed gone.
    os.close(ack_fd)
    # How a cancellation ended the attempt; ``None`` while the root ended by itself.
    cancelled_as: str | None = None
    # A root that exits by itself ends the trial's time; the settle and cleanup after it
    # are teardown. A cancelled trial's time runs on to its confirmed cleanup.
    root_exited: float | None = None
    try:
        try:
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, set())
                status = _wait_for_root(child_pid)
            except ChildProcessError:
                # cancel() reaped the exited root and ended this wait.
                if reaped_root_status is None:
                    raise
                status = reaped_root_status
            root_exited = time.monotonic()
            # Once the root has exited, cancellation no longer applies: the settle
            # and the verdict below run to completion, keeping a finished result.
            # A root killed by a shutdown signal has no result to keep. A service manager
            # or an ending session signals every process at once, so the root can die before
            # this guardian handles its own request; requests stay recorded until the verdict.
            for cancel_signal in cancel_signals:
                if _reports_shutdown_signal(status):
                    signal.signal(cancel_signal, record_cancel)
                else:
                    signal.signal(cancel_signal, signal.SIG_IGN)
        except SystemExit:
            cancelled_as = _cancelled_ending(cancel_signum)
            try:
                write_lifecycle_record(
                    lifecycle_path,
                    schema_version=schema_version,
                    attempt_id=attempt_id,
                    state="terminating",
                    ended_by=cancelled_as,
                    return_code=None,
                    cleanup_confirmed=False,
                    duration_seconds=None,
                )
            except OSError:
                # Without durable intent, retain the lease and let the trainer finish; it
                # then ends by itself, and the record says so.
                cancelled_as = cancel_signum = None
                status = _wait_for_root(child_pid)
                root_exited = time.monotonic()
                _wait_for_group_exit(child_pid, None, adopts=adopts)
            else:
                _reap_remaining_group(child_pid, adopts=adopts)
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(child_pid, 0)
                status = signal.SIGTERM
        with contextlib.suppress(OSError):
            os.write(ready_fd, _TRAINER_ROOT_EXITED)
        if cancelled_as is None:
            # Helpers that watch for their parent's death exit by themselves; only a
            # member still running after the settle is the trainer's leak. The settle
            # follows a nonzero exit too, so a crash keeps its own failure reason.
            _wait_for_group_exit(child_pid, _HELPER_SETTLE_SECONDS, adopts=adopts)
        survivors = _reap_remaining_group(child_pid, adopts=adopts)
        if survivors is not None:
            with contextlib.suppress(OSError):
                os.write(ready_fd, _DESCENDANTS_REAPED + survivors.encode("ascii", "replace"))
            # A closed pipe is expected after an orchestrator hard exit: there
            # is no parent left to consume the diagnostic, but cleanup continues.
        if cancelled_as is None and cancel_signum is not None and _reports_shutdown_signal(status):
            # The request and the root's shutdown signal are one cancellation; the verdict is
            # the one this guardian writes when its handler wins the race.
            cancelled_as = _cancelled_ending(cancel_signum)
            status = signal.SIGTERM
            root_exited = None
        ended_by = cancelled_as
        return_code: int | None = None
        # A launch the controller aborted before delivering its payload is a launch
        # failure even when the abort's cancellation reached this guardian first: an
        # interruption is owed a rerun, and scheduling must not decide which one it is.
        # Every write end is gone once the root is reaped, so the read cannot block; a
        # child killed while awaiting its payload wrote nothing and reads as not started.
        try:
            payload_started = os.read(exec_read, 2) == _PAYLOAD_BYTE
        except OSError:
            payload_started = True
        if not payload_started:
            ended_by = ENDED_BY_NOT_STARTED
        elif ended_by is None:
            ended_by = ENDED_BY_TRAINER
            return_code = os.waitstatus_to_exitcode(status)
            # Descendant cleanup is a failed trial even when its root returned zero.
            if survivors is not None and return_code == 0:
                return_code = LEFTOVER_DESCENDANTS_RETURN_CODE
        ended = time.monotonic() if root_exited is None else root_exited
        with contextlib.suppress(OSError):
            write_lifecycle_record(
                lifecycle_path,
                schema_version=schema_version,
                attempt_id=attempt_id,
                state="exited",
                ended_by=ended_by,
                return_code=return_code,
                cleanup_confirmed=True,
                duration_seconds=ended - float(started),
            )
        return _return_child_status(status)
    finally:
        os.close(ready_fd)
        os.close(exec_read)


if __name__ == "__main__":
    raise SystemExit(main())
