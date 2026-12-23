"""Process-group probes, termination, and stale trial cleanup."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard

from phasesweep.errors import ForeignPidNamespaceError
from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION
from phasesweep.runtime import supervisor as _supervisor
from phasesweep.runtime.darwin import ProcessInfo, read_boot_session_uuid, read_process_info
from phasesweep.runtime.json import strict_json_loads, versioned_object

# Process supervision logs on one channel, whichever module does the work.
log = logging.getLogger("phasesweep.runtime.process")

_KILL_GRACE_SECONDS = 10.0
# Room past a guardian's helper settle and SIGTERM grace for its poll overshoot and procfs
# scans, which a loaded machine stretches to over a second.
_GUARDIAN_EXIT_MARGIN_SECONDS = 5.0
PROCESS_IDENTITY_FILE = "process_identity.json"

#: The kernel constant ``PROC_PID_INIT_INO``: the ``ns/pid`` link text of the
#: initial PID namespace, fixed since Linux 3.8. That namespace is never freed.
INITIAL_PID_NAMESPACE_LINK = "pid:[4026531836]"
#: Namespace identity: ``ns/pid`` inode text plus ``@`` and its PID 1 start
#: time. The pair distinguishes namespace-inode reuse within one boot.
_PID_NAMESPACE_PATTERN = re.compile(r"pid:\[[1-9][0-9]*\]@(?:0|[1-9][0-9]*)")
_PROC = Path("/proc")
#: The step of a foreign-namespace refusal met inside a sandbox. The processes were recorded on
#: the host or in another sandbox, and only the host's initial namespace can prove either gone.
FOREIGN_NAMESPACE_STEP = "Run the same command from a host shell."
#: Where :func:`read_pid_namespace` succeeds: ``/proc`` is this process's own and PID 1 is
#: readable, which a sandbox sharing the host's ``/proc`` or a ``hidepid`` mount prevents.
READABLE_PID_NAMESPACE_STEP = (
    "Run PhaseSweep from a host shell, or from a sandbox that mounts its own `/proc` "
    "(bubblewrap: `--proc /proc`); where `/proc` uses `hidepid`, exempt the operator through "
    "its `gid=` option."
)


@dataclass(frozen=True)
class StaleProcessIdentity:
    """Durable identity of one launched trial process group and its lease guardian."""

    schema_version: int
    attempt_id: str
    pid: int
    pgid: int
    proc_starttime: int | None
    boot_id: str | None
    pid_namespace: str
    guardian_pid: int
    guardian_starttime: int | None


def read_boot_id() -> str | None:
    """Return this Linux or macOS boot's identity, or unknown when unreadable."""
    if sys.platform == "darwin":
        return read_boot_session_uuid()
    try:
        boot_id_file = _PROC / "sys" / "kernel" / "random" / "boot_id"
        value = boot_id_file.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    return value or None


def identity_from_earlier_boot(boot_id: str | None, current_boot_id: str | None) -> bool:
    """Return whether known, different boot IDs prove the recorded process gone.

    :param str | None boot_id: Boot identity recorded when the process launched.
    :param str | None current_boot_id: This boot's identity, from :func:`read_boot_id`.
    :return bool: Whether both boot ids are known and differ.
    """
    return boot_id is not None and current_boot_id is not None and boot_id != current_boot_id


def is_pid_namespace(value: object) -> TypeGuard[str]:
    """Return whether ``value`` is a PID namespace as phasesweep records it.

    :param object value: Candidate namespace identity.
    :return bool: Whether it is ``darwin`` or ``pid:[<inode>]@<start>``.
    """
    return isinstance(value, str) and (
        value == "darwin" or _PID_NAMESPACE_PATTERN.fullmatch(value) is not None
    )


def _pid_namespace_link(pid_namespace: str) -> str:
    """Return the ``ns/pid`` link text that names a recorded namespace's inode.

    :param str pid_namespace: Namespace as :func:`read_pid_namespace` records it.
    :return str: Its ``pid:[<inode>]`` part.
    """
    return pid_namespace.partition("@")[0]


def read_pid_namespace() -> str | None:
    """Return the PID namespace this process's PID numbers belong to.

    ``/proc`` is trusted only when ``/proc/self`` names this process's own PID; the start time
    of its PID 1 keeps a reused inode from naming a namespace that has ended.

    :return str | None: ``darwin``, ``pid:[<inode>]@<PID 1 start>``, or ``None`` when unreadable.
    """
    if sys.platform == "darwin":
        return "darwin"
    try:
        if os.readlink(_PROC / "self") != str(os.getpid()):
            return None
        link = os.readlink(_PROC / "self" / "ns" / "pid")
    except OSError:
        return None
    init = process_info(1)
    if init is None:
        return None
    value = f"{link}@{init.starttime}"
    return value if is_pid_namespace(value) else None


def in_initial_pid_namespace() -> bool:
    """Return whether this process runs in the host's PID space.

    :return bool: Whether this is macOS's host space or Linux's initial namespace.
    """
    current = read_pid_namespace()
    return current == "darwin" or (
        current is not None and _pid_namespace_link(current) == INITIAL_PID_NAMESPACE_LINK
    )


def same_pid_namespace(pid_namespace: str) -> bool:
    """Return whether PIDs recorded in ``pid_namespace`` can be probed from this process.

    :param str pid_namespace: Namespace recorded with the process identity.
    :return bool: Whether this process is in that namespace.
    """
    current = read_pid_namespace()
    return current is not None and current == pid_namespace


def group_members_command(pgid: str) -> str:
    """Render the ``pgrep`` command that lists every live member of a process group.

    A group outlives its leader while any child remains, so it is listed by its number.

    :param str pgid: The recorded process group, or a placeholder for the reader to fill in.
    :return str: The command, in backticks, for a refusal's remedy.
    """
    return f"`pgrep -a -g {pgid}`"


def recorded_process_check(identity_location: str, entry: str = "the entry file") -> str:
    """Word the manual check of a recorded trial process and the deletion it makes safe.

    The recorded group number means something only in the PID namespace the sweep ran in, so
    a host shell's listing answers for a sandbox-recorded group only once that sandbox ended.

    :param str identity_location: Path or description of where ``process_identity.json`` is.
    :param str entry: The registry entry to delete, as a path or ``the entry file``.
    :return str: The step to read the group, list its members and then delete the entry.
    """
    return (
        f"Read pgid from {identity_location} and run {group_members_command('<pgid>')} where "
        "the sweep ran, in a host shell or inside its sandbox; a sandbox that has ended left no "
        f"process. Once it lists none, delete {entry}."
    )


def recorded_process_blockers(
    pid_namespace: str, *, processes: Mapping[int, int | None], pgids: Collection[int]
) -> tuple[int, ...] | None:
    """List what keeps recorded processes in another PID namespace from being proven gone.

    Only the host's initial PID namespace can make this proof. A candidate whose namespace
    link is hidden, as a browser sandbox's is, is told apart from a recorded process by its
    start time, which also settles the group it leads; a member that matches only a recorded
    group has none to compare and still blocks. Processes that escaped their recorded group
    stay unseen.

    :param str pid_namespace: Namespace the processes were recorded in.
    :param Mapping[int, int | None] processes: Recorded PIDs, numbered in that namespace, each
        with its recorded start time, or ``None`` when none was recorded.
    :param Collection[int] pgids: Recorded process groups, numbered in that namespace.
    :return tuple[int, ...] | None: ``None`` when no candidate remains, else the host PIDs that
        may be recorded processes, empty when this process cannot check them at all.
    """
    if not in_initial_pid_namespace():
        return ()
    link = _pid_namespace_link(pid_namespace)
    if link == INITIAL_PID_NAMESPACE_LINK:
        # That namespace is never freed, so a differing PID 1 start time means
        # the identity was recorded under another clock (a time namespace).
        return ()
    try:
        entries = tuple(_PROC.iterdir())
    except OSError:
        return ()
    blockers = sorted(
        int(entry.name)
        for entry in entries
        if entry.name.isdigit() and _may_be_recorded_process(entry, link, processes, pgids)
    )
    return tuple(blockers) or None


def foreign_process_refusal(subject: str, blockers: tuple[int, ...]) -> tuple[str, str | None]:
    """Word the refusal to act on processes recorded in another PID namespace.

    :param str subject: What started them, such as ``Trial 3 of phase 'lr'`` or ``Run <id>``.
    :param tuple[int, ...] blockers: What :func:`recorded_process_blockers` found.
    :return tuple[str, str | None]: The fact, and the step inside a sandbox: only the host can
        check them.
    """
    if blockers:
        named = ", ".join(map(str, blockers))
        return (
            f"{subject} was started in a sandbox; host processes {named} may still belong to it.",
            None,
        )
    return (
        f"{subject} was started in another sandbox or on the host, so its processes cannot be "
        "checked from here.",
        None if in_initial_pid_namespace() else FOREIGN_NAMESPACE_STEP,
    )


def _may_be_recorded_process(
    entry: Path, link: str, processes: Mapping[int, int | None], pgids: Collection[int]
) -> bool:
    """Return whether one ``/proc`` entry may be a recorded process of another namespace.

    :param Path entry: ``/proc/<pid>`` directory of the initial namespace's procfs.
    :param str link: ``ns/pid`` link text of the recorded namespace.
    :param Mapping[int, int | None] processes: Recorded PIDs, numbered in that namespace, with
        their recorded start times.
    :param Collection[int] pgids: Recorded process groups, numbered in that namespace.
    :return bool: Whether the entry is a candidate neither its start time nor its namespace
        link rules out.
    """
    try:
        status = (entry / "status").read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True
    levels = {
        key: [int(number) for number in value.split()]
        for key, _, value in (line.partition(":") for line in status.splitlines())
        if key in {"NSpid", "NSpgid"}
    }
    nspid, nspgid = levels.get("NSpid", []), levels.get("NSpgid", [])
    if len(nspid) < 2:
        return False
    # The innermost level numbers the process as its own namespace does, as the record does.
    number, group = nspid[-1], nspgid[-1]
    # A recorded start time tells a process that only shares the recorded number apart; a
    # recorded group has no start time to compare, so a member of that number still blocks.
    same_process = number in processes and (
        processes[number] is None or _entry_starttime(entry) in (None, processes[number])
    )
    # A group leader carries its group's number, which the kernel reuses only once the group
    # is empty, so a leader ruled out as the recorded process leads a different group.
    same_group = group in pgids and (group != number or number not in processes)
    if not (same_process or same_group):
        return False
    try:
        return os.readlink(entry / "ns" / "pid") == link
    except (FileNotFoundError, ProcessLookupError):
        return entry.exists()
    except OSError:
        return True


def _entry_starttime(entry: Path) -> int | None:
    """Read one ``/proc`` entry's start time, which ``stat`` shows even for a hidden namespace.

    :param Path entry: ``/proc/<pid>`` directory of the initial namespace's procfs.
    :return int | None: Clock ticks since boot, or ``None`` when unreadable.
    """
    try:
        data = (entry / "stat").read_bytes()
        return int(data[data.rfind(b")") + 2 :].split()[19])
    except (IndexError, OSError, ValueError):
        return None


def process_info(pid: int) -> ProcessInfo | None:
    """Read the state, process group and start time of one process on Linux or macOS.

    :param int pid: Process to inspect.
    :return ProcessInfo | None: Its information, or ``None`` when unreadable.
    """
    if sys.platform == "darwin":
        return read_process_info(pid)
    try:
        fields = _supervisor.stat_fields(pid)
        return ProcessInfo(
            starttime=int(fields[19]), pgrp=int(fields[2]), state=fields[0].decode("ascii")
        )
    except (IndexError, OSError, ValueError):
        return None


def read_proc_starttime(pid: int) -> int | None:
    """Read the kernel's start time of a process, which with its PID identifies it in one boot.

    :param int pid: The process ID to inspect.
    :return int | None: Clock ticks on Linux, epoch microseconds on macOS, or ``None``.
    """
    info = process_info(pid)
    return None if info is None else info.starttime


def is_pid_alive(pid: int) -> bool:
    """Check whether a PID exists.

    :param int pid: The process ID to probe via ``kill(pid, 0)``.
    :return bool: Whether the PID exists, including when another user owns it.
    """
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user


def is_same_live_process(pid: int | None, saved_starttime: int | None) -> bool:
    """Return whether a PID identifies the same process, which has not exited.

    :param int | None pid: Process identifier, if one was recorded.
    :param int | None saved_starttime: Recorded kernel process start time.
    :return bool: Whether the identity still names a process that can run.
    """
    if pid is None or not is_pid_alive(pid):
        return False
    info = process_info(pid)
    if saved_starttime is not None and (info is None or info.starttime != saved_starttime):
        return False
    return info is None or not _supervisor.has_exited(pid, info.state)


def reap_child(pid: int) -> None:
    """Reap one child if it has exited, without blocking.

    :param int pid: PID of a runner this process spawned.
    """
    with contextlib.suppress(OSError):
        os.waitpid(pid, os.WNOHANG)


def read_stale_process_identity(
    attempt_dir: Path,
    *,
    expected_attempt_id: str,
) -> StaleProcessIdentity:
    """Load and validate the atomic identity for a possibly-stale trial.

    :param Path attempt_dir: Attempt directory containing ``process_identity.json``.
    :param str expected_attempt_id: Attempt identity stored on the Optuna trial.
    :raises ValueError: When the record is missing, unreadable, malformed, partial, or of another
        schema or attempt.
    :return StaleProcessIdentity: A complete, attempt-bound identity.
    """
    path = attempt_dir / PROCESS_IDENTITY_FILE
    try:
        return _validated_process_identity(
            versioned_object(
                strict_json_loads(path.read_text(encoding="utf-8")),
                record="the record",
                version=PROCESS_IDENTITY_SCHEMA_VERSION,
            ),
            expected_attempt_id,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} cannot be read: {exc}") from exc


def _validated_process_identity(
    payload: Mapping[str, object], expected_attempt_id: str
) -> StaleProcessIdentity:
    """Validate the fields of a decoded process identity.

    :param Mapping[str, object] payload: The decoded record.
    :param str expected_attempt_id: Attempt identity stored on the Optuna trial.
    :raises ValueError: When a field is missing or invalid, or names another attempt.
    :return StaleProcessIdentity: A complete, attempt-bound identity.
    """
    required_fields = {
        "attempt_id",
        "pid",
        "pgid",
        "proc_starttime",
        "boot_id",
        "pid_namespace",
        "guardian_pid",
        "guardian_starttime",
    }
    if missing := sorted(required_fields.difference(payload)):
        raise ValueError(f"field {missing[0]!r} is missing")
    attempt_id = payload.get("attempt_id")
    if attempt_id != expected_attempt_id:
        raise ValueError("belongs to another attempt")

    def positive_int(field: str) -> int:
        """Validate and return one required positive-int identity field.

        :param str field: Name of the identity field to read, also used in the error message.
        :raises ValueError: When the field is missing, not a non-bool ``int``, or not positive.
        :return int: The field's value.
        """
        value = payload.get(field)
        if type(value) is not int or value <= 0:
            raise ValueError(f"field {field!r} is invalid")
        return value

    proc_starttime = None if payload["proc_starttime"] is None else positive_int("proc_starttime")
    guardian_pid = positive_int("guardian_pid")
    guardian_starttime = (
        None if payload["guardian_starttime"] is None else positive_int("guardian_starttime")
    )
    pid, pgid = positive_int("pid"), positive_int("pgid")
    if guardian_pid in {pid, pgid}:
        raise ValueError("field 'guardian_pid' is invalid")
    boot_id = payload.get("boot_id")
    if boot_id is not None and (not isinstance(boot_id, str) or not boot_id):
        raise ValueError("field 'boot_id' is invalid")
    pid_namespace = payload.get("pid_namespace")
    if not is_pid_namespace(pid_namespace):
        raise ValueError("field 'pid_namespace' is invalid")
    return StaleProcessIdentity(
        schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
        attempt_id=attempt_id,
        pid=pid,
        pgid=pgid,
        proc_starttime=proc_starttime,
        boot_id=boot_id,
        pid_namespace=pid_namespace,
        guardian_pid=guardian_pid,
        guardian_starttime=guardian_starttime,
    )


@dataclass(frozen=True)
class StaleProcessDecision:
    """One read-only cleanup decision, shared by inspection and termination."""

    action: Literal["gone", "guardian", "terminate", "refuse"]
    pgid: int | None = None


def stale_trial_process_decision(
    identity: StaleProcessIdentity, *, subject: str
) -> StaleProcessDecision:
    """Decide whether a guardian owns cleanup or the recorded trial group needs it.

    :param StaleProcessIdentity identity: Attempt-bound durable process identity.
    :param str subject: How a refusal names what started the processes.
    :raises ForeignPidNamespaceError: When another namespace's processes cannot be proven absent.
    :return StaleProcessDecision: Current action and, for ``terminate``, the group it signals.
    """
    current_boot_id = read_boot_id()
    if identity_from_earlier_boot(identity.boot_id, current_boot_id):
        return StaleProcessDecision("gone")
    if not same_pid_namespace(identity.pid_namespace):
        blockers = recorded_process_blockers(
            identity.pid_namespace,
            processes={
                identity.pid: identity.proc_starttime,
                identity.guardian_pid: identity.guardian_starttime,
            },
            pgids=(identity.pgid, identity.guardian_pid),
        )
        if blockers is None:
            return StaleProcessDecision("gone")
        fact, step = foreign_process_refusal(subject, blockers)
        raise ForeignPidNamespaceError(fact, remediation=step)
    if identity.boot_id is None or current_boot_id is None:
        return StaleProcessDecision("refuse")
    guardian = _stale_guardian_state(identity)
    if guardian == "unknown":
        return StaleProcessDecision("refuse")
    if guardian == "alive":
        return StaleProcessDecision("guardian")
    if identity.proc_starttime is None:
        return StaleProcessDecision("refuse")
    return _stale_group_decision(identity.pid, identity.proc_starttime, pgid=identity.pgid)


def cleanup_stale_trial_process(
    identity: StaleProcessIdentity,
    *,
    subject: str,
    before_terminate: Callable[[], None] | None = None,
    guardian_completed: Callable[[], bool] | None = None,
) -> bool:
    """Clean up a stale trial's processes as :func:`stale_trial_process_decision` decides.

    :param StaleProcessIdentity identity: Attempt-bound durable process identity.
    :param str subject: How a refusal names what started the processes.
    :param Callable[[], None] | None before_terminate: Record intent before signalling a live group.
    :param Callable[[], bool] | None guardian_completed: Read the guardian's verdict after it exits.
    :raises ForeignPidNamespaceError: When another namespace's processes cannot be proven absent.
    :return bool: Whether cleanup is confirmed; unsafe identities remain untouched.
    """
    decision = stale_trial_process_decision(identity, subject=subject)
    if decision.action != "guardian":
        return _apply_stale_process_decision(
            decision, grace_seconds=_KILL_GRACE_SECONDS, before_terminate=before_terminate
        )
    # The guardian alone knows if its root is still running. It saves cancellation
    # before signalling a live root and preserves a finished root's verdict.
    if not _stop_stale_guardian(identity):
        return False
    return guardian_completed is None or guardian_completed()


def _stale_guardian_state(identity: StaleProcessIdentity) -> Literal["alive", "gone", "unknown"]:
    """Check the guardian's birth and group ownership in the verified namespace and boot.

    :param StaleProcessIdentity identity: Identity recorded before the payload crossed.
    :return Literal["alive", "gone", "unknown"]: Whether the guardian lives, is gone, or is unknown.
    """
    pid = identity.guardian_pid
    info = process_info(pid)
    if info is None:
        return "unknown" if is_pid_alive(pid) else "gone"
    if _supervisor.has_exited(pid, info.state) or (
        identity.guardian_starttime is not None and info.starttime != identity.guardian_starttime
    ):
        return "gone"
    if identity.guardian_starttime is None or info.pgrp != pid:
        return "unknown"
    return "alive"


def _stop_stale_guardian(identity: StaleProcessIdentity) -> bool:
    """Ask the original guardian to settle and wait for its bounded cleanup window.

    A pidfd pins the Linux signal target while its birth is rechecked, so PID reuse cannot
    redirect the signal.

    :param StaleProcessIdentity identity: The same-boot, same-namespace attempt identity.
    :return bool: Whether the guardian exited and its completion record can be examined.
    """
    pid = identity.guardian_pid
    pidfd = None
    try:
        if (
            sys.platform == "linux"
            and hasattr(os, "pidfd_open")
            and hasattr(signal, "pidfd_send_signal")
        ):
            try:
                pidfd = os.pidfd_open(pid)
            except OSError as exc:
                # Python can expose pidfd_open while the running kernel predates it.
                if exc.errno != errno.ENOSYS:
                    raise
        state = _stale_guardian_state(identity)
        if state != "alive":
            return state == "gone"
        if pidfd is None:
            os.kill(pid, signal.SIGTERM)
        else:
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except OSError as exc:
        log.debug("Could not request cleanup from lease guardian PID %d: %s", pid, exc)
        return False
    finally:
        if pidfd is not None:
            os.close(pidfd)
    deadline = time.monotonic() + guardian_exit_timeout()
    # On macOS, an exiting guardian's snapshot can vanish before its PID is reaped.
    while (state := _stale_guardian_state(identity)) != "gone" and time.monotonic() < deadline:
        time.sleep(0.05)
    return state == "gone"


def _apply_stale_process_decision(
    decision: StaleProcessDecision,
    *,
    grace_seconds: float,
    before_terminate: Callable[[], None] | None = None,
) -> bool:
    """Apply a freshly probed cleanup decision.

    :param StaleProcessDecision decision: Current process evidence and signal target.
    :param float grace_seconds: SIGTERM grace before SIGKILL.
    :param Callable[[], None] | None before_terminate: Persist intent before sending a signal.
    :return bool: Whether the group is confirmed gone.
    """
    if decision.action != "terminate":
        return decision.action == "gone"
    assert decision.pgid is not None
    if before_terminate is not None:
        before_terminate()
    return _terminate_process_groups((decision.pgid,), grace_seconds=grace_seconds)[decision.pgid]


def guardian_exit_timeout() -> float:
    """Return how long the controller waits for a guardian whose trainer root has exited.

    A cancellation does not cut such a guardian's helper settle short; it waits out the settle,
    then gives survivors its SIGTERM grace.

    :return float: The helper settle plus the SIGTERM grace plus the margin, in seconds.
    """
    return (
        _supervisor._HELPER_SETTLE_SECONDS
        + _supervisor._GROUP_TERM_GRACE_SECONDS
        + _GUARDIAN_EXIT_MARGIN_SECONDS
    )


def _terminate_process_groups(
    pgids: tuple[int, ...],
    *,
    grace_seconds: float,
    guardians: Mapping[int, subprocess.Popen[bytes]] | None = None,
    cancel_signal: int = signal.SIGTERM,
) -> dict[int, bool]:
    """Stop process groups, delegating each guarded group to its live guardian.

    :param tuple[int, ...] pgids: Target process groups.
    :param float grace_seconds: Shared wait before SIGKILL, in seconds.
    :param Mapping[int, subprocess.Popen[bytes]] | None guardians: Each guarded group's guardian.
    :param int cancel_signal: Signal a live guardian receives; it records how the attempt ended.
    :return dict[int, bool]: Per group, whether it and its guardian are confirmed gone.
    """
    confirmed: dict[int, bool] = {}
    guarded = dict(guardians or {})

    def group_alive(pgid: int) -> bool:
        """Probe a group, reaping it first on macOS, where an owned zombie keeps it visible.

        :param int pgid: Process group to probe.
        :return bool: Whether a member may still run.
        """
        if sys.platform == "darwin":
            reap_child(pgid)
        return _supervisor.group_alive(pgid)

    def guardian_alive(pgid: int) -> bool:
        """Return whether the group's guardian runs, without waiting on its process handle.

        :param int pgid: Guarded process group.
        :return bool: Whether its guardian has not exited.
        """
        guardian = guarded.get(pgid)
        return (
            guardian is not None
            and guardian.poll() is None
            and _supervisor.group_alive(guardian.pid)
        )

    def signal_group(pgid: int, signum: int) -> bool:
        """Send ``signum`` to a group, or a SIGTERM's cancellation to its live guardian.

        :param int pgid: Process group to stop.
        :param int signum: SIGTERM or SIGKILL.
        :return bool: Whether the group still needs watching; otherwise its verdict is set.
        """
        guardian = guarded.get(pgid)
        try:
            if signum == signal.SIGTERM and guardian is not None and guardian_alive(pgid):
                guardian.send_signal(cancel_signal)
                if guardian_alive(pgid):
                    return True
            guarded.pop(pgid, None)
            if signum == signal.SIGKILL:
                if not group_alive(pgid):
                    confirmed[pgid] = True
                    return False
                log.info("process group %d is still running; sending SIGKILL", pgid)
            os.killpg(pgid, signum)
        except ProcessLookupError:
            confirmed[pgid] = not group_alive(pgid)
            return False
        except OSError:
            log.info("process group %d could not be confirmed gone", pgid)
            confirmed[pgid] = False
            return False
        return True

    def watch(groups: list[int], seconds: float, signum: int) -> list[int]:
        """Poll groups until each is confirmed gone or ``seconds`` pass.

        :param list[int] groups: Groups already signalled.
        :param float seconds: How long to watch.
        :param int signum: Signal a group gets when its guardian exits while watched.
        :return list[int]: Groups still alive at the deadline.
        """
        deadline = time.monotonic() + seconds
        while groups and time.monotonic() < deadline:
            alive = []
            for pgid in groups:
                if pgid in guarded and not guardian_alive(pgid) and not signal_group(pgid, signum):
                    continue
                if group_alive(pgid) or guardian_alive(pgid):
                    alive.append(pgid)
                else:
                    confirmed[pgid] = True
            groups = alive
            if groups:
                time.sleep(0.1)
        return groups

    pending = watch(
        [pgid for pgid in pgids if signal_group(pgid, signal.SIGTERM)],
        grace_seconds,
        signal.SIGTERM,
    )
    survivors = [
        pgid for pgid in pending if guardian_alive(pgid) or signal_group(pgid, signal.SIGKILL)
    ]
    # A guardian whose root exited as the request arrived does not cut its own settle and
    # grace short for it.
    kill_window = 2.0
    if any(pgid in guarded for pgid in survivors):
        kill_window = max(kill_window, guardian_exit_timeout() - grace_seconds)
    for pgid in watch(survivors, kill_window, signal.SIGKILL):
        log.info("process group %d could not be confirmed gone", pgid)
        confirmed[pgid] = False
    return confirmed


def kill_stale_group(
    pid: int | None,
    saved_starttime: int | None,
    *,
    pgid: int | None = None,
    grace_seconds: float = _KILL_GRACE_SECONDS,
) -> bool:
    """Terminate a stale group in this PID namespace, only when its identity is safe to signal.

    :param int | None pid: Recorded root PID.
    :param int | None saved_starttime: Recorded root start time; without it nothing is signalled.
    :param int | None pgid: Recorded process group.
    :param float grace_seconds: Seconds between SIGTERM and SIGKILL.
    :return bool: Whether the group is confirmed gone, or nothing needed cleaning.
    """
    return _apply_stale_process_decision(
        _stale_group_decision(pid, saved_starttime, pgid=pgid), grace_seconds=grace_seconds
    )


def _stale_group_decision(
    pid: int | None, saved_starttime: int | None, *, pgid: int | None
) -> StaleProcessDecision:
    """Resolve a signal target inside an already verified PID namespace.

    The live root's own group is the target; once the root exited or its PID is reused, the
    recorded group is, unless a process of another birth now leads it.

    :param int | None pid: Recorded process leader.
    :param int | None saved_starttime: Recorded leader birth time.
    :param int | None pgid: Recorded process group.
    :return StaleProcessDecision: Absence, refusal, or the safe signal target.
    """
    gone, refuse = StaleProcessDecision("gone"), StaleProcessDecision("refuse")
    if saved_starttime is None:
        if (pid is not None and is_pid_alive(pid)) or (
            pgid is not None and _supervisor.group_alive(pgid)
        ):
            return refuse
        return gone
    if pid is not None and is_pid_alive(pid):
        info = process_info(pid)
        if info is None:
            return refuse
        if info.starttime == saved_starttime:
            if not _supervisor.group_alive(info.pgrp):
                return gone
            return StaleProcessDecision("terminate", info.pgrp)
        if pgid is None:
            return refuse
    if pgid is None or not _supervisor.group_alive(pgid):
        return gone
    leader = process_info(pgid)
    if leader is None and is_pid_alive(pgid):
        return refuse
    if leader is not None and leader.pgrp == pgid and leader.starttime != saved_starttime:
        # An unrelated process now leads the recorded number's group.
        return refuse
    return StaleProcessDecision("terminate", pgid)
