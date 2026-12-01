"""Process-group probes, termination, and stale trial cleanup.

Reads kernel identity to decide whether a recorded PID or process group is still the
one phasesweep launched, terminates groups SIGTERM -> grace -> SIGKILL, and
cleans a stale trial's group only when the boot- and process-bound identity in
``process_identity.json`` proves that signalling it cannot hit a reused PID.
"""

from __future__ import annotations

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
from phasesweep.runtime.json import strict_json_loads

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
#: The step that clears a foreign-namespace refusal: either namespace can settle the attempt.
FOREIGN_NAMESPACE_STEP = (
    "Run the same command from the host's initial PID namespace or the container that recorded "
    "the attempt, after any host process the error names has exited."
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

    Unknown IDs return ``False``. Cleanup callers must separately refuse signaling
    when either boot identity is unknown.

    :param str | None boot_id: Boot identity recorded when the process launched.
    :param str | None current_boot_id: This boot's identity, from :func:`read_boot_id`.
    :return bool: Whether both boot ids are known and differ.
    """
    return boot_id is not None and current_boot_id is not None and boot_id != current_boot_id


def is_pid_namespace(value: object) -> TypeGuard[str]:
    """Return whether ``value`` is a PID namespace as phasesweep records it.

    :param object value: Candidate namespace identity.
    :return bool: Whether it is ``darwin`` or ``pid:[<inode>]@<PID 1 start time>``.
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

    PID plus start time identifies a process only inside one PID namespace: the
    same number can name an unrelated process elsewhere. ``/proc`` is
    trustworthy for that only when it is this namespace's own procfs, which
    ``/proc/self`` proves by naming this process's own PID; its ``/proc/1`` is
    then this namespace's PID 1, whose start time keeps a reused inode from
    naming a namespace that has ended.

    macOS has one host PID space, named ``darwin`` to keep its microsecond
    start times distinct from Linux clock ticks.

    :return str | None: ``darwin``, ``pid:[<inode>]@<PID 1 start time>``, or ``None`` when
        ``/proc`` is missing, unreadable, mounted from another PID namespace,
        or hides this namespace's PID 1.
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

    :return bool: Whether this is macOS's host PID space or Linux's initial namespace;
        ``False`` when the namespace is unreadable.
    """
    current = read_pid_namespace()
    return current == "darwin" or (
        current is not None and _pid_namespace_link(current) == INITIAL_PID_NAMESPACE_LINK
    )


def same_pid_namespace(pid_namespace: str) -> bool:
    """Return whether PIDs recorded in ``pid_namespace`` can be probed from this process.

    Both the inode and the start time of the namespace's PID 1 must match, so
    a namespace that reuses an ended one's inode does not pass for it. An
    unreadable namespace on this side never matches.

    :param str pid_namespace: Namespace recorded with the process identity.
    :return bool: Whether this process is in that namespace.
    """
    current = read_pid_namespace()
    return current is not None and current == pid_namespace


def ps_inspect_command(pids: str) -> str:
    """Render the ``ps`` command that lists named processes with their groups and sessions.

    :param str pids: Comma-separated PIDs of processes that were seen alive.
    :return str: The command, in backticks, for a refusal's remedy.
    """
    return f"`ps -o pid,pgid,sid,cmd -p {pids}`"


def group_members_command(pgid: str) -> str:
    """Render the ``pgrep`` command that lists every live member of a process group.

    A group outlives its leader while any child remains, and ``ps -p`` on the leader's PID
    and the group number then prints nothing, so the group is listed by its number.

    :param str pgid: The recorded process group, or a placeholder for the reader to fill in.
    :return str: The command, in backticks, for a refusal's remedy.
    """
    return f"`pgrep -a -g {pgid}`"


def recorded_process_check(identity_location: str, entry: str = "the entry file") -> str:
    """Word the manual check of a recorded trial process and the deletion it makes safe.

    The recorded group number means something only where the sweep ran: from a host shell,
    a number a container recorded names another group or none.

    :param str identity_location: Where the ``process_identity.json`` to read is, as a
        path or a description of the directory holding it.
    :param str entry: The registry entry to delete, as a path or ``the entry file``.
    :return str: The step naming the file to read, where to run the command that lists
        every member of the recorded process group, and the entry deletion that follows.
    """
    return (
        f"Read pgid from {identity_location} and run {group_members_command('<pgid>')} on the "
        f"host or in the container the sweep ran in; once it lists none, delete {entry}."
    )


def recorded_process_blocker(
    pid_namespace: str, *, pids: Collection[int], pgids: Collection[int]
) -> str | None:
    """Explain why recorded processes in another PID namespace cannot be proven gone.

    Only the host's initial PID namespace can make this proof. Nested PID, group and
    session IDs identify candidates; a matching or unreadable namespace blocks it.
    Outer-level group matches also block it. Start times are not compared across time
    namespaces. Processes that escaped their recorded group remain a blind spot.

    :param str pid_namespace: Namespace the processes were recorded in.
    :param Collection[int] pids: Recorded PIDs, numbered in that namespace.
    :param Collection[int] pgids: Recorded process groups, numbered in that namespace.
    :return str | None: ``None`` when no candidate remains; otherwise a clause
        naming what blocked the proof, including every blocking host PID.
    """
    if read_pid_namespace() == "darwin":
        return "macOS cannot inspect processes recorded in a Linux PID namespace"
    if not in_initial_pid_namespace():
        return "only the host's initial PID namespace can see another namespace's processes"
    link = _pid_namespace_link(pid_namespace)
    if link == INITIAL_PID_NAMESPACE_LINK:
        # That namespace is never freed, so a differing PID 1 start time means
        # the identity was recorded under another clock (a time namespace).
        return "it names the host's initial PID namespace under another clock"
    try:
        entries = tuple(_PROC.iterdir())
    except OSError:
        return "/proc cannot be listed"
    blockers = [
        entry.name
        for entry in entries
        if entry.name.isdigit() and _may_be_recorded_process(entry, link, pids, pgids)
    ]
    if not blockers:
        return None
    named = ",".join(sorted(blockers, key=int))
    return (
        f"host process(es) {named} may be among its recorded processes; inspect them with "
        f"{ps_inspect_command(named)} and retry once they have exited"
    )


def _may_be_recorded_process(
    entry: Path, link: str, pids: Collection[int], pgids: Collection[int]
) -> bool:
    """Return whether one ``/proc`` entry may be a recorded process of another namespace.

    :param Path entry: ``/proc/<pid>`` directory of the initial namespace's procfs.
    :param str link: ``ns/pid`` link text of the recorded namespace.
    :param Collection[int] pids: Recorded PIDs, numbered in that namespace.
    :param Collection[int] pgids: Recorded process groups, numbered in that namespace.
    :return bool: Whether the entry is a candidate that its namespace link
        cannot rule out. A process that exits mid-scan is not.
    """
    try:
        status = (entry / "status").read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True
    levels: dict[str, tuple[int, ...]] = {}
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key in {"NSpid", "NSpgid", "NSsid"}:
            try:
                levels[key] = tuple(int(number) for number in value.split())
            except ValueError:
                return True
    nspid, nspgid, nssid = (levels.get(key, ()) for key in ("NSpid", "NSpgid", "NSsid"))
    if not nspid or not len(nspid) == len(nspgid) == len(nssid):
        # Without these lines (Linux before 4.1) nesting cannot be read.
        return True
    leads_recorded_group = [
        nspgid[level] in pgids and nssid[level] == nspgid[level] for level in range(len(nspid))
    ]
    if any(leads_recorded_group[1:-1]):
        return True
    if len(nspid) < 2 or not (nspid[-1] in pids or leads_recorded_group[-1]):
        return False
    try:
        return os.readlink(entry / "ns" / "pid") == link
    except (FileNotFoundError, ProcessLookupError):
        return entry.exists()
    except OSError:
        return True


def foreign_pid_namespace_reason(pid_namespace: str, blocker: str) -> str:
    """Explain why processes recorded in another PID namespace cannot be acted on here.

    :param str pid_namespace: Namespace recorded with the process identity.
    :param str blocker: What stopped the proof, from :func:`recorded_process_blocker`.
    :return str: A clause naming both namespaces and what blocked the proof.
    """
    current = read_pid_namespace() or "unreadable"
    return f"recorded in PID namespace {pid_namespace}, this process is in {current}; {blocker}"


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
    :return int | None: Clock ticks on Linux, microseconds since the epoch on macOS, or
        ``None`` when unreadable.
    """
    info = process_info(pid)
    return None if info is None else info.starttime


def is_pid_alive(pid: int) -> bool:
    """Check whether a PID exists.

    :param int pid: The process ID to probe via ``kill(pid, 0)``.
    :return bool: ``True`` if the PID exists (or exists but is owned by another user);
        ``False`` if the kernel reports ``ProcessLookupError``.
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


def reap_child(pid: int) -> bool:
    """Best-effort non-blocking reap of one exited child.

    Running processes, non-children and already-reaped children are unchanged.
    A child exiting after this call waits for a later reap.

    :param int pid: PID of a runner this process spawned.
    :return bool: ``True`` when this call reaped ``pid``; ``False`` otherwise.
    """
    try:
        waited, _status = os.waitpid(pid, os.WNOHANG)
    except OSError:
        return False
    return waited == pid


def read_stale_process_identity(
    attempt_dir: Path,
    *,
    expected_attempt_id: str,
) -> StaleProcessIdentity:
    """Load and validate the atomic identity for a possibly-stale trial.

    :param Path attempt_dir: Attempt directory containing ``process_identity.json``.
    :param str expected_attempt_id: Attempt identity stored on the Optuna trial.
    :raises OSError: The identity record is missing or unreadable.
    :raises ValueError: The identity record is malformed, partial, of an unsupported schema, or
        belongs to another attempt.
    :return StaleProcessIdentity: A complete, attempt-bound identity.
    """
    path = attempt_dir / PROCESS_IDENTITY_FILE
    try:
        payload = strict_json_loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Malformed trial process identity at {path}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Trial process identity at {path} must be a JSON object.")
    required_fields = {
        "schema_version",
        "attempt_id",
        "pid",
        "pgid",
        "proc_starttime",
        "boot_id",
        "pid_namespace",
        "guardian_pid",
        "guardian_starttime",
    }
    if not required_fields.issubset(payload):
        raise ValueError(f"Trial process identity at {path} is partial.")
    schema_version = payload["schema_version"]
    if type(schema_version) is not int or schema_version != PROCESS_IDENTITY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported trial process identity schema at {path}.")
    attempt_id = payload.get("attempt_id")
    if attempt_id != expected_attempt_id:
        raise ValueError(f"Trial process identity at {path} belongs to another attempt.")

    def positive_int(field: str) -> int:
        """Validate and return one required positive-int identity field.

        :param str field: Name of the top-level identity field to read from the payload and
            validate; it also names the field in the error message.
        :raises ValueError: The field is missing, not an ``int`` (or is a ``bool``), or not
            strictly positive.
        :return int: The field's value, a non-bool ``int`` greater than zero.
        """
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Trial process identity field {field!r} is invalid at {path}.")
        return value

    proc_starttime = None if payload["proc_starttime"] is None else positive_int("proc_starttime")
    guardian_pid = positive_int("guardian_pid")
    guardian_starttime = (
        None if payload["guardian_starttime"] is None else positive_int("guardian_starttime")
    )
    pid, pgid = positive_int("pid"), positive_int("pgid")
    if guardian_pid in {pid, pgid}:
        raise ValueError(f"Trial process identity field 'guardian_pid' is invalid at {path}.")
    boot_id = payload.get("boot_id")
    if boot_id is not None and (not isinstance(boot_id, str) or not boot_id):
        raise ValueError(f"Trial process identity field 'boot_id' is invalid at {path}.")
    pid_namespace = payload.get("pid_namespace")
    if not is_pid_namespace(pid_namespace):
        raise ValueError(f"Trial process identity field 'pid_namespace' is invalid at {path}.")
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
    reason: str
    pgid: int | None = None


def stale_trial_process_decision(identity: StaleProcessIdentity) -> StaleProcessDecision:
    """Decide whether a guardian owns cleanup or the recorded trial group needs it.

    :param StaleProcessIdentity identity: Attempt-bound durable process identity.
    :raises ForeignPidNamespaceError: Another namespace's processes cannot be proven absent.
    :return StaleProcessDecision: Current action and the evidence supporting it.
    """
    current_boot_id = read_boot_id()
    if identity_from_earlier_boot(identity.boot_id, current_boot_id):
        return StaleProcessDecision("gone", "an earlier host boot proves the process group gone")
    if not same_pid_namespace(identity.pid_namespace):
        blocker = recorded_process_blocker(
            identity.pid_namespace,
            pids=(identity.pid, identity.guardian_pid),
            pgids=(identity.pgid, identity.guardian_pid),
        )
        if blocker is None:
            return StaleProcessDecision(
                "gone", "the host proves its foreign-namespace processes absent"
            )
        raise ForeignPidNamespaceError(
            f"Attempt {identity.attempt_id} (pid={identity.pid}) cannot be cleaned from here: "
            f"{foreign_pid_namespace_reason(identity.pid_namespace, blocker)}.",
            remediation=FOREIGN_NAMESPACE_STEP,
        )
    if identity.boot_id is None or current_boot_id is None:
        return StaleProcessDecision("refuse", "robust process-birth identity is unavailable")
    guardian = _stale_guardian_state(identity)
    if guardian == "unknown":
        return StaleProcessDecision("refuse", "the recorded lease guardian cannot be verified")
    if guardian == "alive":
        return StaleProcessDecision(
            "guardian", f"lease guardian PID {identity.guardian_pid} owns descendant cleanup"
        )
    if identity.proc_starttime is None:
        return StaleProcessDecision("refuse", "robust process-birth identity is unavailable")
    return _stale_group_decision(identity.pid, identity.proc_starttime, pgid=identity.pgid)


def cleanup_stale_trial_process(
    identity: StaleProcessIdentity,
    *,
    before_signal: Callable[[], None] | None = None,
    before_terminate: Callable[[], None] | None = None,
    guardian_completed: Callable[[], bool] | None = None,
) -> bool:
    """Clean up a stale trial's processes as :func:`stale_trial_process_decision` decides.

    :param StaleProcessIdentity identity: Attempt-bound durable process identity.
    :param Callable[[], None] | None before_signal: Check the caller's authority before any
        signal to a guardian or trainer group.
    :param Callable[[], None] | None before_terminate: Record recovery intent before
        signalling a live group; raising prevents the signal.
    :param Callable[[], bool] | None guardian_completed: Read the guardian's durable verdict
        after it exits.
    :raises ForeignPidNamespaceError: Another namespace's processes cannot be proven absent.
    :return bool: Whether cleanup is confirmed; unsafe identities remain untouched.
    """
    decision = stale_trial_process_decision(identity)
    if decision.action in {"guardian", "terminate"} and before_signal is not None:
        before_signal()
    if decision.action != "guardian":
        return _apply_stale_process_decision(
            decision, grace_seconds=_KILL_GRACE_SECONDS, before_terminate=before_terminate
        )
    # The guardian alone knows if its root is still running. It saves cancellation
    # before signalling a live root and preserves a finished root's verdict.
    log.info("Stale process cleanup: %s.", decision.reason)
    if not _stop_stale_guardian(identity):
        return False
    return guardian_completed is None or guardian_completed()


def _stale_guardian_state(identity: StaleProcessIdentity) -> Literal["alive", "gone", "unknown"]:
    """Check the guardian's birth and session ownership in the verified namespace and boot.

    :param StaleProcessIdentity identity: Identity recorded before the payload crossed.
    :return str: Whether the recorded guardian lives, is gone, or cannot be verified.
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

    A pidfd pins the Linux signal target while its birth is rechecked. macOS uses the
    native birth check immediately before signalling, as for its other recovered processes.
    A guardian that vanishes during the request can still have finished its record.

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
        log.warning("Could not request cleanup from lease guardian PID %d: %s", pid, exc)
        return False
    finally:
        if pidfd is not None:
            os.close(pidfd)
    deadline = time.monotonic() + guardian_exit_timeout()
    while (state := _stale_guardian_state(identity)) == "alive" and time.monotonic() < deadline:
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
    :param Callable[[], None] | None before_terminate: Persist recovery intent before sending a signal.
    :return bool: Whether the group is confirmed gone.
    """
    log.warning("Stale process cleanup: %s.", decision.reason)
    if decision.action != "terminate":
        return decision.action == "gone"
    assert decision.pgid is not None
    if before_terminate is not None:
        before_terminate()
    return _terminate_process_groups((decision.pgid,), grace_seconds=grace_seconds)[decision.pgid]


def guardian_exit_timeout() -> float:
    """Return how long the controller waits for a guardian whose trainer root has exited.

    Such a guardian ignores cancellation, waits out its helper settle, then gives survivors its
    SIGTERM grace. Both the wait for a guardian's exit and the guarded shutdown window allow
    this, read from the guardian's constants at each call.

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

    Every group gets SIGTERM, or its live guardian ``cancel_signal``, then one shared grace;
    a group still alive without a live guardian then gets SIGKILL and a short confirmation
    window, which grows to the rest of :func:`guardian_exit_timeout` while a guardian runs.

    :param tuple[int, ...] pgids: Target process groups.
    :param float grace_seconds: Shared wait before SIGKILL, in seconds.
    :param Mapping[int, subprocess.Popen[bytes]] | None guardians: Each guarded group's
        guardian, which records the cancellation and signals its trainer while it lives.
    :param int cancel_signal: Signal a live guardian receives; it records how the attempt ended.
    :return dict[int, bool]: Per group, whether it and its guardian are confirmed gone.
    """
    confirmed: dict[int, bool] = {}
    guarded = dict(guardians or {})

    def group_alive(pgid: int) -> bool:
        """Probe a group, first reaping it on macOS, where an owned zombie keeps it visible.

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
                log.warning("Process group %d is still alive; sending SIGKILL", pgid)
            os.killpg(pgid, signum)
        except ProcessLookupError:
            confirmed[pgid] = not group_alive(pgid)
            return False
        except OSError as exc:
            log.error("Could not signal process group %d: %s", pgid, exc)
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
    # A guardian whose root exited as the request arrived ignores it and finishes its own
    # settle and grace first.
    kill_window = 2.0
    if any(pgid in guarded for pgid in survivors):
        kill_window = max(kill_window, guardian_exit_timeout() - grace_seconds)
    for pgid in watch(survivors, kill_window, signal.SIGKILL):
        log.error(
            "Process group %d still appears alive after %s",
            pgid,
            "guardian cancellation" if pgid in guarded else "SIGKILL",
        )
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
    :param int | None saved_starttime: Recorded root start time; without it nothing live is
        signalled.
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

    The live root's own group is the target; once the root has exited or its PID is reused,
    the recorded group is, unless a process of another birth now leads it.

    :param int | None pid: Recorded process leader.
    :param int | None saved_starttime: Recorded leader birth time.
    :param int | None pgid: Recorded process group.
    :return StaleProcessDecision: Absence, refusal, or the safe signal target.
    """
    gone = StaleProcessDecision("gone", "the recorded process group has exited")
    if saved_starttime is None:
        if (pid is not None and is_pid_alive(pid)) or (
            pgid is not None and _supervisor.group_alive(pgid)
        ):
            return StaleProcessDecision(
                "refuse", "saved process start time is unavailable; nothing will be signalled"
            )
        return gone
    if pid is not None and is_pid_alive(pid):
        current_starttime = read_proc_starttime(pid)
        if current_starttime is None:
            return StaleProcessDecision(
                "refuse", "live PID has an unreadable start time; nothing will be signalled"
            )
        if current_starttime == saved_starttime:
            try:
                target_pgid = os.getpgid(pid)
            except ProcessLookupError:
                pass
            except OSError:
                return StaleProcessDecision(
                    "refuse", "live PID's process group is unreadable; nothing will be signalled"
                )
            else:
                if not _supervisor.group_alive(target_pgid):
                    return gone
                return StaleProcessDecision(
                    "terminate",
                    "live process group verified using matching process-birth identity",
                    target_pgid,
                )
        elif pgid is None:
            return StaleProcessDecision(
                "refuse", "PID was reused and no stored PGID exists; nothing will be signalled"
            )
    if pgid is None or not _supervisor.group_alive(pgid):
        return gone
    leader = process_info(pgid)
    if leader is None and is_pid_alive(pgid):
        return StaleProcessDecision(
            "refuse", "stored PGID has an unreadable leader; nothing will be signalled"
        )
    if leader is not None and leader.pgrp == pgid and leader.starttime != saved_starttime:
        return StaleProcessDecision(
            "refuse", "stored PGID is led by a reused process; that unrelated group will be spared"
        )
    return StaleProcessDecision(
        "terminate",
        "live process group verified using stored PGID fallback after leader exit or PID reuse",
        pgid,
    )
