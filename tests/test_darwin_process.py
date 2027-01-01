"""macOS process identity and conservative signal authorization."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION
from phasesweep.runtime import darwin, reaper, supervisor


@pytest.fixture
def darwin_reaper(monkeypatch):
    monkeypatch.setattr(reaper, "sys", SimpleNamespace(platform="darwin"))
    return reaper


@pytest.mark.parametrize("info", [None, darwin.ProcessInfo(102, 123, "R")])
def test_unreadable_or_reused_darwin_pid_never_authorizes_signals(monkeypatch, darwin_reaper, info):
    monkeypatch.setattr(reaper, "is_pid_alive", lambda _pid: True)
    monkeypatch.setattr(reaper, "read_process_info", lambda _pid: info)
    monkeypatch.setattr(supervisor, "group_alive", lambda _pgid: True)
    monkeypatch.setattr(
        reaper.os, "killpg", lambda *_args: pytest.fail("unverified identity must not be signalled")
    )
    assert not reaper.is_same_live_process(123, 101)
    assert not reaper.kill_stale_group(123, 101, pgid=123)


def test_darwin_saved_group_leader_requires_exact_starttime(monkeypatch, darwin_reaper):
    monkeypatch.setattr(reaper, "is_pid_alive", lambda _pid: True)
    monkeypatch.setattr(supervisor, "group_alive", lambda _pgid: True)
    for info, expected in [
        (None, "refuse"),
        (darwin.ProcessInfo(101, 123, "R"), "terminate"),
        (darwin.ProcessInfo(102, 123, "R"), "refuse"),
        (darwin.ProcessInfo(102, 456, "R"), "terminate"),
    ]:
        monkeypatch.setattr(reaper, "read_process_info", lambda _pid, value=info: value)
        assert reaper._stale_group_decision(None, 101, pgid=123).action == expected


def test_darwin_zombie_is_not_a_live_runner(monkeypatch, darwin_reaper):
    monkeypatch.setattr(reaper, "is_pid_alive", lambda _pid: True)
    monkeypatch.setattr(reaper, "read_process_info", lambda _pid: darwin.ProcessInfo(101, 123, "Z"))
    # A PID above Linux's largest pid_max has no task listing on the host running the test.
    assert not reaper.is_same_live_process(2**22 + 1, 101)


@pytest.mark.parametrize("reaped", [True, False], ids=["reaped", "deadline"])
def test_darwin_guardian_settle_waits_through_an_unreadable_exit(
    monkeypatch, darwin_reaper, manual_clock, reaped
):
    """An unreadable guardian after SIGTERM must be proven gone before recovery reads its verdict."""
    guardian_pid = 123
    identity = reaper.StaleProcessIdentity(
        schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
        attempt_id="attempt",
        pid=456,
        pgid=456,
        proc_starttime=102,
        boot_id="boot",
        pid_namespace="darwin",
        guardian_pid=guardian_pid,
        guardian_starttime=101,
    )
    clock = manual_clock(reaper)
    deadline = 0.12
    signals = []
    verdict_reads = []

    def kill(pid, signum):
        assert pid == guardian_pid
        if signum == 0:
            if reaped and clock.now > 0:
                raise ProcessLookupError
        else:
            signals.append(signum)

    def read_verdict():
        verdict_reads.append(clock.now)
        return True

    monkeypatch.setattr(reaper.os, "kill", kill)
    monkeypatch.setattr(reaper, "read_boot_id", lambda: identity.boot_id)
    monkeypatch.setattr(reaper, "guardian_exit_timeout", lambda: deadline)
    monkeypatch.setattr(
        reaper,
        "read_process_info",
        lambda pid: None if signals else darwin.ProcessInfo(101, pid, "R"),
    )

    assert (
        reaper.cleanup_stale_trial_process(
            identity, subject="Trial 0 of phase 'p'", guardian_completed=read_verdict
        )
        is reaped
    )
    assert signals == [signal.SIGTERM]
    if reaped:
        assert 0 < clock.now < deadline
        assert verdict_reads == [clock.now]
    else:
        assert clock.now >= deadline
        assert not verdict_reads


def test_group_probe_fails_closed_without_procfs(monkeypatch):
    def no_procfs(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(supervisor.os, "scandir", no_procfs)
    monkeypatch.setattr(supervisor.os, "killpg", lambda _pgid, _signum: None)
    assert supervisor.group_alive(123)

    def no_group(_pgid, _signum):
        raise ProcessLookupError

    monkeypatch.setattr(supervisor.os, "killpg", no_group)
    assert not supervisor.group_alive(123)


@pytest.mark.parametrize(
    "length,pid,seconds,microseconds",
    [
        (0, 123, 1, 1),
        (135, 123, 1, 1),
        (136, 124, 1, 1),
        (136, 123, 0, 1),
        (136, 123, 1, 1_000_000),
    ],
)
def test_native_partial_or_invalid_process_info_is_unknown(
    monkeypatch, length, pid, seconds, microseconds
):
    record = darwin._ProcBsdInfo()
    record.pbi_pid = pid
    record.pbi_start_tvsec = seconds
    record.pbi_start_tvusec = microseconds

    def query(_pid, _flavor, _arg, buffer, _size):
        ctypes.memmove(buffer, ctypes.byref(record), ctypes.sizeof(record))
        return length

    monkeypatch.setattr(darwin, "_libproc", lambda: SimpleNamespace(proc_pidinfo=query))
    assert darwin.read_process_info(123) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the native macOS process and boot APIs")
def test_native_darwin_identity_survives_reader_restart():
    pid = os.getpid()
    info = darwin.read_process_info(pid)
    boot_id = reaper.read_boot_id()
    assert info is not None and info.pgrp == os.getpgrp() and info.state != "Z"
    assert boot_id is not None
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from phasesweep.runtime.reaper import read_proc_starttime, read_boot_id; print(read_proc_starttime({pid})); print(read_boot_id())",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert child.stdout.splitlines() == [str(info.starttime), boot_id]
    assert reaper.is_same_live_process(pid, info.starttime)
    assert not reaper.is_same_live_process(pid, info.starttime + 1)
