"""PID-namespace binding of process identities: reading, the absence proof, the runner heartbeat, and stale cleanup."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import phasesweep.engine.guards as guard_ops
import phasesweep.engine.run as run_module
import phasesweep.mcp.recovery as mcp_recovery
import phasesweep.mcp.runner as mcp_runner
import phasesweep.mcp.runs as mcp_runs
import phasesweep.mcp.tools as mcp_tools
import phasesweep.runtime.reaper as reaper
from phasesweep.engine.attempts import _PreflightCleanupReport
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.run import TerminalReport, run_experiment
from phasesweep.errors import (
    ForeignPidNamespaceError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    operator_step,
)
from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION
from phasesweep.mcp.errors import ExperimentBusyError, RunNamespaceMismatchError
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunHandle, RunStore
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime import process as runtime_process
from phasesweep.runtime.darwin import ProcessInfo
from phasesweep.runtime.process import _write_process_identity, run_supervised
from phasesweep.runtime.reaper import (
    FOREIGN_NAMESPACE_STEP,
    INITIAL_PID_NAMESPACE_LINK,
    PROCESS_IDENTITY_FILE,
    StaleProcessIdentity,
    cleanup_stale_trial_process,
    read_pid_namespace,
    read_stale_process_identity,
    recorded_process_blocker,
    same_pid_namespace,
)
from phasesweep.runtime.time import utc_now_iso
from tests.conftest import cli_refusal_text, make_experiment, reaped_pid
from tests.ledger_fixtures import tree_snapshot
from tests.mcp_helpers import (
    claim_runner_handle,
    live_runs,
    runner_argv,
    runner_main,
    side_effect_app,
    stage_dead_run,
    write_runner_heartbeat,
)

RECORDED = "pid:[4026539001]@100"
OTHER = "pid:[4026539002]@100"
NESTED_READER = "pid:[4026539333]@100"
#: The reader in the host's initial PID namespace, whose PID 1 started at tick 5.
INITIAL_READER = f"{INITIAL_PID_NAMESPACE_LINK}@5"


def _link(namespace: str) -> str:
    """Return the ``ns/pid`` link text a recorded namespace names."""
    return namespace.partition("@")[0]


def _write_process(
    proc: Path,
    pid: int,
    *,
    nspid: list[int] | None,
    namespace: str | None,
    nspgid: list[int] | None = None,
    starttime: int = 5,
) -> None:
    """Add one fake ``/proc/<pid>`` entry with a stat record and optional nesting lines and namespace link.

    ``nspgid`` defaults to ``nspid``: a process that leads its own group at every level, as
    runners and trials do. ``starttime`` is its start time in clock ticks.
    """
    entry = proc / str(pid)
    (entry / "ns").mkdir(parents=True)
    lines = ["Name:\tfake", "State:\tS (sleeping)"]
    if nspid is not None:
        for key, values in (("NSpid", nspid), ("NSpgid", nspid if nspgid is None else nspgid)):
            lines.append(f"{key}:\t" + "\t".join(str(value) for value in values))
    (entry / "status").write_text("\n".join(lines) + "\n")
    (entry / "stat").write_text(f"{pid} (fake) S 0 {pid} {pid} " + "0 " * 15 + f"{starttime}\n")
    if namespace is not None:
        (entry / "ns" / "pid").symlink_to(_link(namespace))


def _hide_namespace(proc: Path, pid: int) -> None:
    """Make one fake entry's namespace link unreadable, as a non-dumpable process's is."""
    (proc / str(pid) / "ns" / "pid").write_text("not a link")


def _fake_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, reader: str | None = INITIAL_READER
) -> Path:
    """Replace ``/proc`` with one holding only the host's init and its current boot id, and the reader's namespace with ``reader``."""
    proc = tmp_path / "proc"
    _write_process(proc, 1, nspid=[1], namespace=INITIAL_READER)
    boot_id = reaper.read_boot_id()
    if boot_id is not None:
        boot_id_file = proc / "sys" / "kernel" / "random" / "boot_id"
        boot_id_file.parent.mkdir(parents=True)
        boot_id_file.write_text(f"{boot_id}\n")
    monkeypatch.setattr(reaper, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(reaper, "_PROC", proc)
    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: reader)
    return proc


def _identity(
    *,
    pid_namespace: str,
    boot_id: str | None = "boot",
    proc_starttime: int | None = 111,
) -> StaleProcessIdentity:
    return StaleProcessIdentity(
        schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
        attempt_id="ns-attempt",
        pid=4242,
        pgid=4242,
        proc_starttime=proc_starttime,
        boot_id=boot_id,
        pid_namespace=pid_namespace,
        guardian_pid=reaped_pid(),
        guardian_starttime=1,
    )


def test_read_pid_namespace_refuses_procfs_of_another_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A procfs whose ``self`` is not this PID cannot answer for this namespace's numbers."""
    proc = tmp_path / "proc"
    _write_process(proc, os.getpid(), nspid=None, namespace=RECORDED)
    monkeypatch.setattr(reaper, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(reaper, "_PROC", proc)
    monkeypatch.setattr(
        reaper, "process_info", lambda pid: ProcessInfo(100, 1, "S") if pid == 1 else None
    )

    (proc / "self").symlink_to(str(os.getpid() + 1))
    assert read_pid_namespace() is None

    (proc / "self").unlink()
    (proc / "self").symlink_to(str(os.getpid()))
    assert read_pid_namespace() == RECORDED


def test_a_reused_inode_with_another_pid_1_start_time_is_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel reuses an ended namespace's inode within seconds, so the inode alone is not the namespace."""
    reused = f"{_link(RECORDED)}@200"
    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: reused)
    monkeypatch.setattr(reaper, "read_boot_id", lambda: "boot")
    _forbid_run_signals(monkeypatch, reaper)

    assert same_pid_namespace(reused)
    assert not same_pid_namespace(RECORDED)
    with pytest.raises(ForeignPidNamespaceError, match="cannot be cleaned from here"):
        cleanup_stale_trial_process(_identity(pid_namespace=RECORDED))

    _app, _registry, store, handle = _stage_foreign_run(tmp_path, monkeypatch, reader=reused)
    _forbid_reaping(monkeypatch)
    assert store.runner_view(handle).visibility == "unobservable"
    assert store.observe(handle).state == "running"


# The absence proof: from the host's initial PID namespace only, a recorded
# process of another namespace is gone when no process could still be it.


def test_absence_proof_needs_the_initial_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_proc(tmp_path, monkeypatch, reader=NESTED_READER)

    # A reader inside a nested namespace sees only its own subtree of /proc, so
    # an absent entry proves nothing there.
    blocker = recorded_process_blocker(RECORDED, processes={7: None}, pgids=(7,))
    assert blocker is not None
    assert "initial PID namespace" in blocker

    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: INITIAL_READER)
    assert recorded_process_blocker(RECORDED, processes={7: None}, pgids=(7,)) is None
    # The initial namespace is never freed: a differing PID 1 start time is a
    # different clock, and its processes may still run.
    other_clock = f"{INITIAL_PID_NAMESPACE_LINK}@9"
    assert recorded_process_blocker(other_clock, processes={7: None}, pgids=(7,)) is not None


def test_an_unreadable_candidate_blocks_only_for_its_exact_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-dumpable process in another sandbox that collides on a number blocks that number alone."""
    proc = _fake_proc(tmp_path, monkeypatch)
    _write_process(proc, 503, nspid=[503, 7], namespace=None)
    _hide_namespace(proc, 503)

    for processes, pgids in (({7: None}, (7,)), ({7: None}, (8,)), ({8: None}, (7,))):
        blocker = recorded_process_blocker(RECORDED, processes=processes, pgids=pgids)
        assert blocker is not None
        assert "503" in blocker
    assert recorded_process_blocker(RECORDED, processes={8: None}, pgids=(8,)) is None


def test_a_hidden_candidate_born_at_another_time_never_blocks_the_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browser renderer whose small sandbox PID collides with a recorded one is not that process.

    Its namespace link is hidden, but its start time is not, so only a start time equal to
    the recorded one, or a match on a recorded group alone, still blocks.
    """
    proc = _fake_proc(tmp_path, monkeypatch)
    # Renderers' groups lie outside their namespace, which the kernel shows as group 0.
    _write_process(proc, 503, nspid=[503, 7], nspgid=[503, 0], namespace=None)
    _write_process(proc, 504, nspid=[504, 12], nspgid=[504, 9], namespace=None)
    for pid in (503, 504):
        _hide_namespace(proc, pid)

    # Every fake entry started at tick 5.
    assert recorded_process_blocker(RECORDED, processes={7: 111}, pgids=(7,)) is None
    same_birth = recorded_process_blocker(RECORDED, processes={7: 5}, pgids=(7,))
    assert same_birth is not None and "503" in same_birth
    # A member of a recorded group has no recorded start time to compare.
    group_only = recorded_process_blocker(RECORDED, processes={8: 111}, pgids=(9,))
    assert group_only is not None and "504" in group_only


@pytest.mark.parametrize("case", ["unreadable_status", "missing_link"])
def test_absence_proof_treats_an_uninspectable_candidate_as_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    proc = _fake_proc(tmp_path, monkeypatch)
    _write_process(proc, 60, nspid=[60, 7], namespace=None)
    if case == "unreadable_status":
        (proc / "60" / "status").unlink()
        (proc / "60" / "status").mkdir()

    blocker = recorded_process_blocker(RECORDED, processes={7: None}, pgids=(7,))

    assert blocker is not None
    assert "60" in blocker


def test_trial_launch_refuses_an_unreadable_pid_namespace_before_anything_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_process, "read_pid_namespace", lambda: None)
    monkeypatch.setattr(
        runtime_process,
        "_spawn_blocked_supervisor",
        lambda **_kwargs: pytest.fail("no trial may start without a recorded namespace"),
    )
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()

    with (tmp_path / "out.log").open("w") as out, pytest.raises(PhaseSweepError) as caught:
        run_supervised(
            "true",
            env={},
            stdout=out,
            stderr=out,
            timeout=None,
            attempt_dir=attempt_dir,
            attempt_id="ns-attempt",
        )

    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert "PID namespace" in str(caught.value)
    assert list(attempt_dir.iterdir()) == []


@pytest.mark.parametrize("invalid_pid", [None, False, 0, -1, "65", 4242])
def test_read_stale_process_identity_requires_a_distinct_positive_guardian_pid(
    tmp_path: Path, invalid_pid: object
) -> None:
    """Every on-disk identity names a positive guardian PID distinct from the trainer group."""
    path = tmp_path / PROCESS_IDENTITY_FILE
    _write_process_identity(path, _identity(pid_namespace=RECORDED))
    record = json.loads(path.read_text())
    record["guardian_pid"] = invalid_pid
    path.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="guardian_pid"):
        read_stale_process_identity(tmp_path, expected_attempt_id="ns-attempt")


def test_cleanup_stale_trial_process_refuses_foreign_namespace_without_signalling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reaper, "read_boot_id", lambda: "boot")
    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: NESTED_READER)
    _forbid_run_signals(monkeypatch, reaper)

    with pytest.raises(ForeignPidNamespaceError) as caught:
        cleanup_stale_trial_process(_identity(pid_namespace=RECORDED))

    message = str(caught.value)
    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert RECORDED in message
    assert NESTED_READER in message
    assert "cannot be cleaned from here" in message
    assert "kill -9" not in message
    assert len(message) < 280 and "so run this from there" not in message
    assert operator_step(caught.value).startswith(
        "Run the same command from the host's initial PID namespace"
    )


def test_a_foreign_namespace_met_after_another_failure_keeps_the_outside_sandbox_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that times out, then meets another namespace's trial in its closing cleanup, sends the operator outside the sandbox.

    The CLI's error keeps the foreign-namespace type and step, and the MCP failure the runner
    records from the same run names the host shell instead of a configuration change.
    """
    foreign = ForeignPidNamespaceError(
        "trial recorded in another namespace", remediation=FOREIGN_NAMESPACE_STEP
    )
    preflight = guard_ops._preflight_existing_studies

    def reconcile(*args: object, after_run: bool = False, **kwargs: object) -> object:
        report = kwargs["cleanup_report"]
        if after_run:
            assert isinstance(report, _PreflightCleanupReport)
            report.mark_uncertain(foreign)
            return None
        return preflight(*args, after_run=after_run, **kwargs)

    def time_out(*_args: object, generation: InvocationGeneration, **_kwargs: object) -> None:
        generation.claim()
        raise PhaseTimeoutError("deadline", budget_key="timeout_seconds_per_phase")

    monkeypatch.setattr(guard_ops, "_preflight_existing_studies", reconcile)
    monkeypatch.setattr(run_module, "_run_experiment_inner", time_out)
    reports: list[TerminalReport] = []

    with pytest.raises(ForeignPidNamespaceError) as raised:
        run_experiment(make_experiment(persistent=tmp_path), terminal_callback=reports.append)

    assert operator_step(raised.value) == FOREIGN_NAMESPACE_STEP
    (report,) = reports
    assert report.primary_error is not None
    for failure in (
        terminal_failure_payload(
            report.primary_error,
            run_id="r0",
            stage=report.failure_stage,
            cleanup_confirmed=report.cleanup_confirmed,
            cleanup_error=report.cleanup_error,
        ),
        terminal_failure_payload(
            raised.value, run_id="r0", stage="execution", cleanup_confirmed=False
        ),
    ):
        assert failure["code"] == "cleanup_uncertain"
        assert "outside any sandbox" in failure["remediation"]
        assert "experiment configuration" not in failure["remediation"]


def test_foreign_namespace_refusals_collected_together_keep_the_outside_sandbox_step() -> None:
    """Two studies' foreign-namespace cleanup refusals from one preflight combine into one foreign-namespace refusal: the CLI keeps its step and the MCP failure names the host shell."""
    collected = [
        ForeignPidNamespaceError(
            f"attempt {attempt} recorded elsewhere", remediation=FOREIGN_NAMESPACE_STEP
        )
        for attempt in ("a", "b")
    ]

    with pytest.raises(ForeignPidNamespaceError) as raised:
        guard_ops._raise_collected_errors(collected)

    assert raised.value.action is OperatorAction.FIX_CONFIG
    assert operator_step(raised.value) == FOREIGN_NAMESPACE_STEP
    failure = terminal_failure_payload(
        raised.value, run_id="r0", stage="preflight", cleanup_confirmed=False
    )
    assert failure["code"] == "cleanup_uncertain"
    assert "outside any sandbox" in failure["remediation"]
    assert "experiment configuration" not in failure["remediation"]


@pytest.mark.parametrize(
    "other",
    [
        StudyFingerprintMismatchError(
            "study b recorded another trainer environment",
            action=OperatorAction.FIX_CONFIG,
            remediation="Restore the recorded trainer environment, or start a fresh study.",
        ),
        StudyStorageUnavailableError("study b's ledger is unreadable"),
        ProcessCleanupUncertainError("attempt b's process group could not be proven gone"),
    ],
    ids=["fingerprint-fix-config", "storage", "cleanup"],
)
def test_a_foreign_namespace_refusal_collected_beside_another_kind_keeps_both_steps(
    other: PhaseSweepError,
) -> None:
    """A foreign-namespace refusal collected beside another kind stays one, routed to the log that lists both: the CLI keeps each step and the MCP failure points at the log, then the host shell, never at a config change."""
    foreign = ForeignPidNamespaceError(
        "attempt a recorded elsewhere", remediation=FOREIGN_NAMESPACE_STEP
    )

    with pytest.raises(ForeignPidNamespaceError) as raised:
        guard_ops._raise_collected_errors([other, foreign])

    error = raised.value
    assert error.__cause__ is foreign
    assert error.action is OperatorAction.INSPECT_LOGS
    printed = cli_refusal_text(error).lower()
    for step in (FOREIGN_NAMESPACE_STEP, operator_step(other)):
        assert step.lower() in operator_step(error).lower()
        assert step.lower() in printed
    timeout = PhaseTimeoutError("deadline", budget_key="timeout_seconds_per_phase")
    for failure in (
        terminal_failure_payload(error, run_id="r0", stage="preflight", cleanup_confirmed=False),
        terminal_failure_payload(
            timeout, run_id="r0", stage="execution", cleanup_confirmed=False, cleanup_error=error
        ),
    ):
        text = failure["remediation"]
        assert failure["code"] == "cleanup_uncertain"
        assert text.index("`logs/r0.log`") < text.index("outside any sandbox"), text
        assert "experiment configuration" not in text, text


def test_foreign_guardian_blocks_absence_without_a_trainer_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A foreign guardian can retain escaped helpers even after its trainer group exits."""
    proc = _fake_proc(tmp_path, monkeypatch)
    _write_process(proc, 701, nspid=[701, 65], namespace=RECORDED, starttime=111)
    identity = replace(_identity(pid_namespace=RECORDED), guardian_pid=65, guardian_starttime=111)
    monkeypatch.setattr(reaper, "read_boot_id", lambda: identity.boot_id)
    monkeypatch.setattr(
        reaper, "_stop_stale_guardian", lambda _: pytest.fail("cannot signal a foreign guardian")
    )

    with pytest.raises(ForeignPidNamespaceError, match="701"):
        cleanup_stale_trial_process(identity)


def test_a_live_guardian_without_its_birth_identity_blocks_group_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unverifiable live guardian evidence blocks both guardian and direct group signals."""
    identity = replace(_identity(pid_namespace=RECORDED), guardian_pid=65, guardian_starttime=None)
    monkeypatch.setattr(reaper, "read_boot_id", lambda: identity.boot_id)
    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: RECORDED)
    monkeypatch.setattr(reaper, "process_info", lambda _: None)
    monkeypatch.setattr(reaper, "is_pid_alive", lambda _: True)
    monkeypatch.setattr(
        reaper,
        "_stop_stale_guardian",
        lambda _: pytest.fail("cannot signal an unverified guardian"),
    )
    monkeypatch.setattr(
        reaper,
        "_terminate_process_groups",
        lambda *_args, **_kwargs: pytest.fail("guardian may own more than the trainer group"),
    )

    assert cleanup_stale_trial_process(identity) is False


#: Prints the namespace's link, its PID 1's start time, and the holder's own PID
#: there and start time, then leads a session of its own, as runners and trials do.
_HOLD_NAMESPACE = (
    'readlink /proc/self/ns/pid; cut -d" " -f22 /proc/1/stat; echo $$; '
    'cut -d" " -f22 /proc/$$/stat; exec setsid sleep 120'
)

#: Ways to start a process in a fresh PID namespace with its own procfs. The first
#: needs unprivileged user namespaces; the second works where only bubblewrap may
#: create them. Both die with the launcher process.
_NAMESPACE_LAUNCHERS = (
    ("unshare", "-Urpf", "--kill-child", "--mount-proc"),
    ("bwrap", "--unshare-pid", "--die-with-parent", "--ro-bind", "/", "/", "--proc", "/proc"),
)


def _start_namespace_holder() -> tuple[subprocess.Popen[str], str, dict[int, int | None]]:
    """Start a process in a new PID namespace; return it, that namespace, and its PID there with its start time."""
    refusals: list[str] = []
    for launcher in _NAMESPACE_LAUNCHERS:
        executable = shutil.which(launcher[0])
        if executable is None:
            continue
        child = subprocess.Popen(
            [executable, *launcher[1:], "sh", "-c", _HOLD_NAMESPACE],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert child.stdout is not None
        assert child.stderr is not None
        link = child.stdout.readline().strip()
        namespace = f"{link}@{child.stdout.readline().strip()}"
        if reaper.is_pid_namespace(namespace):
            pid = int(child.stdout.readline())
            return child, namespace, {pid: int(child.stdout.readline())}
        child.kill()
        refusals.append(f"{launcher[0]}: {child.stderr.read().strip()}")
        child.wait(timeout=10)
    pytest.skip("cannot create a PID namespace here: " + "; ".join(refusals))


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux PID namespaces and procfs")
def test_absence_proof_tracks_a_real_child_pid_namespace() -> None:
    """A live recorded process blocks the proof; once its namespace is gone, nothing does."""
    current = read_pid_namespace()
    if current is None or _link(current) != INITIAL_PID_NAMESPACE_LINK:
        pytest.skip("the absence proof needs the initial PID namespace")
    child, namespace, processes = _start_namespace_holder()
    try:
        assert same_pid_namespace(current)
        assert not same_pid_namespace(namespace)
        assert recorded_process_blocker(namespace, processes=processes, pgids=processes) is not None

        child.kill()
        child.wait(timeout=10)
        # Inode 1 is never a namespace, so whatever blocks it is an unrelated process
        # that hides its namespace from this user (a browser sandbox is not dumpable)
        # and that its start time cannot rule out: one born on the same tick, or one
        # in a group of the recorded number.
        unrelated = recorded_process_blocker("pid:[1]@0", processes=processes, pgids=processes)
        if unrelated is not None:
            pytest.skip(f"an unrelated process collides on {processes} here: {unrelated}")
        deadline = time.monotonic() + 10
        while (
            time.monotonic() < deadline
            and recorded_process_blocker(namespace, processes=processes, pgids=processes)
            is not None
        ):
            time.sleep(0.05)
        assert recorded_process_blocker(namespace, processes=processes, pgids=processes) is None
    finally:
        child.kill()
        child.wait(timeout=10)


# A run whose runner was recorded in another PID namespace is neither alive nor
# dead from here: the MCP server reads it on durable evidence alone and never
# probes, reaps, or signals the numbers it recorded.


def _stage_foreign_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_cancel: bool = False,
    cleanup_uncertain: bool = False,
    reader: str = NESTED_READER,
    heartbeat_age: float | None = 0.0,
) -> tuple[PhaseSweepMCP, Registry, RunStore, RunHandle]:
    """Serve the standard experiment from ``reader``'s PID namespace with one run recorded in another.

    The run's heartbeat was refreshed ``heartbeat_age`` seconds ago, as a live runner's
    is by default; ``None`` leaves it missing.
    """
    config, app, registry, store = side_effect_app(tmp_path)
    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: reader)
    handle = stage_dead_run(
        store,
        "srv-foreign",
        config,
        registry.get("srv").id,
        cleanup_uncertain=cleanup_uncertain,
        allow_cancel=allow_cancel,
        pid_namespace=RECORDED,
    )
    if heartbeat_age is not None:
        write_runner_heartbeat(store, handle.run_id, age_seconds=heartbeat_age)
    return app, registry, store, handle


def _stage_absent_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_cancel: bool = False,
    cleanup_uncertain: bool = False,
) -> tuple[PhaseSweepMCP, Registry, RunStore, RunHandle, Path]:
    """Serve a foreign run from the host's initial namespace, where none of its processes remains.

    :return tuple: Server, registry, store, handle, and the fake ``/proc`` to add blockers to.
    """
    app, registry, store, handle = _stage_foreign_run(
        tmp_path,
        monkeypatch,
        allow_cancel=allow_cancel,
        cleanup_uncertain=cleanup_uncertain,
        reader=INITIAL_READER,
    )
    proc = _fake_proc(tmp_path / "fake", monkeypatch)
    return app, registry, store, handle, proc


def _add_runner_blocker(proc: Path, handle: RunHandle) -> None:
    """Add the runner as the host sees it in a live sandbox: its numbers and start time, its namespace hidden."""
    assert handle.pid is not None and handle.pid_starttime is not None
    _write_process(
        proc, 900, nspid=[900, handle.pid], namespace=None, starttime=handle.pid_starttime
    )
    _hide_namespace(proc, 900)


def _forbid_run_signals(monkeypatch: pytest.MonkeyPatch, *modules: object) -> None:
    """Fail the test if any of ``modules`` signals a process group."""

    def refuse(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("a process outside this PID namespace must never be signalled")

    for module in modules:
        monkeypatch.setattr(module, "kill_stale_group", refuse)


def _forbid_reaping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mcp_runs,
        "reap_child",
        lambda _pid: pytest.fail("a PID from another namespace must never be waited on"),
    )


def test_foreign_namespace_runner_reads_running_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, registry, store, handle = _stage_foreign_run(tmp_path, monkeypatch)
    before = tree_snapshot(registry.state_dir)
    _forbid_reaping(monkeypatch)

    view = store.runner_view(handle)
    assert view.visibility == "unobservable"
    assert view.reason is not None
    assert RECORDED in view.reason
    assert store.runner_may_be_alive(handle)
    observation = store.observe(handle)
    assert observation.state == "running"
    assert not observation.recovery_required
    assert not observation.snapshot_recovery_required
    assert live_runs(store) == [handle]
    assert tree_snapshot(registry.state_dir) == before


def test_foreign_namespace_runner_holds_its_concurrency_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _registry, _store, handle = _stage_foreign_run(tmp_path, monkeypatch)

    with pytest.raises(ExperimentBusyError) as caught:
        app.launch("srv")

    assert handle.run_id in str(caught.value)


def test_a_blocker_between_reads_never_reads_failed_and_never_unsettles_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The absence proof is not monotonic, so only recover-run settles, and its status outlives any later proof."""
    app, registry, store, handle, proc = _stage_absent_run(tmp_path, monkeypatch)
    _forbid_run_signals(monkeypatch, mcp_recovery, mcp_tools, reaper)

    first = app.status(run_id=handle.run_id)["run"]
    _add_runner_blocker(proc, handle)
    second = app.status(run_id=handle.run_id)["run"]

    assert (first["state"], first["recovery_required"], first["runner_observable"]) == (
        "running",
        True,
        True,
    )
    assert (second["state"], second["runner_observable"]) == ("running", False)
    assert live_runs(store) == [handle]

    shutil.rmtree(proc / "900")
    recover_run(registry.state_dir, handle.run_id, confirm=True, emit=lambda _m: None)
    assert store.observe(handle).state == "failed"

    _add_runner_blocker(proc, handle)
    settled = app.status(run_id=handle.run_id)["run"]
    assert settled["state"] == "failed"
    assert settled["recovery_required"] is False


@pytest.mark.parametrize(
    ("heartbeat_age", "stale"),
    [
        pytest.param(5.0, False, id="fresh"),
        pytest.param(mcp_runs.RUNNER_HEARTBEAT_STALE_SECONDS + 30.0, True, id="stale"),
        pytest.param(None, True, id="missing"),
    ],
)
def test_a_stale_heartbeat_asks_for_recovery_without_settling_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heartbeat_age: float | None, stale: bool
) -> None:
    """A stopped heartbeat is reported to the agent as recovery; it frees, writes and signals nothing."""
    app, registry, store, handle = _stage_foreign_run(
        tmp_path, monkeypatch, heartbeat_age=heartbeat_age
    )
    _forbid_reaping(monkeypatch)
    _forbid_run_signals(monkeypatch, mcp_recovery, mcp_tools, reaper)
    before = tree_snapshot(registry.state_dir)

    observation = store.observe(handle)
    run = app.status(run_id=handle.run_id)["run"]
    awaited = asyncio.run(app.await_run(handle.run_id, timeout_seconds=0))
    latest = app.latest_run("srv")["run"]
    results = app.winners(run_id=handle.run_id)

    assert observation.runner_heartbeat_stale is stale
    # Durable evidence alone decides state and recovery; only agent reports carry the guess.
    assert (observation.state, observation.recovery_required) == ("running", False)
    for reported in (run, awaited["run"], latest):
        assert (reported["state"], reported["recovery_required"]) == ("running", stale)
        assert reported["runner_observable"] is False
        if stale:
            assert reported["failure"]["code"] == "cleanup_uncertain"
            assert "heartbeat is stale" in reported["failure"]["remediation"]
            assert "phasesweep mcp recover-run" in reported["failure"]["remediation"]
        else:
            assert reported["failure"] is None
    assert awaited["reason"] == ("recovery_required" if stale else "timeout")
    assert results["result_source"] == "current_shared_study"
    assert results["failure"] == run["failure"]
    assert live_runs(store) == [handle]
    assert tree_snapshot(registry.state_dir) == before


def test_runner_heartbeat_starts_before_launch_ready_and_refreshes_until_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader in another PID namespace never finds a reported runner without a heartbeat.

    The heartbeat exists before the identity write and the launch-ready byte, keeps
    refreshing while the runner works, and stops when the runner exits, staying
    with the run's records.
    """
    store = RunStore(tmp_path / "state")
    run_id = "r-heartbeat"
    started_at = utc_now_iso()
    claim_runner_handle(
        store,
        run_id=run_id,
        config_sha256="a" * 64,
        config_path=tmp_path / "exp.yaml",
        started_at=started_at,
        experiment_id="cancel_me",
    )
    heartbeat = store.heartbeat_path(run_id)
    interval = 0.01
    monkeypatch.setattr(mcp_runner, "RUNNER_HEARTBEAT_INTERVAL_SECONDS", interval)
    observed: dict[str, bool] = {}
    real_handshake = mcp_runner._complete_launch_handshake

    def persist_identity(**_kwargs: object) -> RunHandle:
        # The real write needs this process's /proc identity, which a sandbox can hide.
        observed["at_identity"] = heartbeat.is_file()
        pending = store.get(run_id)
        assert pending is not None
        return pending

    def report_ready(ready_fd: int, ack_fd: int, lease_fd: int) -> None:
        observed["at_ready"] = heartbeat.is_file()
        real_handshake(ready_fd, ack_fd, lease_fd)

    def await_refresh(*_args: object, **_kwargs: object) -> None:
        aged = int(time.time()) - 3600
        os.utime(heartbeat, (aged, aged))
        deadline = time.monotonic() + 10
        while heartbeat.stat().st_mtime < aged + 60:
            assert time.monotonic() < deadline, "the runner never refreshed its heartbeat"
            time.sleep(interval)
        raise ValueError("stop once the heartbeat has refreshed")

    monkeypatch.setattr(mcp_runner, "_persist_spawned_handle", persist_identity)
    monkeypatch.setattr(mcp_runner, "_complete_launch_handshake", report_ready)
    monkeypatch.setattr(RunStore, "load_config_snapshot", await_refresh)
    ready_read, ready_write = os.pipe()
    ack_read, ack_write = os.pipe()
    assert os.write(ack_write, b"A") == 1
    os.close(ack_write)
    lease_fd = os.open(os.devnull, os.O_RDONLY)
    try:
        with pytest.raises(RuntimeError, match="stop once the heartbeat has refreshed"):
            runner_main(
                [
                    *runner_argv(store, run_id),
                    "--launch-ready-fd",
                    str(ready_write),
                    "--launch-ack-fd",
                    str(ack_read),
                    "--launch-lease-fd",
                    str(lease_fd),
                ],
                cwd=tmp_path,
            )
        os.set_blocking(ready_read, False)
        assert os.read(ready_read, 1) == b"R"
    finally:
        os.close(ready_read)
        if "at_ready" not in observed:
            # The handshake closes its own descriptors only once it runs.
            for fd in (ready_write, ack_read, lease_fd):
                os.close(fd)

    assert observed == {"at_identity": True, "at_ready": True}
    assert store.status_path(run_id).is_file()
    assert stat.S_IMODE(heartbeat.stat().st_mode) == 0o600
    assert "phasesweep-runner-heartbeat" not in {thread.name for thread in threading.enumerate()}
    stopped = int(time.time()) - 3600
    os.utime(heartbeat, (stopped, stopped))
    time.sleep(interval * 10)
    assert heartbeat.stat().st_mtime == stopped


@pytest.mark.parametrize("heartbeat_age", [0.0, None], ids=["fresh", "missing"])
def test_cancel_refuses_foreign_namespace_without_signalling_or_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heartbeat_age: float | None
) -> None:
    app, registry, store, handle = _stage_foreign_run(
        tmp_path, monkeypatch, allow_cancel=True, heartbeat_age=heartbeat_age
    )
    _forbid_run_signals(monkeypatch, mcp_tools)

    with pytest.raises(RunNamespaceMismatchError, match="PID namespace") as caught:
        app.cancel(handle.run_id)

    assert "nothing was signalled" in str(caught.value)
    assert "await_run" in str(caught.value)
    assert "If get_run_status reports recovery_required, stop monitoring" in str(caught.value)
    assert "phasesweep mcp recover-run" in str(caught.value)
    assert str(registry.state_dir) not in str(caught.value)
    assert not store.cleanup_uncertain_path(handle.run_id).exists()
    assert store.observe(handle).state == "running"


@pytest.mark.parametrize("heartbeat_age", [0.0, None], ids=["fresh", "missing"])
@pytest.mark.parametrize("reader", [NESTED_READER, INITIAL_READER])
def test_recover_run_refuses_a_runner_it_cannot_prove_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str, heartbeat_age: float | None
) -> None:
    _app, registry, _store, handle = _stage_foreign_run(
        tmp_path, monkeypatch, cleanup_uncertain=True, reader=reader, heartbeat_age=heartbeat_age
    )
    if reader == INITIAL_READER:
        _add_runner_blocker(_fake_proc(tmp_path / "fake", monkeypatch), handle)
    _forbid_run_signals(monkeypatch, mcp_recovery, reaper)
    before = tree_snapshot(registry.state_dir)

    for confirm in (False, True):
        with pytest.raises(RunRecoveryError) as caught:
            recover_run(registry.state_dir, handle.run_id, confirm=confirm, emit=lambda _m: None)
        message = str(caught.value)
        assert caught.value.action is OperatorAction.FIX_CONFIG
        assert RECORDED in message
        assert reader in message
        assert "kill -9" not in message
        if reader == INITIAL_READER:
            assert "host process(es) 900" in message

    assert tree_snapshot(registry.state_dir) == before


def test_recover_run_settles_an_absent_runner_without_signalling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, registry, store, handle, _proc = _stage_absent_run(
        tmp_path, monkeypatch, cleanup_uncertain=True
    )
    _forbid_run_signals(monkeypatch, mcp_recovery, mcp_tools, reaper)
    monkeypatch.setattr(
        mcp_recovery,
        "is_same_live_process",
        lambda *_args: pytest.fail("a PID from another namespace must never be probed"),
    )
    before = tree_snapshot(registry.state_dir)
    messages: list[str] = []

    recover_run(registry.state_dir, handle.run_id, confirm=False, emit=messages.append)

    assert messages
    assert tree_snapshot(registry.state_dir) == before

    recover_run(registry.state_dir, handle.run_id, confirm=True, emit=messages.append)

    terminal = store.recorded_terminal_status(handle)
    assert terminal is not None
    assert terminal["error_class"] == "RunnerExitedWithoutStatus"
    assert terminal["cleanup_confirmed"] is True
    assert not store.cleanup_uncertain_path(handle.run_id).exists()
    observation = store.observe(handle)
    assert observation.state == "failed"
    assert not observation.recovery_required
