"""Supervised subprocess lifecycle: Popen registration, signal handler installation and forwarding, descendant cleanup, cleanup_confirmed propagation, and the launch-window deadlock guard."""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import MagicMock

import pytest

from phasesweep import run_experiment
from phasesweep.errors import UnsafeProcessCleanupError
from phasesweep.runtime import supervisor
from phasesweep.runtime.process import (
    AttemptEnd,
    read_attempt_lifecycle,
    run_supervised,
)
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    StaleProcessIdentity,
    _terminate_process_groups,
    cleanup_stale_trial_process,
    is_pid_alive,
    read_pid_namespace,
    read_stale_process_identity,
)
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
)
from tests.conftest import (
    assert_descendant_dies,
    is_pid_zombie,
    make_experiment,
)

pytestmark = pytest.mark.integration


def _report_uncertain_after_real_terminate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch group termination to clean up the group but report uncertainty."""
    import phasesweep.runtime.reaper as _reaper

    real_terminate = _reaper._terminate_process_groups

    def terminate_then_report_uncertain(
        pgids: tuple[int, ...],
        *,
        grace_seconds: float,
        guardians: Mapping[int, subprocess.Popen[bytes]] | None = None,
        cancel_signal: int = signal.SIGTERM,
    ) -> dict[int, bool]:
        real_terminate(pgids, grace_seconds=0.05, guardians=guardians, cancel_signal=cancel_signal)
        return dict.fromkeys(pgids, False)

    monkeypatch.setattr(
        "phasesweep.runtime.process._terminate_process_groups",
        terminate_then_report_uncertain,
    )


def _run_supervised(
    attempt_dir: Path,
    cmd: str,
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    attempt_id: str,
    cwd: str | None = None,
):
    """Create ``attempt_dir``, open its logs, and delegate to ``run_supervised``."""
    attempt_dir.mkdir(exist_ok=True)
    with (attempt_dir / "out.log").open("w") as fout, (attempt_dir / "err.log").open("w") as ferr:
        return run_supervised(
            cmd,
            env=env if env is not None else os.environ.copy(),
            stdout=fout,
            stderr=ferr,
            timeout=timeout,
            attempt_dir=attempt_dir,
            attempt_id=attempt_id,
            cwd=cwd,
        )


@pytest.mark.parametrize(
    ("command", "return_code", "attempt_id"),
    [
        pytest.param("kill -9 $$", -signal.SIGKILL, "failure-attempt", id="killed-trainer"),
        pytest.param("true", 0, "success-attempt", id="clean-exit"),
    ],
)
def test_run_supervised_preserves_identity_and_records_terminal_lifecycle(
    tmp_path: Path, command: str, return_code: int, attempt_id: str
) -> None:
    """Every completed attempt retains its identity and records confirmed terminal cleanup.

    Retained identity proves cleanup after an orchestrator death between process
    exit and Optuna's terminal commit, including clean trainer exits.
    """
    attempt_dir = tmp_path / "trial"
    result = _run_supervised(
        attempt_dir,
        command,
        timeout=None,
        attempt_id=attempt_id,
    )
    assert result.return_code == return_code
    identity = read_stale_process_identity(
        attempt_dir,
        expected_attempt_id=attempt_id,
    )
    assert identity.pid == result.pid
    assert identity.pgid == result.pid
    assert identity.guardian_pid not in {result.pid, os.getpid()}
    if (namespace := read_pid_namespace()) is not None:
        assert identity.pid_namespace == namespace
        assert (
            json.loads((attempt_dir / PROCESS_IDENTITY_FILE).read_text())["pid_namespace"]
            == namespace
        )
    assert identity.proc_starttime is not None
    assert identity.boot_id is not None
    assert result.duration_seconds >= 0.0
    assert (attempt_dir / PROCESS_IDENTITY_FILE).exists()
    lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_id)
    assert lifecycle is not None
    assert lifecycle.state == "exited"
    assert (lifecycle.ended_by, lifecycle.return_code) == ("trainer", return_code)
    assert lifecycle.cleanup_confirmed is True


@pytest.mark.parametrize("shutdown", [False, True], ids=["spawn-error", "shutdown"])
def test_pre_spawn_failure_records_confirmed_terminal_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shutdown: bool,
) -> None:
    """A failed or interrupted spawn cannot strand a childless attempt."""
    import phasesweep.runtime.process as process
    import phasesweep.runtime.shutdown as shutdown_mod

    def fail_before_spawn(**_kwargs: object) -> None:
        if shutdown:
            raise PhaseSweepShutdown(
                signal.SIGTERM,
                shutdown_mod.ShutdownCleanupReport(signal.SIGTERM, True, ()),
            )
        raise OSError("injected pre-spawn failure")

    monkeypatch.setattr(process, "_spawn_blocked_supervisor", fail_before_spawn)
    attempt_dir = tmp_path / "trial"

    expected = PhaseSweepShutdown if shutdown else OSError
    with pytest.raises(expected, match=None if shutdown else "injected pre-spawn failure"):
        _run_supervised(
            attempt_dir,
            "true",
            timeout=None,
            attempt_id="pre-spawn-failure",
        )

    lifecycle = read_attempt_lifecycle(
        attempt_dir,
        expected_attempt_id="pre-spawn-failure",
    )
    assert lifecycle is not None
    assert lifecycle.state == "exited"
    assert (lifecycle.ended_by, lifecycle.return_code) == ("not_started", None)
    assert lifecycle.cleanup_confirmed is True
    assert not (attempt_dir / PROCESS_IDENTITY_FILE).exists()


@pytest.mark.parametrize("controller_ending", ["guardian_lost", "cancelled", "not_started"])
def test_cleanup_retains_cancellation_after_guardian_dies_before_final_publication(
    tmp_path: Path, controller_ending: AttemptEnd
) -> None:
    """Cleanup after guardian death retains cancellation through repeated durable confirmations."""
    from phasesweep.runtime.process import _record_attempt_exited, write_attempt_lifecycle

    write_attempt_lifecycle(
        tmp_path,
        attempt_id="cancelled",
        state="terminating",
        ended_by="timed_out",
        cleanup_confirmed=False,
    )
    for _ in range(2):
        _record_attempt_exited(tmp_path, attempt_id="cancelled", ended_by=controller_ending)
        lifecycle = read_attempt_lifecycle(tmp_path, expected_attempt_id="cancelled")
        assert lifecycle is not None and lifecycle.state == "exited"
        assert (lifecycle.ended_by, lifecycle.return_code) == ("timed_out", None)
        assert lifecycle.cleanup_confirmed and lifecycle.duration_seconds is None


_STALL_IDENTITY_WRITE = """
import time
import phasesweep.runtime.reaper as reaper

real_atomic_write_text = process.atomic_write_text
def stall_identity_write(path: Path, text: str) -> None:
    if path.name != reaper.PROCESS_IDENTITY_FILE:
        real_atomic_write_text(path, text)
        return
    print(text, flush=True)
    while True:
        time.sleep(1)

process.atomic_write_text = stall_identity_write
"""


def _spawn_supervised_parent(
    tmp_path: Path, *, attempt_id: str, before_identity_commit: bool
) -> tuple[subprocess.Popen[str], Path, Path]:
    """Stage a launch parent whose supervisor a test can observe across SIGKILL.

    :param Path tmp_path: Directory holding the attempt and the trainer's start marker.
    :param str attempt_id: Attempt identifier passed to the supervisor.
    :param bool before_identity_commit: Hold the write and report the supervisor PID, or let the trainer start and wait.
    :return tuple: Parent process, attempt directory and trainer start marker.
    """
    attempt_dir = tmp_path / "trial"
    attempt_dir.mkdir()
    trainer_started = tmp_path / "trainer-started"
    trainer_pause = "" if before_identity_commit else "; time.sleep(60)"
    command = (
        f'{sys.executable} -c "from pathlib import Path; import time; '
        f"Path({str(trainer_started)!r}).write_text('started'){trainer_pause}\""
    )
    parent_setup = _STALL_IDENTITY_WRITE if before_identity_commit else ""
    parent_code = f"""
import os
from pathlib import Path
import phasesweep.runtime.process as process
{parent_setup}
env = os.environ.copy()
env["PHASESWEEP_TRIAL_DIR"] = {str(attempt_dir)!r}
with open(os.devnull, "w") as output:
    process.run_supervised(
        {command!r},
        env=env,
        stdout=output,
        stderr=output,
        timeout=None,
        attempt_dir=Path({str(attempt_dir)!r}),
        attempt_id={attempt_id!r},
    )
"""
    capture = subprocess.PIPE if before_identity_commit else None
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code], stdout=capture, stderr=capture, text=True
    )
    return parent, attempt_dir, trainer_started


def test_hard_parent_death_before_identity_commit_never_starts_trainer(tmp_path: Path) -> None:
    """The supervisor exits on acknowledgement-pipe EOF without execing the trainer."""
    parent, attempt_dir, trainer_started = _spawn_supervised_parent(
        tmp_path, attempt_id="pre-commit-attempt", before_identity_commit=True
    )
    supervisor_pid: int | None = None
    try:
        assert parent.stdout is not None
        readable, _, _ = select.select([parent.stdout], [], [], 10.0)
        assert readable, f"identity write was not reached; parent returncode={parent.poll()}"
        supervisor_pid = json.loads(parent.stdout.readline())["pid"]

        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        deadline = time.time() + 5
        while (
            is_pid_alive(supervisor_pid)
            and not is_pid_zombie(supervisor_pid)
            and time.time() < deadline
        ):
            time.sleep(0.05)

        assert not trainer_started.exists()
        assert not (attempt_dir / PROCESS_IDENTITY_FILE).exists()
        assert not is_pid_alive(supervisor_pid) or is_pid_zombie(supervisor_pid)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if supervisor_pid is not None and is_pid_alive(supervisor_pid):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(supervisor_pid, signal.SIGKILL)


def test_hard_parent_death_after_ack_leaves_recoverable_identity(tmp_path: Path) -> None:
    """Once the trainer starts, a complete identity exists and can reap its group."""
    attempt_id = "post-ack-attempt"
    parent, attempt_dir, trainer_started = _spawn_supervised_parent(
        tmp_path, attempt_id=attempt_id, before_identity_commit=False
    )
    identity = None
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            if trainer_started.exists() and (attempt_dir / PROCESS_IDENTITY_FILE).exists():
                identity = read_stale_process_identity(
                    attempt_dir,
                    expected_attempt_id=attempt_id,
                )
                break
            if parent.poll() is not None:
                pytest.fail(f"launch parent exited early with code {parent.returncode}")
            time.sleep(0.05)
        assert identity is not None

        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert cleanup_stale_trial_process(identity, subject="Trial 0 of phase 'p'") is True
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if identity is not None and is_pid_alive(identity.pid):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(identity.pgid, signal.SIGKILL)


def _spy_write_process_identity(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Wrap ``_write_process_identity`` so a test can prove it ran, without disturbing it.

    :param pytest.MonkeyPatch monkeypatch: Fixture used to wrap the writer.
    :return list[bool]: Appended to (a single ``True``) once the real writer
        has completed.
    """
    import phasesweep.runtime.process as process

    real_write_identity = process._write_process_identity
    written: list[bool] = []

    def spy(path: Path, identity: StaleProcessIdentity) -> None:
        real_write_identity(path, identity)
        written.append(True)

    monkeypatch.setattr(process, "_write_process_identity", spy)
    return written


@pytest.mark.parametrize(
    ("poison_file", "marker_name", "attempt_id"),
    [
        # The supervisor runs as a stdlib script under a PATH-only env: ``-m`` under the trainer env would import a shadowed ``phasesweep`` before ``process_identity.json`` exists.
        pytest.param(
            "phasesweep/__init__.py",
            "poison-marker",
            "poison-pythonpath",
            id="phasesweep-package",
        ),
        # Even without an ``-m phasesweep...`` import, a bare ``python`` runs ``sitecustomize``/``usercustomize`` during site initialization when their directory is importable at process start; ``-S`` disables that.
        pytest.param(
            "sitecustomize.py",
            "sitecustomize-marker",
            "poison-sitecustomize",
            id="sitecustomize",
        ),
    ],
)
def test_supervisor_never_imports_poisoned_modules_from_pythonpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    poison_file: str,
    marker_name: str,
    attempt_id: str,
) -> None:
    """A poisoned PYTHONPATH on the trainer env must never reach the supervisor pre-ACK."""
    poison_root = tmp_path / "poison"
    poison_path = poison_root / poison_file
    poison_path.parent.mkdir(parents=True)
    marker = tmp_path / marker_name
    poison_path.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('poisoned')\n"
    )

    written = _spy_write_process_identity(monkeypatch)

    attempt_dir = tmp_path / "trial"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(poison_root)
    result = _run_supervised(attempt_dir, "true", env=env, timeout=None, attempt_id=attempt_id)

    assert result.return_code == 0
    assert not marker.exists(), f"supervisor loaded the poisoned {poison_file}"
    assert written == [True], "process_identity.json was never written before exec"


def test_run_supervised_delivers_trainer_env_via_payload(tmp_path: Path) -> None:
    """The framed ack payload must still deliver the full trainer environment
    to the exec'd command."""
    attempt_dir = tmp_path / "trial"
    out_path = tmp_path / "env-var.txt"
    env = os.environ.copy()
    env["PHASESWEEP_TEST_MARKER"] = "trial-env-value"
    cmd = (
        f'{sys.executable} -c "import os, pathlib; '
        f"pathlib.Path({str(out_path)!r}).write_text(os.environ['PHASESWEEP_TEST_MARKER'])\""
    )
    result = _run_supervised(attempt_dir, cmd, env=env, timeout=None, attempt_id="env-flow-attempt")

    assert result.return_code == 0
    assert out_path.read_text() == "trial-env-value"


def test_run_supervised_enters_payload_cwd_before_exec(tmp_path: Path) -> None:
    """The supervisor chdirs into the payload's working directory before exec,
    so relative-path trainer commands resolve against the execution contract's
    cwd."""
    attempt_dir = tmp_path / "trial"
    trainer_home = tmp_path / "trainer_home"
    trainer_home.mkdir()

    result = _run_supervised(
        attempt_dir, "pwd", timeout=None, attempt_id="cwd-attempt", cwd=str(trainer_home)
    )

    assert result.return_code == 0
    assert (attempt_dir / "out.log").read_text().strip() == str(trainer_home)


_SIGTERM_IGNORING_CHILD_SCRIPT = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
)


def test_timeout_kills_descendant_when_root_exits_after_sigterm(tmp_path: Path) -> None:
    """Timeout cleanup kills a SIGTERM-ignoring child after its root shell exits."""
    attempt_dir = tmp_path / "trial"
    marker = tmp_path / "child_pid.txt"

    # Inline Python child + parent so the test is self-contained.
    parent_script = (
        f"import os, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {_SIGTERM_IGNORING_CHILD_SCRIPT!r}]); "
        f"open({str(marker)!r}, 'w').write(str(p.pid)); "
        f"sys.stdout.flush(); "
        # Parent exits cleanly (and immediately) on SIGTERM, abandoning child.
        f"import signal as _s; "
        f"_s.signal(_s.SIGTERM, lambda *_: (sys.stdout.flush(), os._exit(0))); "
        f"time.sleep(60)"
    )
    cmd = f"python -c {parent_script!r}"

    result = _run_supervised(attempt_dir, cmd, timeout=2.0, attempt_id="timeout-attempt")

    assert result.timed_out, "trial should have hit the configured timeout"
    assert marker.exists(), "child PID marker was never written; test setup is wrong"

    child_pid = int(marker.read_text().strip())

    # The child must be dead within a reasonable window after run_supervised returns.
    # If _kill_group only waited for the root, the child would still be alive here.
    assert_descendant_dies(
        child_pid, on_timeout_msg=f"timeout left descendant process {child_pid} alive"
    )


@pytest.mark.parametrize(
    ("timeout", "cleanup_confirmed"),
    [
        pytest.param(None, True, id="unbounded-cleanup-confirmed"),
        pytest.param(30.0, True, id="deadline-cleanup-confirmed"),
        pytest.param(30.0, False, id="deadline-cleanup-uncertain"),
    ],
)
def test_unexpected_status_read_failure_preserves_cleanup_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout: float | None,
    cleanup_confirmed: bool,
) -> None:
    """A post-launch wait failure cannot leave an untracked trainer running."""
    import phasesweep.runtime.process as process
    import phasesweep.runtime.shutdown as shutdown

    attempt_dir = tmp_path / "trial"
    real_read_exact = process._supervisor.read_exact
    real_fd_ready = process.fd_ready

    def fail_execution_status_read(*_args: object, **_kwargs: object) -> NoReturn:
        raise OSError("injected execution status read failure")

    def fail_status_wait(fd: int, *, timeout: float, write: bool = False) -> bool:
        if write:
            return real_fd_ready(fd, timeout=timeout, write=True)
        fail_execution_status_read()

    def read_ready_then_arm_failure(fd: int, size: int) -> bytes | None:
        frame = real_read_exact(fd, size)
        monkeypatch.setattr(process.os, "read", fail_execution_status_read)
        monkeypatch.setattr(process, "fd_ready", fail_status_wait)
        return frame

    monkeypatch.setattr(process._supervisor, "read_exact", read_ready_then_arm_failure)
    if not cleanup_confirmed:
        _report_uncertain_after_real_terminate(monkeypatch)

    error_type = OSError if cleanup_confirmed else UnsafeProcessCleanupError
    message = (
        "injected execution status read failure"
        if cleanup_confirmed
        else "could not be confirmed gone"
    )
    with pytest.raises(error_type, match=message) as excinfo:
        _run_supervised(
            attempt_dir,
            "exec sleep 30",
            timeout=timeout,
            attempt_id="status-read-failure",
        )

    if not cleanup_confirmed:
        assert isinstance(excinfo.value.__cause__, OSError)
    identity = read_stale_process_identity(
        attempt_dir,
        expected_attempt_id="status-read-failure",
    )
    assert not supervisor.group_alive(identity.pgid)
    with shutdown._lock:
        assert identity.pgid not in shutdown._active_children
    lifecycle = read_attempt_lifecycle(
        attempt_dir,
        expected_attempt_id="status-read-failure",
    )
    assert lifecycle is not None
    assert lifecycle.state == "exited"
    assert lifecycle.cleanup_confirmed is True
    assert (lifecycle.ended_by, lifecycle.return_code) == ("cancelled", None)
    assert lifecycle.duration_seconds is not None and lifecycle.duration_seconds >= 0


@pytest.mark.skipif(
    sys.platform != "linux", reason="reads Linux procfs SigBlk for the exec'd trainer"
)
def test_trainer_starts_with_unblocked_shutdown_signals(tmp_path: Path) -> None:
    """The exec'd trainer receives unblocked shutdown signals despite launch-time deferral."""
    attempt_dir = tmp_path / "trial"
    status_out = tmp_path / "status.txt"
    cmd = f"cp /proc/self/status {status_out}"

    result = _run_supervised(attempt_dir, cmd, timeout=30.0, attempt_id="mask-attempt")

    assert result.return_code == 0
    blocked = int(status_out.read_text().split("SigBlk:")[1].split()[0], 16)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        assert not blocked & (1 << (sig - 1)), f"signal {sig} is blocked in the trainer"


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(
            "phasesweep.runtime.process._write_process_identity",
            id="identity-persisted-before-payload",
        ),
        pytest.param(
            "phasesweep.engine.phase.prepare_trainer_input",
            id="input-prepared-before-lease",
        ),
    ],
)
def test_phase_deadline_expiring_before_payload_prevents_trainer_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A phase deadline consumed at either launch boundary prevents trainer execution."""
    marker = tmp_path / "trainer_ran.txt"
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trial_command=f"touch {marker} && echo x=1.0 {{overrides}}",
        n_trials=1,
        timeout_seconds_per_phase=0.2,
    )
    module_name, name = target.rsplit(".", 1)
    module = import_module(module_name)
    original = getattr(module, name)

    def delayed_call(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)
        time.sleep(0.5)
        return result

    monkeypatch.setattr(module, name, delayed_call)

    with pytest.raises(TimeoutError, match=r"timeout_seconds_per_phase=0\.2 before it finished a"):
        run_experiment(experiment)
    assert not marker.exists(), "trainer started after the phase deadline expired"


@pytest.mark.parametrize("state", ["Z", "X"])
@pytest.mark.parametrize(
    ("unreadable_pgid", "expected_alive"),
    [
        pytest.param(9999, False, id="unrelated-entry-is-irrelevant"),
        pytest.param(1234, True, id="possible-member-keeps-lease"),
        pytest.param(ProcessLookupError, False, id="vanished-entry-is-irrelevant"),
        pytest.param(PermissionError, True, id="unknown-group-keeps-lease"),
    ],
)
def test_group_probe_ignores_only_proven_unrelated_entries(
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    unreadable_pgid: int | type[OSError],
    expected_alive: bool,
) -> None:
    """A Z/X group is gone only when ``getpgid`` proves each unreadable entry outside it.

    The ``Z`` member lists only its own thread, as a dead, unreaped zombie does.
    """

    def fake_getpgid(target: int) -> int:
        if isinstance(unreadable_pgid, int):
            return unreadable_pgid
        raise unreadable_pgid(target)

    monkeypatch.setattr(supervisor, "sys", SimpleNamespace(platform="linux"))

    real_open = builtins.open

    def fake_open(path: str, mode: str = "r", *args: object, **kwargs: object):
        if path == "/proc/11/stat":
            return io.BytesIO(f"11 (trainer) {state} 1 1234 0".encode())
        if path == "/proc/22/stat":
            raise PermissionError(path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("phasesweep.runtime.supervisor.os.killpg", lambda *_args: None)
    entries = MagicMock()
    entries.__iter__.return_value = (SimpleNamespace(name="11"), SimpleNamespace(name="22"))
    tasks = MagicMock()
    tasks.__enter__.return_value = tasks
    tasks.__iter__.return_value = (SimpleNamespace(name="11"),)
    listings = {"/proc": entries, "/proc/11/task": tasks}
    monkeypatch.setattr("phasesweep.runtime.supervisor.os.scandir", listings.__getitem__)
    monkeypatch.setattr("phasesweep.runtime.supervisor.os.getpgid", fake_getpgid)
    monkeypatch.setattr(builtins, "open", fake_open)

    assert supervisor.group_alive(1234) is expected_alive


def test_terminate_process_groups_shares_grace_across_groups(tmp_path: Path) -> None:
    """Two SIGTERM-ignoring groups burn ONE shared grace window, not one each.

    The shutdown handler kills every active trial group of an ``n_jobs > 1``
    phase through this path; serial escalation would multiply worst-case
    shutdown latency by the trial parallelism.
    """
    grace = 3.0
    procs: list[subprocess.Popen] = []
    try:
        for idx in range(2):
            ready = tmp_path / f"ready_{idx}"
            script = (
                "import pathlib, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"pathlib.Path({str(ready)!r}).touch(); "
                "time.sleep(60)"
            )
            procs.append(subprocess.Popen([sys.executable, "-c", script], start_new_session=True))
        deadline = time.time() + 10.0
        while not all((tmp_path / f"ready_{i}").exists() for i in range(2)):
            if time.time() > deadline:
                pytest.fail("children never installed their SIGTERM ignore handlers")
            time.sleep(0.02)

        start = time.monotonic()
        verdicts = _terminate_process_groups(tuple(proc.pid for proc in procs), grace_seconds=grace)
        elapsed = time.monotonic() - start
    finally:
        for proc in procs:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)

    assert verdicts == {proc.pid: True for proc in procs}
    # Serial escalation pays a full grace per group (>= 2 * grace); sharing leaves a grace of slack.
    assert elapsed < 2 * grace, f"escalation took {elapsed:.2f}s; grace not shared"


@pytest.mark.parametrize(
    ("n_trials", "n_jobs", "gpu_ids", "failure_limit"),
    [
        pytest.param(1, 1, None, 5, id="serial-optimize-raises"),
        pytest.param(2, 2, [0], 100, id="parallel-fatal-slot-stops-queued-gpu-worker"),
    ],
)
def test_uncertain_cleanup_aborts_without_reusing_gpu_and_preserves_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n_trials: int,
    n_jobs: int,
    gpu_ids: list[int] | None,
    failure_limit: int,
) -> None:
    """Unsafe cleanup stops launches and preserves forensic CSV on both optimize exit paths.

    Serial optimize propagates the exception directly. Parallel optimize can
    absorb worker exceptions, so its fatal slot must re-raise after draining.
    With one GPU and two workers the abort is recorded before releasing the
    lease, preventing the queued worker from launching onto an unresolved group.
    """
    _report_uncertain_after_real_terminate(monkeypatch)
    if gpu_ids is not None:
        monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: ["0"])

    exp = make_experiment(
        workdir=tmp_path / "runs",
        n_trials=n_trials,
        n_jobs=n_jobs,
        gpu_ids=gpu_ids,
        # Long enough for a busy machine to start the trainer and record its identity.
        timeout_seconds_per_trial=1.0,
        max_consecutive_failures=failure_limit,
        trial_command=f"{sys.executable} -c 'import time; time.sleep(60)' {{overrides}}",
    )
    phase_dir = tmp_path / "runs" / exp.experiment / exp.phases[0].name

    try:
        with pytest.raises(UnsafeProcessCleanupError):
            run_experiment(exp)

        launched_identities = sorted(phase_dir.glob(f"attempts/*/{PROCESS_IDENTITY_FILE}"))
        assert len(launched_identities) == 1, (
            f"A queued trial launched after unsafe cleanup. "
            f"Found identities: {[p.parent.name for p in launched_identities]}. "
            "Unsafe cleanup must hard-abort BEFORE the GPU lease is released "
            "to a queued worker."
        )
        csv_path = phase_dir / "trials.csv"
        assert csv_path.exists(), (
            f"trials.csv missing after hard abort. Forensic data must survive "
            f"every exit path. Looked at {csv_path}."
        )
        content = csv_path.read_text()
        assert "number" in content and "state" in content, (
            f"CSV header missing expected columns: {content[:200]!r}"
        )
        assert content.count("\n") >= 2, f"CSV has no trial rows, only header: {content!r}"
        assert "FAIL" in content, f"CSV missing FAIL row for hard-aborted trial: {content!r}"
    finally:
        for identity_file in phase_dir.glob(f"attempts/*/{PROCESS_IDENTITY_FILE}"):
            with contextlib.suppress(Exception):
                os.killpg(json.loads(identity_file.read_text())["pgid"], signal.SIGKILL)
