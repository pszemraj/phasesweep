"""GPU pool: explicit IDs, autodetection, host locks, and no-GPU policy."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import resource
import shlex
import shutil
import signal
import sys
import threading
import time
from contextlib import suppress
from types import SimpleNamespace

import pytest

from phasesweep.errors import GpuConfigurationError
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.runtime import gpu
from phasesweep.runtime.files import open_lock_file
from phasesweep.runtime.gpu import (
    GpuLeaseCancelledError,
    GpuLeaseTimeoutError,
    GpuPool,
    _detect_gpu_indices,
    _try_host_gpu_lease,
)
from phasesweep.runtime.process import run_supervised
from phasesweep.runtime.shutdown import PhaseSweepShutdown, _shutdown_handler
from tests.conftest import make_experiment, use_guardian_timing

# Bound before any monkeypatching so live tests can restore the real probe.
_real_detect_gpu_indices = _detect_gpu_indices


def test_gpu_module_describes_same_lock_directory_coordination() -> None:
    """The GPU lease description stays within the supported single-user scope."""
    assert gpu.__doc__ is not None
    assert "coordinate only orchestrators sharing a lock directory." in gpu.__doc__
    assert "cross-user" not in gpu.__doc__


@pytest.fixture(autouse=True)
def deterministic_gpu_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    """List sixteen GPUs so explicit and ambient indices resolve deterministically.

    Tests that exercise inventory discovery replace this probe or restore the
    real one.
    """
    monkeypatch.setattr("phasesweep.config.models.sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_gpu_indices", lambda: [str(index) for index in range(16)]
    )


def test_gpu_pool_fails_on_missing_gpus_parallel(monkeypatch):
    """n_jobs > 1 with no GPUs and allow_no_gpu=False must raise, not silently degrade."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: [])
    with pytest.raises(GpuConfigurationError) as refused:
        GpuPool.for_phase(make_experiment(n_jobs=4).phases[0])
    assert str(refused.value) == (
        "n_jobs=4 needs a GPU or allow_no_gpu_isolation: true, and no GPU was found."
    )
    assert refused.value.remediation is None


def test_whole_node_policy_cancels_while_waiting_for_host_lock(tmp_path, monkeypatch) -> None:
    """An abort wakes a whole-node request after it releases partial leases."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    lock_path = tmp_path / "gpu_1.lock"
    attempted_locked_device = threading.Event()
    result: list[BaseException] = []
    original_try_host_lease = _try_host_gpu_lease

    def signal_locked_attempt(device: str):
        lease = original_try_host_lease(device)
        if device == "1":
            attempted_locked_device.set()
        return lease

    with open_lock_file(lock_path) as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        monkeypatch.setattr("phasesweep.runtime.gpu._try_host_gpu_lease", signal_locked_attempt)
        pool = GpuPool.for_phase(make_experiment(gpu_ids=[0, 1], gpu_policy="whole_node").phases[0])

        def acquire() -> None:
            try:
                with pool.acquire():
                    pytest.fail("the held host lock should prevent acquisition")
            except BaseException as exc:
                result.append(exc)

        worker = threading.Thread(target=acquire)
        worker.start()
        try:
            assert attempted_locked_device.wait(timeout=1.0)
        finally:
            pool.cancel_waiters()
            worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert len(result) == 1
    assert isinstance(result[0], GpuLeaseCancelledError)
    assert pool._available == [tuple(pool._devices)]

    competitor = GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])
    with competitor.acquire(deadline=time.monotonic() + 1.0) as assignment:
        assert assignment.visible_devices == "0"


def test_shutdown_wakes_a_lease_wait_blocked_on_a_busy_local_slot(tmp_path, monkeypatch) -> None:
    """The shutdown handler ends a deadline-less wait at once, before the slot frees, naming its signal."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    pool = GpuPool.for_phase(make_experiment(gpu_ids=[3]).phases[0])
    result: list[BaseException] = []
    blocked = threading.Event()

    class _ObservedCondition(threading.Condition):
        def wait(self, timeout: float | None = None) -> bool:
            blocked.set()
            return threading.Condition.wait(self, timeout)

    pool._condition = _ObservedCondition()

    def wait_for_the_slot() -> None:
        try:
            with pool.acquire():
                result.append(AssertionError("acquired a slot during a shutdown"))
        except BaseException as exc:
            result.append(exc)

    with pool.acquire():
        waiter = threading.Thread(target=wait_for_the_slot)
        waiter.start()
        assert blocked.wait(5.0)
        with pytest.raises(PhaseSweepShutdown):
            _shutdown_handler(signal.SIGINT, None)
        # Still holding the slot: only the handler's wake can end the wait.
        waiter.join(timeout=2.0)
        assert not waiter.is_alive()

    assert len(result) == 1
    assert isinstance(result[0], GpuLeaseCancelledError)
    assert "shutdown signal SIGINT" in str(result[0])


def test_cuda_discovery_fails_when_nvidia_smi_is_broken_on_gpu_host(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Automatic discovery on a GPU host with a failed probe needs an explicit opt-in."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: [])
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: True)

    with pytest.raises(GpuConfigurationError) as refused:
        GpuPool.for_phase(make_experiment().phases[0])
    assert str(refused.value) == "nvidia-smi lists no GPU here, but the driver reports one."
    assert refused.value.remediation is None

    with caplog.at_level(logging.WARNING, logger="phasesweep.runtime.gpu"):
        pool = GpuPool.for_phase(make_experiment(allow_no_gpu_isolation=True).phases[0])
    with pool.acquire() as assignment:
        assert assignment.visible_devices is None
    assert pool._devices == []
    assert any("allow_no_gpu_isolation: true" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    ("ambient", "inventory"),
    [
        pytest.param("1", ["0"], id="absent-index"),
        pytest.param("00", ["0"], id="noncanonical-index"),
        pytest.param("GPU-unresolved", ["0"], id="uuid"),
        pytest.param("0,-1", ["0"], id="mixed-sentinel"),
        pytest.param(",,,", ["0"], id="no-tokens"),
        pytest.param(",0", ["0"], id="leading-empty"),
        pytest.param("0, ,1", ["0", "1"], id="empty-between-indices"),
        pytest.param("0,", ["0"], id="trailing-empty"),
        pytest.param("0", [], id="missing-inventory"),
    ],
)
def test_ambient_cuda_visibility_refuses_unresolved_mask_on_gpu_host(
    monkeypatch: pytest.MonkeyPatch, ambient: str, inventory: list[str]
) -> None:
    """A GPU host refuses an unusable ambient mask even with the CPU-only opt-in."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ambient)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: inventory)
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: True)

    with pytest.raises(GpuConfigurationError) as refused:
        GpuPool.for_phase(make_experiment(allow_no_gpu_isolation=True).phases[0])

    assert f"Ambient CUDA_VISIBLE_DEVICES={ambient!r}" in str(refused.value)
    assert ("nvidia-smi lists no GPU" in str(refused.value)) is (not inventory)
    assert refused.value.remediation is None
    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    step = (
        "unset `CUDA_VISIBLE_DEVICES` or set it to `nvidia-smi` indices"
        if inventory
        else "host shell with GPU access"
    )
    assert step.casefold() in refused.value.remediation.casefold()
    assert failure["remediation"] == (
        "`CUDA_VISIBLE_DEVICES` in this MCP server's environment does not name GPUs that "
        "nvidia-smi lists."
        if inventory
        else "nvidia-smi lists no GPU for this MCP server."
    )


@pytest.mark.parametrize(
    ("ambient", "visible"),
    [
        pytest.param("2,5", "2", id="numeric-devices"),
        pytest.param("", "", id="empty-disable-sentinel"),
        pytest.param("-1", "-1", id="minus-one-disable-sentinel"),
    ],
)
def test_single_job_pins_ambient_cuda_visibility(monkeypatch, ambient, visible) -> None:
    """Select one numeric device or preserve the ambient empty CUDA-disable decision."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ambient)
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: True)
    pool = GpuPool.for_phase(make_experiment().phases[0])
    with pool.acquire() as gid:
        assert gid.visible_devices == visible


def test_configured_cuda_visibility_overrides_ambient_for_pool(monkeypatch) -> None:
    """Pool locks follow the trainer's configured environment override."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")

    pool = GpuPool.for_phase(make_experiment().phases[0], cuda_visible_devices="3")

    with pool.acquire() as gid:
        assert gid.visible_devices == "3"


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        pytest.param(
            "GPU-32ad40d6-019f-386a-321d-3901216c78ad", "are not nvidia-smi indices", id="uuid"
        ),
        pytest.param("03", "are not nvidia-smi indices", id="other-spelling"),
        pytest.param("\u0660", "are not nvidia-smi indices", id="non-ascii-digit"),
        pytest.param("16", "not in the nvidia-smi inventory", id="absent"),
        pytest.param(",0", "empty", id="leading-empty"),
        pytest.param("0,,1", "empty", id="empty-between-indices"),
    ],
)
def test_cuda_entries_must_be_listed_indices(
    tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture, entry: str, error: str
) -> None:
    """Visibility must spell an index as nvidia-smi lists it, so one card has one lock name: a configured entry that does not is refused, an ambient one is warned about and disabled."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    with pytest.raises(GpuConfigurationError, match=error):
        GpuPool.for_phase(make_experiment().phases[0], cuda_visible_devices=entry)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", entry)
    with caplog.at_level(logging.WARNING, logger="phasesweep.runtime.gpu"):
        pool = GpuPool.for_phase(make_experiment().phases[0])
    with pool.acquire() as assignment:
        assert assignment.visible_devices == ""
        assert assignment.lease_fds == ()
    assert "Ambient CUDA_VISIBLE_DEVICES" in caplog.text
    assert list(tmp_path.glob("gpu_*.lock")) == []


def test_unresolved_ambient_mask_is_not_an_explicit_cpu_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale shell setting cannot authorize parallel CPU trials without isolation."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(gpu, "_detect_gpu_indices", lambda: [])
    with pytest.raises(GpuConfigurationError, match="n_jobs=2 needs a GPU or allow_no_gpu"):
        GpuPool.for_phase(make_experiment(n_jobs=2).phases[0])
    pool = GpuPool.for_phase(make_experiment(n_jobs=2, allow_no_gpu_isolation=True).phases[0])
    with pool.acquire() as assignment:
        assert assignment.visible_devices == ""


def test_gpu_pool_skips_host_locked_gpu(tmp_path, monkeypatch) -> None:
    """A second phasesweep process must not double-book a host-locked GPU, whose lock the index names."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    lock_path = tmp_path / "gpu_3.lock"
    holder_marker = "holder-pid\n"
    with open_lock_file(lock_path) as held:
        held.write(holder_marker)
        held.flush()
        fcntl.flock(held, fcntl.LOCK_EX)
        pool = GpuPool.for_phase(make_experiment(gpu_ids=[3, 4]).phases[0])
        with pool.acquire() as gid:
            assert gid.visible_devices == "4"
        assert lock_path.read_text() == holder_marker
        fcntl.flock(held, fcntl.LOCK_UN)


@pytest.mark.integration
def test_gpu_lease_survives_orchestrator_hard_exit(tmp_path, monkeypatch) -> None:
    """A guardian retains the lock through FD scrubbing, parent death, and descendants."""
    locks = tmp_path / "locks"
    locks.mkdir()
    locks.chmod(0o700)
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: locks)
    started = tmp_path / "trainer_started"
    worker = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    trainer = (
        "import json, os, subprocess, sys, time; "
        "os.closerange(3, 1048576); "
        f"worker = subprocess.Popen([sys.executable, '-c', {worker!r}]); "
        "state = {'root_pid': os.getpid(), 'pgid': os.getpgrp(), "
        "'worker_pid': worker.pid}; "
        f"open({str(started)!r}, 'w').write(json.dumps(state)); "
        "time.sleep(0.3)"
    )
    command = shlex.join([sys.executable, "-c", trainer])
    orchestrator_pid = os.fork()
    reaped = False
    trainer_pgid: int | None = None
    worker_pid: int | None = None
    if orchestrator_pid == 0:
        try:
            attempt_dir = tmp_path / "attempt"
            attempt_dir.mkdir()
            pool = GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])
            with (
                pool.acquire() as assignment,
                (attempt_dir / "stdout.log").open("w") as stdout,
                (attempt_dir / "stderr.log").open("w") as stderr,
            ):
                run_supervised(
                    command,
                    env=os.environ.copy(),
                    stdout=stdout,
                    stderr=stderr,
                    timeout=10.0,
                    attempt_dir=attempt_dir,
                    attempt_id="hard-exit-attempt",
                    held_lock_fds=assignment.lease_fds,
                )
        except BaseException:
            os._exit(1)
        os._exit(0)

    try:
        marker_deadline = time.monotonic() + 5.0
        while not started.is_file() and time.monotonic() < marker_deadline:
            exited, _ = os.waitpid(orchestrator_pid, os.WNOHANG)
            if exited:
                reaped = True
                pytest.fail("orchestrator exited before the trainer started")
            time.sleep(0.01)
        assert started.is_file()
        state = json.loads(started.read_text())
        root_pid = int(state["root_pid"])
        trainer_pgid = int(state["pgid"])
        worker_pid = int(state["worker_pid"])

        os.kill(orchestrator_pid, signal.SIGKILL)
        os.waitpid(orchestrator_pid, 0)
        reaped = True

        # The direct trainer exits, but its SIGTERM-ignoring worker remains.
        # The lease must stay held at this exact boundary, while the worker lives.
        root_exit_deadline = time.monotonic() + 2.0
        while time.monotonic() < root_exit_deadline:
            try:
                os.kill(root_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            pytest.fail("trainer root did not exit before descendant lease check")
        os.kill(worker_pid, 0)

        competitor = GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])
        with (
            pytest.raises(GpuLeaseTimeoutError, match="stopped at the phase or run deadline"),
            competitor.acquire(deadline=time.monotonic() + 0.1),
        ):
            pass

        os.kill(worker_pid, signal.SIGKILL)
        worker_pid = None
        with competitor.acquire(deadline=time.monotonic() + 5.0) as assignment:
            assert assignment.visible_devices == "0"
    finally:
        if not reaped:
            with suppress(ProcessLookupError):
                os.kill(orchestrator_pid, signal.SIGKILL)
            with suppress(ChildProcessError):
                os.waitpid(orchestrator_pid, 0)
        if trainer_pgid is not None and trainer_pgid != os.getpgrp():
            with suppress(ProcessLookupError):
                os.killpg(trainer_pgid, signal.SIGKILL)
        if worker_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.integration
@pytest.mark.parametrize("listing", [True, False], ids=["fd-listing", "no-fd-listing"])
def test_trainer_inherits_no_lease_descriptor_and_closing_does_not_walk_the_limit(
    tmp_path, monkeypatch, listing
) -> None:
    """A high-numbered lease descriptor never reaches the trainer. The launch child closes the descriptors it lists as open instead of every number up to ``RLIMIT_NOFILE``, and closes the whole range only when neither ``/proc/self/fd`` nor ``/dev/fd`` can be read."""
    walks = tmp_path / "closerange_calls"
    use_guardian_timing(
        monkeypatch,
        tmp_path,
        settle_seconds=0.2,
        term_grace_seconds=0.2,
        patch=f"""
        real_closerange = guardian.os.closerange
        def recorded(low: int, high: int) -> None:
            with open({str(walks)!r}, "a") as calls:
                calls.write(f"{{low}} {{high}}\\n")
            real_closerange(low, high)
        guardian.os.closerange = recorded
        if not {listing!r}:
            def unreadable(path: str) -> list[str]:
                raise FileNotFoundError(path)
            guardian.os.listdir = unreadable
        """,
    )
    seen = tmp_path / "open_fds.json"
    lease_fd_number = min(3000, resource.getrlimit(resource.RLIMIT_NOFILE)[0] - 1)
    trainer = (
        "import json, os\n"
        "open_fds = []\n"
        f"for fd in range(3, {lease_fd_number + 1}):\n"
        "    try:\n"
        "        os.fstat(fd)\n"
        "    except OSError:\n"
        "        continue\n"
        "    open_fds.append(fd)\n"
        f"open({str(seen)!r}, 'w').write(json.dumps(open_fds))\n"
    )
    lease = tmp_path / "gpu.lock"
    with lease.open("w") as held:
        high_fd = fcntl.fcntl(held.fileno(), fcntl.F_DUPFD_CLOEXEC, lease_fd_number)
        try:
            with (tmp_path / "out.log").open("w") as out, (tmp_path / "err.log").open("w") as err:
                result = run_supervised(
                    shlex.join([sys.executable, "-c", trainer]),
                    env=os.environ.copy(),
                    stdout=out,
                    stderr=err,
                    timeout=30.0,
                    attempt_dir=tmp_path,
                    attempt_id="fd-scrub",
                    held_lock_fds=(high_fd,),
                )
        finally:
            os.close(high_fd)

    assert result.return_code == 0, (tmp_path / "err.log").read_text()
    assert json.loads(seen.read_text()) == []
    assert walks.exists() is not listing


@pytest.mark.live
@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi is not installed")
def test_real_nvidia_smi_lists_index_zero(monkeypatch) -> None:
    """On real GPU hardware, nvidia-smi lists index 0 in the spelling gpu_ids: [0] resolves to."""
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", _real_detect_gpu_indices)
    indices = _real_detect_gpu_indices()
    if not indices:
        pytest.skip("nvidia-smi is installed but reports no CUDA devices")

    assert indices[0] == "0"
    assert GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])._devices == ["0"]
