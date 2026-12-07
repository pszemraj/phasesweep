"""GPU pool: explicit IDs, autodetection, host locks, and no-GPU policy."""

from __future__ import annotations

import fcntl
import json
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

from phasesweep.errors import GpuConfigurationError, operator_step
from phasesweep.runtime.files import open_lock_file
from phasesweep.runtime.gpu import (
    GpuDevice,
    GpuLeaseCancelledError,
    GpuLeaseTimeoutError,
    GpuPool,
    _detect_gpu_inventory,
    _try_host_gpu_lease,
)
from phasesweep.runtime.process import run_supervised
from phasesweep.runtime.shutdown import PhaseSweepShutdown, _shutdown_handler
from tests.conftest import make_experiment, use_guardian_timing

# Bound before any monkeypatching so live tests can restore the real probe.
_real_detect_gpu_inventory = _detect_gpu_inventory
_TEST_UUID_MAP = {str(index): f"GPU-test-{index}" for index in range(16)}


@pytest.fixture(autouse=True)
def deterministic_gpu_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep autodetection CPU-only while explicit GPU indices resolve deterministically.

    Tests that exercise inventory discovery replace this probe or restore the
    real one.
    """
    monkeypatch.setattr("phasesweep.config.models.sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_gpu_inventory",
        lambda: ([], dict(_TEST_UUID_MAP)),
    )


def test_gpu_pool_fails_on_missing_gpus_parallel(monkeypatch):
    """n_jobs > 1 with no GPUs and allow_no_gpu=False must raise, not silently degrade."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(GpuConfigurationError) as refused:
        GpuPool.for_phase(make_experiment(n_jobs=4).phases[0])
    # Explicit gpu_ids resolve through the same empty inventory (see the unreadable-map test
    # below), so the one way out is the opt-in.
    assert str(refused.value) == "n_jobs=4 but no GPUs detected."
    assert operator_step(refused.value) == (
        "Set allow_no_gpu_isolation: true for a CPU-only parallel sweep."
    )


def test_whole_node_policy_cancels_while_waiting_for_host_lock(tmp_path, monkeypatch) -> None:
    """An abort wakes a whole-node request after it releases partial leases."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    lock_path = tmp_path / f"gpu_{GpuDevice('1', _TEST_UUID_MAP['1']).lock_name}.lock"
    attempted_locked_device = threading.Event()
    result: list[BaseException] = []
    original_try_host_lease = _try_host_gpu_lease

    def signal_locked_attempt(device: GpuDevice):
        lease = original_try_host_lease(device)
        if device.visible_token == "1":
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


@pytest.mark.parametrize(("ambient", "visible"), [("0,1", ""), (None, None)])
def test_ambient_cuda_visibility_fails_when_nvidia_smi_is_broken_on_gpu_host(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ambient: str | None,
    visible: str | None,
) -> None:
    """A GPU host with a failed inventory probe refuses unless fail-open is explicit."""
    if ambient is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ambient)
        monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_inventory", lambda: ([], {}))
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: True)

    with pytest.raises(GpuConfigurationError, match="could not enumerate GPUs.*no GPU locks"):
        GpuPool.for_phase(make_experiment().phases[0])

    pool = GpuPool.for_phase(make_experiment(allow_no_gpu_isolation=True).phases[0])
    with pool.acquire() as assignment:
        assert assignment.visible_devices == visible
    # The pool hands its warnings to the caller that knows the phase, not to the log.
    assert caplog.records == []
    notices = " ".join(pool.notices)
    if ambient is None:
        assert pool._devices == []
        assert "allow_no_gpu_isolation: true" in notices
    else:
        assert "trials run without GPU host locks and with CUDA_VISIBLE_DEVICES=''" in notices
        assert "or CUDA isolation" not in notices


@pytest.mark.parametrize(
    ("ambient", "visible"),
    [
        pytest.param("2,5", "2", id="numeric-devices"),
        pytest.param("", "", id="empty-disable-sentinel"),
    ],
)
def test_single_job_pins_ambient_cuda_visibility(monkeypatch, ambient, visible) -> None:
    """Select one numeric device or preserve the ambient empty CUDA-disable decision."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ambient)
    pool = GpuPool.for_phase(make_experiment().phases[0])
    with pool.acquire() as gid:
        assert gid.visible_devices == visible


def test_configured_cuda_visibility_overrides_ambient_for_pool(monkeypatch) -> None:
    """Pool locks follow the trainer's configured environment override."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_gpu_inventory", lambda: ([], {"0": "GPU-configured"})
    )

    pool = GpuPool.for_phase(make_experiment().phases[0], cuda_visible_devices="GPU-configured")

    with pool.acquire() as gid:
        assert gid.visible_devices == "GPU-configured"


def test_gpu_pool_skips_host_locked_gpu(tmp_path, monkeypatch) -> None:
    """A second phasesweep process must not double-book a host-locked GPU."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    lock_path = tmp_path / f"gpu_{GpuDevice('3', _TEST_UUID_MAP['3']).lock_name}.lock"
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
                    gpu_lease_fds=assignment.lease_fds,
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
            pytest.raises(GpuLeaseTimeoutError, match="Wallclock deadline"),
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
                    gpu_lease_fds=(high_fd,),
                )
        finally:
            os.close(high_fd)

    assert result.return_code == 0, (tmp_path / "err.log").read_text()
    assert json.loads(seen.read_text()) == []
    assert walks.exists() is not listing


@pytest.mark.parametrize(
    ("uuid", "ambient"),
    [
        ("GPU-32ad40d6-019f-386a-321d-3901216c78ad", False),
        ("GPU-deadbeef", True),
    ],
    ids=["configured-index-blocks-explicit-uuid", "ambient-uuid-blocks-configured-index"],
)
def test_index_and_uuid_share_one_host_lock(tmp_path, monkeypatch, uuid, ambient) -> None:
    """Configured indices and explicit or ambient UUIDs contend in both ownership directions."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_inventory", lambda: ([], {"0": uuid}))
    if ambient:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", uuid)
        by_uuid = GpuPool.for_phase(make_experiment().phases[0])
    else:
        by_uuid = GpuPool.for_phase(make_experiment(gpu_devices=[uuid]).phases[0])

    by_index = GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])
    owner, waiter = (by_uuid, by_index) if ambient else (by_index, by_uuid)

    with owner.acquire() as gid:
        # The trainer still sees the token the operator configured.
        assert gid.visible_devices == (uuid if ambient else "0")
        with (
            pytest.raises(TimeoutError, match="Wallclock deadline"),
            waiter.acquire(deadline=time.monotonic() + 0.02),
        ):
            pass
        assert len(list(tmp_path.glob("gpu_*.lock"))) == 1


def test_mig_token_locks_on_the_mig_instance(tmp_path, monkeypatch) -> None:
    """MIG instances lock on themselves; parent-GPU binding is a documented gap."""
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    uuid = "GPU-deadbeef"
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_inventory", lambda: ([], {"0": uuid}))
    mig_token = "MIG-GPU-deadbeef/3/0"
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_mig_uuid_set", lambda: {mig_token})

    mig = GpuPool.for_phase(make_experiment(gpu_devices=[mig_token]).phases[0])
    parent = GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])

    assert mig._devices[0].lock_identity == mig_token
    with mig.acquire() as mig_gid, parent.acquire() as parent_gid:
        assert mig_gid.visible_devices == mig_token
        assert parent_gid.visible_devices == "0"


@pytest.mark.parametrize(
    ("uuid", "tokens", "error_match"),
    [
        pytest.param(
            "GPU-2b234567-89ab-cdef-0123-456789abcdef",
            [
                "GPU-2b234567-89ab-cdef-0123-456789abcdef",
                "gpu-2b234567-89ab-cdef-0123-456789abcdef",
            ],
            "resolve to 1 distinct physical GPU",
            id="case-only-uuid-alias",
        ),
        pytest.param(
            "GPU-32ad40d6-019f-386a-321d-3901216c78ad",
            ["0", "GPU-32ad40d6-019f-386a-321d-3901216c78ad"],
            "whole_node.*2 CUDA device token",
            id="index-and-uuid-alias",
        ),
    ],
)
def test_whole_node_rejects_physical_gpu_aliases(
    monkeypatch,
    uuid: str,
    tokens: list[str],
    error_match: str,
) -> None:
    """Whole-node mode fails closed when tokens name one physical GPU."""
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_inventory", lambda: ([], {"0": uuid}))

    with pytest.raises(RuntimeError, match=error_match):
        GpuPool.for_phase(make_experiment(gpu_devices=tokens, gpu_policy="whole_node").phases[0])


@pytest.mark.live
@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi is not installed")
def test_real_nvidia_smi_resolves_index_zero_to_a_uuid(monkeypatch) -> None:
    """On real GPU hardware, index 0 locks under the UUID nvidia-smi reports for it."""
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_gpu_inventory",
        _real_detect_gpu_inventory,
    )
    uuid_map = _real_detect_gpu_inventory()[1]
    if not uuid_map:
        pytest.skip("nvidia-smi is installed but reports no CUDA devices")

    assert uuid_map["0"].startswith("GPU-")

    pool = GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])

    assert pool._devices[0].visible_token == "0"
    assert pool._devices[0].lock_identity == uuid_map["0"]
    assert pool._devices[0].lock_identity == uuid_map["0"]


@pytest.mark.parametrize(
    "tokens",
    [
        ["MIG-aaa11111", "MIG-bbb22222"],
        ["MIG-aaa11111", "GPU-bbb22222"],
    ],
)
def test_whole_node_rejects_multi_device_worlds_containing_mig(
    tokens: list[str], monkeypatch
) -> None:
    """MIG enumeration cannot guarantee that token count equals CUDA device count."""
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_gpu_inventory",
        lambda: ([], {"1": "GPU-bbb22222"}),
    )
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_mig_uuid_set",
        lambda: {"MIG-aaa11111", "MIG-bbb22222"},
    )

    with pytest.raises(RuntimeError, match="whole_node.*MIG tokens"):
        GpuPool.for_phase(make_experiment(gpu_devices=tokens, gpu_policy="whole_node").phases[0])
