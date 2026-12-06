"""macOS GPU discovery leases one Apple silicon device without CUDA visibility."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import GpuPolicy
from phasesweep.errors import GpuConfigurationError, operator_step
from phasesweep.runtime.gpu import GpuLeaseTimeoutError, GpuPool
from tests.conftest import invoke_cli, make_experiment
from tests.experiments import phase_payload, write_experiment


@pytest.fixture(autouse=True)
def apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discover MPS without importing a trainer framework or probing NVIDIA."""
    monkeypatch.setattr("phasesweep.runtime.gpu.sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr("phasesweep.config.models.sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr("phasesweep.runtime.gpu.platform.machine", lambda: "arm64")

    def refuse_cuda_probe() -> None:
        pytest.fail("macOS GPU discovery must not invoke nvidia-smi")

    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_inventory", refuse_cuda_probe)
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", refuse_cuda_probe)


@pytest.mark.parametrize("policy", ["single_per_trial", "whole_node"])
def test_mps_policies_share_a_host_lease_without_cuda_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: GpuPolicy
) -> None:
    """Separate pools serialize MPS work on the same host lock and release it."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr("phasesweep.runtime.gpu.lock_dir", lambda: tmp_path)
    first = GpuPool.for_phase(make_experiment(gpu_policy=policy).phases[0])
    second = GpuPool.for_phase(make_experiment(n_jobs=2).phases[0])

    assert [device.visible_token for device in first._devices] == ["mps"]
    with first.acquire() as assignment:
        assert assignment.visible_devices is None
        assert len(assignment.lease_fds) == 1
        with (
            pytest.raises(GpuLeaseTimeoutError, match="Wallclock deadline"),
            second.acquire(deadline=time.monotonic() + 0.02),
        ):
            pytest.fail("MPS pools must not share the host GPU concurrently")
    with second.acquire(deadline=time.monotonic() + 1.0) as assignment:
        assert assignment.visible_devices is None
        assert len(assignment.lease_fds) == 1


def test_macos_refuses_explicit_cuda_device_lists() -> None:
    """macOS device leases always come from discovery, never CUDA tokens."""
    with pytest.raises(GpuConfigurationError, match="unavailable on macOS") as ids_refused:
        GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])
    with pytest.raises(GpuConfigurationError, match="unavailable on macOS") as devices_refused:
        GpuPool.for_phase(make_experiment(gpu_devices=["GPU-example"]).phases[0])
    assert (
        operator_step(ids_refused.value)
        == operator_step(devices_refused.value)
        == "Remove gpu_ids and gpu_devices from the phase."
    )


def test_intel_mac_has_no_gpu_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Intel Macs retain the no-GPU host rules for single and parallel work."""
    monkeypatch.setattr("phasesweep.runtime.gpu.platform.machine", lambda: "x86_64")
    for pool in [
        GpuPool.for_phase(make_experiment().phases[0]),
        GpuPool.for_phase(make_experiment(n_jobs=2, allow_no_gpu_isolation=True).phases[0]),
    ]:
        with pool.acquire() as assignment:
            assert assignment.visible_devices is None
            assert assignment.lease_fds == ()
    with pytest.raises(GpuConfigurationError, match="no GPUs detected on this Intel Mac"):
        GpuPool.for_phase(make_experiment(n_jobs=2).phases[0])


def test_macos_validate_and_dry_run_accept_devices_for_the_host_that_runs_the_sweep(
    tmp_path: Path,
) -> None:
    """One whole_node config with devices validates on macOS and on Linux; only a run on macOS refuses it."""
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        phases=[phase_payload(name="train", gpu_policy="whole_node", gpu_ids=[0])],
    )
    note = "gpu_ids/gpu_devices of phase 'train' are not checked on macOS"

    assert note in invoke_cli(["validate", str(config)]).output
    run_experiment(load_experiment(config), dry_run=True)
    with pytest.raises(GpuConfigurationError, match="unavailable on macOS"):
        GpuPool.for_phase(load_experiment(config).phases[0])
