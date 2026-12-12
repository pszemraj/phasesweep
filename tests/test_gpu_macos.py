"""macOS GPU discovery leases one Apple silicon device without CUDA visibility."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from phasesweep import load_experiment, run_experiment
from phasesweep.cli import cli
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

    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", refuse_cuda_probe)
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

    assert first._devices == ["mps"]
    with first.acquire() as assignment:
        assert assignment.visible_devices is None
        assert len(assignment.lease_fds) == 1
        assert [path.name for path in tmp_path.glob("gpu_*.lock")] == ["gpu_mps.lock"]
        with (
            pytest.raises(GpuLeaseTimeoutError, match="Wallclock deadline"),
            second.acquire(deadline=time.monotonic() + 0.02),
        ):
            pytest.fail("MPS pools must not share the host GPU concurrently")
    with second.acquire(deadline=time.monotonic() + 1.0) as assignment:
        assert assignment.visible_devices is None
        assert len(assignment.lease_fds) == 1


def test_macos_refuses_explicit_cuda_device_lists() -> None:
    """macOS device leases always come from discovery, never CUDA indices."""
    with pytest.raises(GpuConfigurationError, match="unavailable on macOS") as refused:
        GpuPool.for_phase(make_experiment(gpu_ids=[0]).phases[0])
    assert operator_step(refused.value) == "Remove gpu_ids from the phase."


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


@pytest.mark.parametrize("machine", ["x86_64", "arm64"])
@pytest.mark.parametrize(
    ("policy", "n_jobs", "gpu_options", "slots"),
    [
        pytest.param("single_per_trial", 2, {"gpu_ids": [0, 1]}, [["0"], ["1"]], id="per-trial"),
        pytest.param("whole_node", 1, {"gpu_ids": [0, 1]}, [["0", "1"]], id="whole-node"),
    ],
)
def test_macos_preview_uses_configured_devices(
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    policy: GpuPolicy,
    n_jobs: int,
    gpu_options: dict[str, object],
    slots: list[list[str]],
) -> None:
    """Preview derives slots from the configured devices on either Mac architecture."""
    monkeypatch.setattr("phasesweep.runtime.gpu.platform.machine", lambda: machine)
    phase = make_experiment(gpu_policy=policy, n_jobs=n_jobs, **gpu_options).phases[0]

    with pytest.raises(GpuConfigurationError, match="unavailable on macOS"):
        GpuPool.for_phase(phase)

    pool = GpuPool.for_phase(phase, preview=True)
    assert [list(slot) for slot in pool._available] == slots


def test_macos_validate_and_dry_run_accept_devices_for_the_host_that_runs_the_sweep(
    tmp_path: Path,
) -> None:
    """One whole_node config with devices validates on macOS and on Linux; only a run on macOS refuses it."""
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        phases=[phase_payload(name="train", gpu_policy="whole_node", gpu_ids=[0])],
    )
    note = "CUDA inventory check is deferred"

    assert note in invoke_cli(["validate", str(config)]).output
    run_experiment(load_experiment(config), dry_run=True)
    with pytest.raises(GpuConfigurationError, match="unavailable on macOS"):
        GpuPool.for_phase(load_experiment(config).phases[0])


@pytest.mark.parametrize("machine", ["x86_64", "arm64"])
@pytest.mark.parametrize(
    ("mask", "note"),
    [
        ("2,0", "GPU pool: 2 GPU device(s) for 2 parallel job(s)."),
        ("", "phase will pin CUDA_VISIBLE_DEVICES='' in trial environments"),
        ("-1", "phase will pin CUDA_VISIBLE_DEVICES='-1' in trial environments"),
    ],
)
def test_macos_previews_use_the_configured_cuda_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str, mask: str, note: str
) -> None:
    """Both Mac architectures preview the configured Linux pool or CUDA disable decision."""
    monkeypatch.setattr("phasesweep.runtime.gpu.platform.machine", lambda: machine)
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        env={"CUDA_VISIBLE_DEVICES": mask},
        phases=[phase_payload(name="train", n_jobs=2, n_trials=2)],
    )
    for command in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        output = invoke_cli(command, env={"COLUMNS": "200"}).output
        assert note in output
        assert ("CUDA inventory check is deferred" in output) is (mask == "2,0")
        assert "Intel Mac" not in output


def test_macos_whole_node_cuda_preview_needs_explicit_gpu_ids(tmp_path: Path) -> None:
    """An environment mask alone cannot specify a Linux whole-node world size."""
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        env={"CUDA_VISIBLE_DEVICES": "0,1"},
        phases=[phase_payload(gpu_policy="whole_node")],
    )
    for command in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        result = CliRunner().invoke(cli, command)
        assert isinstance(result.exception, GpuConfigurationError), result.output
        assert "whole_node needs gpu_ids" in str(result.exception)


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        ("GPU-unresolved", "are not GPU indices"),
        ("00", "are not GPU indices"),
        ("\u0660", "are not GPU indices"),
        ("0,-1", "cannot be mixed with visible device tokens"),
        (",,,", "or a comma-separated device list"),
        ("0,,1", "or a comma-separated device list"),
    ],
)
def test_macos_previews_check_configured_cuda_mask_syntax(
    tmp_path: Path, mask: str, message: str
) -> None:
    """Mac previews give the Linux syntax refusal for a configured CUDA mask without GPU probes."""
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        env={"CUDA_VISIBLE_DEVICES": mask},
    )
    for command in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        result = CliRunner().invoke(cli, command)
        assert isinstance(result.exception, GpuConfigurationError), result.output
        assert message in str(result.exception)
