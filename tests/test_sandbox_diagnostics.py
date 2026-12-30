"""Actionable diagnostics for sandbox lock access and unavailable GPU enumeration."""

from __future__ import annotations

import pytest

from phasesweep.errors import GpuConfigurationError, OperatorAction
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.runner import _terminal_error
from phasesweep.runtime.files import UnsafeLockPathError
from phasesweep.runtime.gpu import GpuPool
from tests.conftest import make_experiment


def test_an_unusable_lock_directory_is_named_over_mcp_without_its_path() -> None:
    """The failure states what the server cannot write, and holds no host path."""
    error = UnsafeLockPathError(
        "Cannot access /private/host/locks: Permission denied",
        action=OperatorAction.PROVISION_LOCK_DIR,
    )
    # The lock is taken before the engine can report, so the runner has no report to read.
    primary, stage = _terminal_error(None, error)
    failure = terminal_failure_payload(primary, run_id="r0", stage=stage, cleanup_confirmed=True)

    assert failure == {
        "code": "storage_unavailable",
        "stage": "preflight",
        "retryable": False,
        "remediation": "This MCP server cannot write PhaseSweep's lock directory.",
    }


def test_hardware_nvidia_smi_cannot_list_refuses_all_but_a_cpu_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreadable mocked CUDA hardware refuses a phase that needs GPU leases, while ``gpu_policy: none`` runs without one."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: [])
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: True)

    with pytest.raises(
        GpuConfigurationError, match="provided no usable GPU inventory, but the driver"
    ):
        GpuPool.for_phase(make_experiment().phases[0])

    cpu = make_experiment(gpu_policy="none").phases[0]
    with GpuPool.for_phase(cpu).acquire() as assignment:
        assert assignment.visible_devices is None
        assert assignment.lease_fds == ()


@pytest.mark.parametrize(
    ("phase_settings", "inventory", "driver_gpus", "fact"),
    [
        ({}, [], True, "nvidia-smi provided no usable GPU inventory for this MCP server."),
        (
            {"gpu_ids": [0]},
            [],
            True,
            "nvidia-smi provided no usable GPU inventory for this MCP server.",
        ),
        ({"n_jobs": 4}, [], False, "needs a GPU or `allow_no_gpu_isolation: true`"),
        ({"gpu_ids": [7]}, ["0"], True, "The phase's `gpu_ids` or `CUDA_VISIBLE_DEVICES`"),
    ],
    ids=["blind-unconfigured", "blind-configured", "no-gpu-parallel", "absent-index"],
)
def test_mcp_gpu_refusal_names_the_setting_its_raise_judged(
    monkeypatch: pytest.MonkeyPatch,
    phase_settings: dict[str, object],
    inventory: list[str],
    driver_gpus: bool,
    fact: str,
) -> None:
    """``allow_no_gpu_isolation`` is named only where the pool consults it, and a server that cannot see the GPUs says so."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: inventory)
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: driver_gpus)

    with pytest.raises(GpuConfigurationError) as refused:
        GpuPool.for_phase(make_experiment(**phase_settings).phases[0])
    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )

    assert failure["code"] == "launch_environment_invalid"
    assert fact in failure["remediation"]
