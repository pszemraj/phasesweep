"""Actionable diagnostics for sandbox lock access and unavailable GPU enumeration."""

from __future__ import annotations

import pytest

from phasesweep.errors import GpuConfigurationError, OperatorAction, operator_step
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.runner import _terminal_error
from phasesweep.runtime.files import UnsafeLockPathError
from phasesweep.runtime.gpu import GpuPool
from tests.conftest import make_experiment


def test_mcp_lock_access_failure_has_operator_remediation() -> None:
    error = UnsafeLockPathError(
        "Cannot access /private/host/locks: Permission denied",
        action=OperatorAction.PROVISION_LOCK_DIR,
    )
    # The lock is taken before the engine can report, so the runner has no report to read.
    primary, stage, _cleanup_error = _terminal_error(None, error)
    failure = terminal_failure_payload(primary, run_id="r0", stage=stage, cleanup_confirmed=True)

    assert failure["code"] == "storage_unavailable"
    assert failure["stage"] == "preflight"
    assert failure["actor"] == "operator"
    assert failure["retryable"] is False
    assert "point PHASESWEEP_LOCK_DIR at an existing writable directory" in failure["remediation"]
    assert "or run on the host" in failure["remediation"]
    assert "/private/host/locks" not in str(failure)


def test_gpu_enumeration_refusal_names_the_fix_and_the_host_shell_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreadable mocked CUDA hardware says to fix nvidia-smi or rerun from a host shell, on any host.

    The deliberate CPU opt-out stays ``gpu_policy: none``, which this refusal no longer names.
    """
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_inventory", lambda: ([], {}))
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: True)

    with pytest.raises(GpuConfigurationError, match="could not enumerate GPUs") as failure:
        GpuPool.for_phase(make_experiment().phases[0])

    step = operator_step(failure.value)
    assert step.startswith("Fix nvidia-smi.")
    assert "sandboxed shell" in step
    assert "host shell with GPU access" in step
    assert "sandboxed shell" not in str(failure.value)
    assert "gpu_policy" not in str(failure.value) + step

    cpu = make_experiment(gpu_policy="none").phases[0]
    with GpuPool.for_phase(cpu).acquire() as assignment:
        assert assignment.visible_devices is None
        assert assignment.lease_fds == ()


@pytest.mark.parametrize(
    ("phase_settings", "inventory", "driver_gpus", "opt_in", "host_shell"),
    [
        ({}, {}, True, True, True),
        ({"gpu_ids": [0]}, {}, True, False, True),
        ({"n_jobs": 4}, {}, False, True, False),
        ({"gpu_ids": [7]}, {"0": "GPU-a"}, True, False, False),
    ],
    ids=["blind-unconfigured", "blind-configured", "no-gpu-parallel", "absent-index"],
)
def test_mcp_gpu_refusal_offers_only_the_ways_out_its_raise_honors(
    monkeypatch: pytest.MonkeyPatch,
    phase_settings: dict[str, object],
    inventory: dict[str, str],
    driver_gpus: bool,
    opt_in: bool,
    host_shell: bool,
) -> None:
    """``allow_no_gpu_isolation`` is offered only where the pool consults it, and a server that cannot see the GPUs is sent to a host shell; explicit devices are fixed in config."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        "phasesweep.runtime.gpu._detect_gpu_inventory",
        lambda: ([int(index) for index in inventory], dict(inventory)),
    )
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: driver_gpus)

    with pytest.raises(GpuConfigurationError) as refused:
        GpuPool.for_phase(make_experiment(**phase_settings).phases[0])
    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    text = failure["remediation"]

    assert failure["code"] == "launch_environment_invalid"
    assert failure["actor"] == "operator"
    assert ("allow_no_gpu_isolation: true" in text) is opt_in, text
    assert ("host shell with GPU access" in text) is host_shell, text
    assert ("`gpu_ids`" in text) is ("gpu_ids" in phase_settings), text
