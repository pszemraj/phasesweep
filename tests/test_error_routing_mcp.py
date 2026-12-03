"""Operator recovery identifies a still-running MCP runner from its host or container."""

import os
from pathlib import Path

import pytest

from phasesweep.mcp import errors as mcp_errors
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from tests.mcp_helpers import UNUSED_RUNNER_PGID, make_run_handle


@pytest.mark.parametrize("on_host", [True, False], ids=["host", "container"])
def test_surviving_runner_refusal_names_the_runner_and_the_host_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_host: bool
) -> None:
    """Recovery identifies the live runner without exposing a foreign process ID."""
    state_dir = tmp_path / "mcp-state"
    store = RunStore(state_dir)
    handle = make_run_handle(run_id="wrap-recover")
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    monkeypatch.setattr(mcp_errors, "in_initial_pid_namespace", lambda: on_host)

    with pytest.raises(RunRecoveryError) as refused:
        recover_run(state_dir, handle.run_id, confirm=False, emit=lambda _message: None)

    step = refused.value.remediation
    assert step is not None
    if on_host:
        assert f"runner PID {os.getpid()} (process group {UNUSED_RUNNER_PGID})" in step
    else:
        assert "pgrep -af wrap-recover" in step
        assert "runner PID" not in step
    assert "cancel_run" in step
    assert "on the host" in step
