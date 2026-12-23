"""Operator recovery refuses a run whose runner is still alive."""

import os
from pathlib import Path

import pytest

from phasesweep.errors import OperatorAction
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from tests.mcp_helpers import make_run_handle


@pytest.mark.parametrize("confirm", [False, True], ids=["preview", "confirm"])
def test_recover_run_of_a_live_runner_says_there_is_nothing_to_recover_yet(
    tmp_path: Path, confirm: bool
) -> None:
    """A live runner's run is refused with its PID and no step, so nothing suggests stopping a healthy run."""
    state_dir = tmp_path / "mcp-state"
    store = RunStore(state_dir)
    handle = make_run_handle(run_id="wrap-recover")
    store.create(handle)
    store.mark_cleanup_uncertain(handle)

    with pytest.raises(RunRecoveryError) as refused:
        recover_run(state_dir, handle.run_id, confirm=confirm, emit=lambda _message: None)

    assert str(refused.value) == (
        f"run wrap-recover is still running (runner PID {os.getpid()}), so there is nothing to "
        "recover yet."
    )
    assert refused.value.action is OperatorAction.RETRY
    assert refused.value.remediation is None
    assert store.cleanup_uncertain_path(handle.run_id).is_file()
