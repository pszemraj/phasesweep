"""Operator remediation for mixed refusals and uncertain attempt cleanup."""

from pathlib import Path

import pytest

from phasesweep.engine.attempts import (
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _register_active_attempt,
)
from phasesweep.engine.errors import StudyStorageUnavailableError, TrialTargetRefusedError
from phasesweep.engine.guards import _raise_collected_errors
from phasesweep.engine.paths import _attempts_dir
from phasesweep.errors import OperatorAction, PhaseSweepError, ProcessCleanupUncertainError
from phasesweep.mcp.failures import terminal_failure_payload
from tests.conftest import cli_refusal_text, make_experiment


@pytest.mark.contract
def test_mixed_refusals_keep_each_operator_step_once() -> None:
    """The CLI and MCP keep ordered remedies and fall back to the error's action."""
    errors = [
        TrialTargetRefusedError("phase a", remediation="Raise the target."),
        StudyStorageUnavailableError("phase b"),
        TrialTargetRefusedError("phase c", remediation="Raise the target."),
    ]
    with pytest.raises(PhaseSweepError) as refused:
        _raise_collected_errors(errors)

    error = refused.value
    assert error.action is OperatorAction.INSPECT_LOGS
    step = error.remediation
    assert step is not None
    assert step.count("Raise the target.") == 1
    assert step.index("Raise the target.") < step.index("storage ledger")
    assert step not in str(error)
    assert cli_refusal_text(error).endswith(f"\nfix: {step}")
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert step in failure["remediation"]


def test_unusable_attempt_entry_gets_the_process_check_and_the_deletion(tmp_path: Path) -> None:
    """An unreadable attempt registry entry requires checking its group before deletion."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    trial_dir = tmp_path / "attempt"
    trial_dir.mkdir()
    _register_active_attempt(
        experiment,
        attempt_id="attempt",
        phase_name="p",
        study_name="t::p",
        trial_number=0,
        trial_dir=trial_dir,
        attempt_dir=trial_dir,
        generation_id="generation",
    )
    entry = _attempts_dir(experiment) / "attempt.json"
    entry.write_text("{not json\n")

    with pytest.raises(ProcessCleanupUncertainError) as refused:
        _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

    assert str(entry) in str(refused.value)
    step = refused.value.remediation
    assert step is not None
    assert "process_identity.json" in step
    assert step.index("pgrep -a -g <pgid>") < step.index("delete the entry file")


def test_runner_cleanup_keeps_repairs_in_recovery_order() -> None:
    """Repair the unreadable ledger and unsafe registry before confirming recovery."""
    registry = ProcessCleanupUncertainError("registry shared", action=OperatorAction.RESTORE_TREE)
    failure = terminal_failure_payload(
        StudyStorageUnavailableError("ledger unreadable"),
        run_id="r0",
        stage="execution",
        cleanup_confirmed=False,
        cleanup_error=registry,
    )

    assert failure["code"] == "cleanup_uncertain"
    step = failure["remediation"]
    assert (
        step.index("storage ledger") < step.index("restore the files") < step.index("recover-run")
    )
    assert "--confirm" in step
