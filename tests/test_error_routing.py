"""Operator remediation for mixed refusals and uncertain attempt cleanup."""

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext
from phasesweep.engine.attempts import (
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _register_active_attempt,
)
from phasesweep.engine.errors import (
    PublicationAccessError,
    PublicationIntegrityError,
    StudyStorageUnavailableError,
    TrialTargetRefusedError,
)
from phasesweep.engine.guards import _raise_collected_errors
from phasesweep.engine.paths import _attempts_dir
from phasesweep.errors import (
    GpuConfigurationError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
)
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.runtime.files import UnsafePrivatePathError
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
    assert step not in failure["remediation"]
    assert failure["remediation"].startswith("Ask the operator to inspect `logs/r0.log`")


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


def test_agent_failure_carries_no_path_from_an_engine_refusal(tmp_path: Path) -> None:
    """A trainer directory deleted after the catalog loaded never reaches the agent, primary or cause."""
    experiment = make_experiment(
        persistent=tmp_path, execution=ExecutionContext(cwd=str(tmp_path / "gone-trainer"))
    )
    with pytest.raises(PhaseSweepError) as refused:
        run_experiment(experiment)
    assert "gone-trainer" in (refused.value.remediation or "")

    primary = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    with_cause = terminal_failure_payload(
        refused.value,
        run_id="r0",
        stage="preflight",
        cleanup_confirmed=False,
        cleanup_error=ProcessCleanupUncertainError("trial group alive"),
    )

    assert primary["code"] == with_cause["cause"]["code"] == "launch_environment_invalid"
    for text in (str(primary), str(with_cause)):
        assert str(tmp_path) not in text
        assert "gone-trainer" not in text


def test_every_phasesweep_error_that_has_a_failure_code_maps_to_it() -> None:
    """A publication, private-path or GPU refusal raised during a run keeps its own code."""
    expected = {
        PublicationIntegrityError: "publication_corrupt",
        PublicationAccessError: "publication_unreadable",
        UnsafePrivatePathError: "storage_unavailable",
        GpuConfigurationError: "launch_environment_invalid",
    }
    for error_type, code in expected.items():
        failure = terminal_failure_payload(
            error_type("refused"), run_id="r0", stage="execution", cleanup_confirmed=True
        )
        assert failure["code"] == code, error_type.__name__
