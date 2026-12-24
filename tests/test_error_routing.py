"""Operator remediation for mixed refusals and uncertain attempt cleanup, and the agent's failure codes."""

import importlib
import pkgutil
import signal
from pathlib import Path
from typing import get_args

import pytest

import phasesweep
from phasesweep.engine.errors import (
    BudgetBelowOneTrialError,
    IncompleteJournalRecordError,
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    PublishedStudyMissingError,
    ReplayWithoutFeasibleTrialError,
    ResumeSelectionChangedError,
    RunRequestError,
    StudyStorageUnavailableError,
    TrackingSyncRefusedError,
    TrialTargetRefusedError,
)
from phasesweep.engine.guards import _raise_collected_errors
from phasesweep.engine.prune import PruneRefusedError
from phasesweep.errors import ForeignPidNamespaceError, OperatorAction, PhaseSweepError
from phasesweep.mcp.failures import _FAILURE_CODES, FailureCode, terminal_failure_payload
from phasesweep.mcp.recovery import RunRecoveryError
from phasesweep.runtime.files import PlatformCapabilityError
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import cli_refusal_text


@pytest.mark.contract
def test_collected_refusals_print_one_per_line_and_a_step_only_when_all_share_it() -> None:
    """Collected refusals print each distinct text once, and a step only when it is right for all of them."""
    raised = TrialTargetRefusedError("phase a", remediation="Raise the target.")
    same = TrialTargetRefusedError("phase c", remediation="Raise the target.")
    with pytest.raises(TrialTargetRefusedError) as shared:
        _raise_collected_errors([raised, same])
    assert cli_refusal_text(shared.value).endswith("phase a\nphase c\nfix: Raise the target.")

    with pytest.raises(PhaseSweepError) as refused:
        _raise_collected_errors([raised, StudyStorageUnavailableError("phase b"), raised])

    error = refused.value
    assert error.action is OperatorAction.INSPECT_LOGS
    assert str(error) == "phase a\nphase b"
    assert error.remediation is None


def test_unconfirmed_cleanup_outranks_the_error_and_keeps_it_as_the_cause() -> None:
    """A run whose processes may still be alive asks for recover-run and says beneath it what stopped the run."""
    failure = terminal_failure_payload(
        StudyStorageUnavailableError("ledger unreadable"),
        run_id="r0",
        stage="execution",
        cleanup_confirmed=False,
    )

    assert (failure["code"], failure["stage"], failure["retryable"]) == (
        "cleanup_uncertain",
        "cleanup",
        False,
    )
    assert "recover-run" in failure["remediation"]
    cause = failure["cause"]
    assert (cause["code"], cause["stage"]) == ("storage_unavailable", "execution")


#: PhaseSweepError subclasses no MCP run, launch, read or recovery can raise, with the reason.
_UNREACHABLE_FROM_MCP: dict[type[PhaseSweepError], str] = {
    NoFeasibleTrialError: "never raised itself; its three subclasses are",
    PlatformCapabilityError: "the MCP server refuses to start on such a host",
    PruneRefusedError: "raised only by the `prune` command",
    RunRecoveryError: "raised only by the `mcp recover-run` command",
    RunRequestError: "a generation id collision, and each MCP run id is freshly minted",
    TrackingSyncRefusedError: "raised only by `sync-tracking`; a run's closeout logs it",
}


def _subclasses(base: type[PhaseSweepError]) -> set[type[PhaseSweepError]]:
    """Collect every subclass of ``base``, at any depth.

    :param type[PhaseSweepError] base: The class to search below.
    :return set[type[PhaseSweepError]]: The subclasses.
    """
    found: set[type[PhaseSweepError]] = set()
    for subclass in base.__subclasses__():
        found |= {subclass, *_subclasses(subclass)}
    return found


@pytest.mark.contract
def test_every_phasesweep_error_has_a_failure_code_or_a_reason_it_cannot_reach_mcp() -> None:
    """A new error class is mapped on purpose instead of reading as the base class's code."""
    for module in pkgutil.walk_packages(phasesweep.__path__, "phasesweep."):
        importlib.import_module(module.name)
    mapped = {route.error_type for route in _FAILURE_CODES}
    ours = {cls for cls in _subclasses(PhaseSweepError) if cls.__module__.startswith("phasesweep.")}

    assert ours - mapped - _UNREACHABLE_FROM_MCP.keys() == set()
    assert mapped & _UNREACHABLE_FROM_MCP.keys() == set()


#: The types whose raises name no path and no sampled value, so MCP gives their own message.
_FORWARDED: set[type[PhaseSweepError]] = {
    BudgetBelowOneTrialError,
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    PublishedStudyMissingError,
    ReplayWithoutFeasibleTrialError,
    TrialTargetRefusedError,
}


@pytest.mark.contract
def test_every_failure_code_is_worded_without_the_message_of_an_error_that_can_name_a_path(
    tmp_path: Path,
) -> None:
    """Only the types whose raises name no path or sampled value forward their message, and no row forwards a step that its raise does not mark path-free."""
    leak = f"{tmp_path}/trial secret_lr=3"
    typed: dict[type[PhaseSweepError], dict[str, object]] = {
        PhaseAbortRefusedError: {"path_free": "Phase 'p' stopped in an earlier run."},
        ResumeSelectionChangedError: {
            "changed": ("repeats.reduce 'mean', not the configured 'median'",)
        },
    }
    for error_type, code, _wording in _FAILURE_CODES:
        error = (
            WorkerPreparationError(Path(leak), PermissionError(leak))
            if error_type is WorkerPreparationError
            else error_type(leak, **typed.get(error_type, {}))
        )
        error.remediation = f"Restore {leak}."
        failure = terminal_failure_payload(
            error, run_id="r0", stage="execution", cleanup_confirmed=True
        )
        assert failure["code"] == code, error_type.__name__
        if error_type in _FORWARDED:
            assert str(failure["remediation"]).startswith(leak)
        else:
            assert str(tmp_path) not in str(failure) and "secret_lr" not in str(failure), error_type
    assert {route.code for route in _FAILURE_CODES} == set(get_args(FailureCode)) - {
        "cancelled",
        "internal_error",
        "result_snapshot_unavailable",
    }


@pytest.mark.contract
@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (PhaseTimeoutError("m"), "timeout", True),
        (BudgetBelowOneTrialError("m"), "timeout", False),
        (
            PhaseSweepShutdown(signal.SIGTERM, ShutdownCleanupReport(signal.SIGTERM, True, ())),
            "cancelled",
            True,
        ),
        (
            IncompleteJournalRecordError("m", action=OperatorAction.RETRY),
            "storage_unavailable",
            True,
        ),
        (PhaseTrialsFailedError("m"), "trials_failed", False),
        (ForeignPidNamespaceError("m"), "cleanup_uncertain", False),
        (RuntimeError("m"), "internal_error", False),
    ],
)
def test_only_a_failure_the_same_launch_can_pass_is_retryable(
    error: BaseException, code: str, retryable: bool
) -> None:
    """A spent budget with no step to raise it, a signal and a busy ledger leave nothing to change before the same launch, while every other failure returns until someone changes something."""
    failure = terminal_failure_payload(
        error, run_id="r0", stage="execution", cleanup_confirmed=True
    )
    assert (failure["code"], failure["retryable"]) == (code, retryable)
