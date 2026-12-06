"""Operator remediation for mixed refusals and uncertain attempt cleanup, and the agent's failure codes."""

import importlib
import pkgutil
import re
from pathlib import Path

import pytest

import phasesweep
from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext
from phasesweep.config.search import IntParam
from phasesweep.engine.attempts import (
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _register_active_attempt,
)
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    RunRequestError,
    StudyStorageUnavailableError,
    TrackingSyncRefusedError,
    TrialTargetRefusedError,
)
from phasesweep.engine.guards import _raise_collected_errors
from phasesweep.engine.paths import _attempts_dir
from phasesweep.engine.prune import PruneRefusedError
from phasesweep.errors import (
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
)
from phasesweep.mcp.failures import _FAILURE_CODES, terminal_failure_payload
from phasesweep.mcp.recovery import RunRecoveryError
from phasesweep.runtime.files import PlatformCapabilityError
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
    assert failure["code"] == "run_stopped"
    assert failure["remediation"].startswith("Ask the operator to read `logs/r0.log`")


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
    mapped = {error_type for error_type, _code, _wording in _FAILURE_CODES}
    ours = {cls for cls in _subclasses(PhaseSweepError) if cls.__module__.startswith("phasesweep.")}

    assert ours - mapped - _UNREACHABLE_FROM_MCP.keys() == set()
    assert mapped & _UNREACHABLE_FROM_MCP.keys() == set()


def test_every_failure_code_names_its_ways_out_without_paths_or_sampled_names(
    tmp_path: Path,
) -> None:
    """Each row's remediation is its own, names a launch or recover-run, and forwards no text."""
    experiment = make_experiment(search_space={"secret_lr": IntParam(type="int", low=0, high=9)})
    sampled = list(experiment.phases[0].search_space)
    leak = f"{tmp_path}/trial secret_lr=3"
    typed: dict[type[PhaseSweepError], dict[str, object]] = {
        TrialTargetRefusedError: {"phase": "p", "n_trials_at_least": 7},
        PhaseAbortRefusedError: {"phase": "p"},
        PhaseTimeoutError: {"budget_key": "timeout_seconds_per_run"},
    }
    remediations: dict[str, set[str]] = {}
    for error_type, code, _wording in _FAILURE_CODES:
        kwargs = typed.get(
            error_type, {"phase": "p"} if issubclass(error_type, NoFeasibleTrialError) else {}
        )
        error = error_type(leak, remediation=leak, **kwargs)
        failure = terminal_failure_payload(
            error, run_id="r0", stage="execution", cleanup_confirmed=True
        )
        text = failure["remediation"]

        assert failure["code"] == code, error_type.__name__
        assert re.search(r"[Ll]aunch again|recover-run", text), error_type.__name__
        assert not re.search(r"(^|[\s(`'\"])/", text), text
        assert not any(name in str(failure) for name in sampled), text
        remediations.setdefault(code, set()).add(text)
    for code, texts in remediations.items():
        others = set().union(*(other for key, other in remediations.items() if key != code))
        assert texts.isdisjoint(others), code
    target = terminal_failure_payload(
        TrialTargetRefusedError("m", phase="p", n_trials_at_least=7),
        run_id="r0",
        stage="preflight",
        cleanup_confirmed=True,
    )
    assert "`phases[p].n_trials` to at least 7" in target["remediation"]
