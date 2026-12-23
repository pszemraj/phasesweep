"""Operator remediation for mixed refusals and uncertain attempt cleanup, and the agent's failure codes."""

import contextlib
import importlib
import os
import pkgutil
import shutil
import signal
from pathlib import Path
from typing import get_args

import pytest

import phasesweep
from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Phase
from phasesweep.config.search import Sampler
from phasesweep.engine.attempts import (
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _register_active_attempt,
)
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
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
    TrackingTargetUnavailableError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
)
from phasesweep.engine.evidence import _validate_objective_provenance
from phasesweep.engine.guards import _raise_collected_errors
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import _attempts_dir
from phasesweep.engine.prune import PruneRefusedError
from phasesweep.errors import (
    FRESH_FORMAT_STUDY,
    ForeignPidNamespaceError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    restore_or_new_study,
)
from phasesweep.formats import EVIDENCE_PROVENANCE_SCHEMA_VERSION
from phasesweep.mcp.failures import _FAILURE_CODES, FailureCode, terminal_failure_payload
from phasesweep.mcp.recovery import RunRecoveryError
from phasesweep.runtime.files import PlatformCapabilityError
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.tracking.session import SOURCE_FILE, tracking_root
from tests.conftest import cli_refusal_text, make_experiment

#: What every failure that leaves its detail to the run's log ends with, for run ``r0``.
_LOG_SAYS_WHY = "`logs/r0.log` under the catalog's `state_dir` says why."


def test_worker_cache_refusal_points_at_the_log_without_exposing_the_path() -> None:
    """The runner names a local cache failure, not an unavailable tracker, and leaves the directory to the log."""
    error = WorkerPreparationError(Path("/private/cache"), PermissionError("denied"))
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["code"] == "launch_environment_invalid"
    assert failure["retryable"] is False
    assert failure["remediation"] == (
        f"The tracker worker's cache directory cannot be prepared. {_LOG_SAYS_WHY}"
    )


@pytest.mark.contract
def test_collected_refusals_print_one_per_line_and_a_step_only_when_all_share_it() -> None:
    """Collected refusals print each distinct text once. A step that is right for one of them only is left out, and MCP points at the log."""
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
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["code"] == "run_stopped"
    assert failure["remediation"] == f"The run stopped on an error. {_LOG_SAYS_WHY}"


def test_unusable_attempt_entry_refuses_recovery_naming_its_file(tmp_path: Path) -> None:
    """An unreadable attempt registry entry stops recovery, since the processes it records are unknown."""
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

    text = str(refused.value)
    assert text.startswith(f"{entry} cannot be read: ")
    assert text.endswith(", so the processes it records cannot be checked.")
    assert refused.value.action is OperatorAction.RESTORE_TREE
    assert entry.exists()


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
    assert "could not be confirmed gone" in failure["remediation"]
    assert "recover-run" in failure["remediation"]
    assert failure["cause"] == {
        "code": "storage_unavailable",
        "stage": "execution",
        "retryable": False,
        "remediation": f"The study ledger could not be read or written. {_LOG_SAYS_WHY}",
    }


def test_agent_failure_carries_no_path_from_an_engine_refusal(tmp_path: Path) -> None:
    """A trainer directory deleted after the catalog loaded never reaches the agent, primary or cause."""
    experiment = make_experiment(
        persistent=tmp_path, execution=ExecutionContext(cwd=str(tmp_path / "gone-trainer"))
    )
    with pytest.raises(PhaseSweepError) as refused:
        run_experiment(experiment)
    assert "gone-trainer" in cli_refusal_text(refused.value)

    primary = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    with_cause = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=False
    )

    assert primary["code"] == with_cause["cause"]["code"] == "launch_environment_invalid"
    for text in (str(primary), str(with_cause)):
        assert str(tmp_path) not in text
        assert "gone-trainer" not in text


@pytest.mark.parametrize(
    ("shares", "named"),
    [
        ("lock", "experiment lock"),
        ("journal", "journal"),
        ("mlflow_runs", "MLflow runs"),
        ("trainers", "running trainers"),
    ],
    ids=["hard-linked-lock", "journal", "mlflow-records", "running-sweep"],
)
def test_a_refused_copy_names_what_it_shares_with_the_standing_project(
    tmp_path: Path, shares: str, named: str
) -> None:
    """A copy of a standing project is refused, and the agent is told what both would write and where the sweep continues, or that the same launch works once the original's sweep ends, with no path and no new `experiment` name, which would train every finished trial again."""
    storage = (
        f"journal:///{tmp_path / 'shared' / 'study.journal'}" if shares == "journal" else "auto"
    )
    original = make_experiment(workdir=tmp_path / "proj", storage=storage, n_trials=1)
    run_experiment(original)
    copy_function = os.link if shares == "lock" else shutil.copy2
    shutil.copytree(tmp_path / "proj", tmp_path / "copy", copy_function=copy_function)
    copy = make_experiment(workdir=tmp_path / "copy", storage=storage, n_trials=1)
    if shares == "mlflow_runs":
        # The record a tree's first MLflow run follows; the copy carries the original's.
        tracking_root(copy).mkdir(parents=True)
        (tracking_root(copy) / SOURCE_FILE).write_text("{}", encoding="utf-8")
    running = _experiment_lock(original) if shares == "trainers" else contextlib.nullcontext()
    with running, pytest.raises(ArtifactRootConflictError) as refused:
        run_experiment(copy)

    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    goes_on = (
        "This copy can run once that sweep ends."
        if shares == "trainers"
        else "While that tree stands, the sweep continues only there."
    )
    shared = f"which still stands, and shares its {named}. {goes_on}"
    assert (refused.value.copy_shares, refused.value.remediation) == (shares, None)
    assert str(refused.value).endswith(shared)
    assert (failure["code"], failure["retryable"]) == (
        "artifact_root_conflict",
        shares == "trainers",
    )
    assert failure["remediation"] == (
        f"This experiment's artifact tree is a copy of another project's, {shared}"
    )


@pytest.mark.parametrize(
    ("step", "told"),
    [
        (
            restore_or_new_study("the `storage` this tree was created with"),
            " Ask the user to restore the `storage` this tree was created with, or train "
            "everything again under a new `experiment` name.",
        ),
        ("Set `storage: journal:////private/study.journal`.", ""),
    ],
    ids=["another-storage", "moved-away-from-its-journal"],
)
def test_an_artifact_root_conflict_gives_its_own_step_or_leaves_it_to_the_log(
    step: str, told: str
) -> None:
    """A tree moved away from its journal needs that journal's path, which only the log may name; a new experiment would train its finished trials again."""
    error = ArtifactRootConflictError("m", action=OperatorAction.FIX_CONFIG, remediation=step)
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["remediation"] == (
        "The experiment's artifact tree or ledger was created under another `storage` or "
        f"`workdir`. {_LOG_SAYS_WHY}{told}"
    )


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
    """Each row has its code and a text of its own, only the types whose raises name no path or sampled value forward their message, and no row forwards a step that its raise does not mark path-free."""
    leak = f"{tmp_path}/trial secret_lr=3"
    typed: dict[type[PhaseSweepError], dict[str, object]] = {
        PhaseAbortRefusedError: {"path_free": "Phase 'p' stopped in an earlier run."},
        ResumeSelectionChangedError: {
            "changed": ("repeats.reduce 'mean', not the configured 'median'",)
        },
    }
    texts: dict[str, set[str]] = {}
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
            continue
        assert str(tmp_path) not in str(failure) and "secret_lr" not in str(failure), error_type
        texts.setdefault(code, set()).add(failure["remediation"])
    for code, own in texts.items():
        others = set().union(*(other for key, other in texts.items() if key != code))
        assert own.isdisjoint(others), code
    assert {route.code for route in _FAILURE_CODES} == set(get_args(FailureCode)) - {
        "cancelled",
        "internal_error",
        "result_snapshot_unavailable",
    }


_RETRY = OperatorAction.RETRY


@pytest.mark.contract
@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (PhaseTimeoutError("m"), "timeout", True),
        (BudgetBelowOneTrialError("m"), "timeout", False),
        (TimeoutError("m"), "timeout", True),
        (
            PhaseSweepShutdown(signal.SIGTERM, ShutdownCleanupReport(signal.SIGTERM, True, ())),
            "cancelled",
            True,
        ),
        (IncompleteJournalRecordError("m", action=_RETRY), "storage_unavailable", True),
        (TrackingTargetUnavailableError("m", action=_RETRY), "tracking_unavailable", True),
        (PhaseSweepError("m", action=_RETRY), "run_stopped", True),
        (PhaseAbortRefusedError("m"), "trial_target_refused", False),
        (PhaseTrialsFailedError("m"), "trials_failed", False),
        (TrackingTargetUnavailableError("m"), "tracking_unavailable", False),
        (ForeignPidNamespaceError("m"), "cleanup_uncertain", False),
        (PhaseSweepError("m", action=OperatorAction.INSPECT_LOGS), "run_stopped", False),
        (RuntimeError("m"), "internal_error", False),
    ],
)
def test_only_a_failure_the_same_launch_can_pass_is_retryable(
    error: BaseException, code: str, retryable: bool
) -> None:
    """A spent budget with no step to raise it, a signal and a tracker or ledger that was busy leave nothing to change before the same launch, while every other failure returns until someone changes something."""
    failure = terminal_failure_payload(
        error, run_id="r0", stage="execution", cleanup_confirmed=True
    )
    assert (failure["code"], failure["retryable"]) == (code, retryable)


def test_a_phase_that_stopped_on_an_error_points_at_the_log_instead_of_quoting_it() -> None:
    """The refusal of a phase whose stop quotes a recorded error reaches the agent without the quote."""
    error = PhaseAbortRefusedError(
        "Phase 'p' stopped: OSError: /private/tree.",
        path_free="Phase 'p' stopped: trial 1 stopped on an error.",
    )
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["remediation"] == (
        f"Phase 'p' stopped: trial 1 stopped on an error. {_LOG_SAYS_WHY}"
    )


@pytest.mark.integration
@pytest.mark.parametrize("ended", ["all-trials", "streak"])
def test_a_phase_whose_trials_failed_says_where_their_reasons_are(
    tmp_path: Path, ended: str
) -> None:
    """The run whose trials failed names its log, and the next one, which launches none and so logs no reason, names the command that shows them; no payload carries a trainer's own text."""
    experiment = make_experiment(
        persistent=tmp_path,
        phases=[
            Phase(
                name="p",
                n_trials=2,
                max_consecutive_failures=1 if ended == "streak" else 5,
                sampler=Sampler(type="random", seed=0),
                gpu_policy="none",
            )
        ],
        trial_command="exit 3",
        execution=ExecutionContext(cwd=str(tmp_path)),
    )
    told: list[tuple[object, object]] = []
    texts: list[str] = []
    for _run in range(2):
        with pytest.raises(PhaseSweepError) as raised:
            run_experiment(experiment)
        failure = terminal_failure_payload(
            raised.value, run_id="r0", stage="execution", cleanup_confirmed=True
        )
        told.append((failure["code"], failure["remediation"]))
        texts.append(str(raised.value))
    assert told == [
        ("trials_failed", f"{texts[0]} {_LOG_SAYS_WHY}"),
        (
            "trial_target_refused" if ended == "streak" else "replay_without_feasible_trial",
            f"{texts[1]} `phasesweep status CONFIG --trials` shows each trial's value or failure.",
        ),
    ]


def _other_format_evidence() -> TrialEvidenceMissingError:
    """Raise the evidence refusal for a provenance record another PhaseSweep format wrote."""
    with pytest.raises(TrialEvidenceMissingError) as refused:
        _validate_objective_provenance(
            {"schema_version": EVIDENCE_PROVENANCE_SCHEMA_VERSION - 1}, subject="Trial 0"
        )
    return refused.value


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            TrialEvidenceMissingError("m"),
            f"A recorded trial's files are missing or changed. {_LOG_SAYS_WHY}",
        ),
        (
            _other_format_evidence(),
            "The recorded results are in another PhaseSweep format. "
            f"Ask the user to {FRESH_FORMAT_STUDY}.",
        ),
        # The extractor check's raise: the record names another extractor than its study reads.
        (
            TrialEvidenceMissingError("m", action=OperatorAction.FRESH_NAMESPACE),
            f"A recorded trial was measured with another metric extractor. {_LOG_SAYS_WHY}",
        ),
    ],
    ids=["changed-files", "other-format", "other-extractor"],
)
def test_trial_evidence_refusals_say_what_is_wrong_with_the_record(
    error: TrialEvidenceMissingError, text: str
) -> None:
    """Changed files, a record in another format and one naming another extractor read as three different facts."""
    failure = terminal_failure_payload(
        error, run_id="r0", stage="execution", cleanup_confirmed=True
    )
    assert failure["remediation"] == text


def test_a_tracker_that_refused_reads_differently_from_one_that_did_not_answer() -> None:
    """A tracker that answered with a refusal was reachable: the `mlflow` block names the wrong or a missing experiment."""
    refused, silent = (
        terminal_failure_payload(error, run_id="r0", stage="preflight", cleanup_confirmed=True)[
            "remediation"
        ]
        for error in (
            TrackingTargetUnavailableError("m"),
            TrackingTargetUnavailableError("m", action=_RETRY),
        )
    )
    assert refused == (
        "The `mlflow` block does not reach this experiment's MLflow experiment and runs. "
        f"{_LOG_SAYS_WHY}"
    )
    assert silent == (
        f"The experiment tracker cannot be used; finished trials are kept. {_LOG_SAYS_WHY}"
    )
