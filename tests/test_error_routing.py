"""Operator remediation for mixed refusals and uncertain attempt cleanup, and the agent's failure codes."""

import importlib
import os
import pkgutil
import re
import shutil
import signal
from pathlib import Path
from typing import get_args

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
    ActiveAttemptPersistenceError,
    ArtifactRootConflictError,
    ExhaustedTarget,
    ExperimentLockBusyError,
    IncompleteJournalRecordError,
    LaunchEnvironmentError,
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    PublicationAccessError,
    PublicationCommitError,
    PublicationIntegrityError,
    PublishedStudyMissingError,
    ReplayWithoutFeasibleTrialError,
    ResumeSelectionChangedError,
    ResumeWinnerMissingError,
    RetiringRaise,
    RunRequestError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingSyncRefusedError,
    TrackingTargetUnavailableError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
    WinnerIntegrityError,
)
from phasesweep.engine.evidence import _validate_objective_provenance
from phasesweep.engine.guards import _raise_collected_errors
from phasesweep.engine.paths import _attempts_dir
from phasesweep.engine.prune import PruneReadingChangedError, PruneRefusedError
from phasesweep.errors import (
    FRESH_FORMAT_STUDY,
    ForeignPidNamespaceError,
    GpuConfigurationError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
)
from phasesweep.formats import EVIDENCE_PROVENANCE_SCHEMA_VERSION
from phasesweep.mcp.failures import _FAILURE_CODES, FailureCode, terminal_failure_payload
from phasesweep.mcp.recovery import RunRecoveryError
from phasesweep.mcp.runs import DamagedStateError
from phasesweep.runtime.files import PlatformCapabilityError, UnsafeLockPathError
from phasesweep.runtime.remote_worker import WORKER_CACHE_STEP, WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.tracking.session import SOURCE_FILE, tracking_root
from tests.conftest import cli_refusal_text, make_experiment


def test_worker_cache_refusal_keeps_the_shared_step_without_exposing_the_path() -> None:
    """The runner names a local cache failure and its repair rather than an unavailable tracker."""
    error = WorkerPreparationError(Path("/private/cache"), PermissionError("denied"))
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["code"] == "launch_environment_invalid"
    assert failure["retryable"] is False
    assert failure["actor"] == "operator"
    assert WORKER_CACHE_STEP in failure["remediation"]
    assert "logs/r0.log" in failure["remediation"]
    assert "/private/cache" not in str(failure)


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


def test_a_shared_experiment_lock_does_not_send_the_agent_back_to_retry(tmp_path: Path) -> None:
    """A copy sharing the lock of an idle project needs an independent copy to continue."""
    run_experiment(make_experiment(workdir=tmp_path / "proj", storage="auto", n_trials=1))
    shutil.copytree(tmp_path / "proj", tmp_path / "copy", copy_function=os.link)
    copy = make_experiment(workdir=tmp_path / "copy", storage="auto", n_trials=1)
    with pytest.raises(ArtifactRootConflictError) as refused:
        run_experiment(copy)
    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["retryable"] is False
    assert "without hard links" in failure["remediation"]
    assert str(tmp_path) not in failure["remediation"]


@pytest.mark.parametrize(
    ("shares", "why"),
    [
        ("journal", "its studies are in that project's journal"),
        ("mlflow_runs", "its MLflow records name that project's runs"),
    ],
    ids=["journal", "mlflow-records"],
)
def test_a_copy_refused_for_good_is_sent_to_its_original_projects_entry(
    tmp_path: Path, shares: str, why: str
) -> None:
    """A copy of a standing project whose journal lies outside it, or which holds MLflow records, is refused for as long as that project stands, and the agent is told it is a copy and to continue through that project's own catalog entry, with no path and no claim that a key changed."""
    storage = (
        f"journal:///{tmp_path / 'shared' / 'study.journal'}" if shares == "journal" else "auto"
    )
    run_experiment(make_experiment(workdir=tmp_path / "proj", storage=storage, n_trials=1))
    shutil.copytree(tmp_path / "proj", tmp_path / "copy")
    copy = make_experiment(workdir=tmp_path / "copy", storage=storage, n_trials=1)
    if shares == "mlflow_runs":
        # The record a tree's first MLflow run follows; the copy carries the original's.
        tracking_root(copy).mkdir(parents=True)
        (tracking_root(copy) / SOURCE_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactRootConflictError) as refused:
        run_experiment(copy)

    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert refused.value.copy_shares == shares
    assert (failure["code"], failure["actor"], failure["retryable"]) == (
        "artifact_root_conflict",
        "operator",
        False,
    )
    assert failure["remediation"] == (
        f"This experiment's artifact tree is a copy of a project that still stands, and {why}. "
        "Continue that sweep through the catalog entry of that project, or ask the operator to "
        "set a new `experiment` name to start a fresh study, then launch again."
    )


#: PhaseSweepError subclasses no MCP run, launch, read or recovery can raise, with the reason.
_UNREACHABLE_FROM_MCP: dict[type[PhaseSweepError], str] = {
    NoFeasibleTrialError: "never raised itself; its three subclasses are",
    PlatformCapabilityError: "the MCP server refuses to start on such a host",
    PruneReadingChangedError: "raised only by the `prune` command",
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
        ResumeSelectionChangedError: {
            "changed": ("repeats.reduce 'mean', not the configured 'median'",)
        },
    }
    remediations: dict[str, set[str]] = {}
    for error_type, code, *_ in _FAILURE_CODES:
        kwargs = typed.get(
            error_type, {"phase": "p"} if issubclass(error_type, NoFeasibleTrialError) else {}
        )
        error = (
            WorkerPreparationError(Path(leak), PermissionError(leak))
            if error_type is WorkerPreparationError
            else error_type(leak, remediation=leak, **kwargs)
        )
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


@pytest.mark.parametrize(
    ("phase", "bound"),
    [
        (
            {
                "n_trials": 4,
                "sampler": {"type": "grid", "seed": 0},
                "search_space": {"x": IntParam(type="int", low=1, high=3)},
            },
            "`phases[p].n_trials` to at most 3",
        ),
        ({"n_trials": 2, "search_space": {}}, "`phases[p].n_trials` to at most 1"),
    ],
    ids=["grid", "fixed"],
)
def test_a_target_above_what_a_fresh_phase_can_run_names_its_bound(
    tmp_path: Path, phase: dict[str, object], bound: str
) -> None:
    """A fresh grid or fixed configuration asked for more trials than it can run has no recorded study to contradict, and the agent hears the bound itself, not a log to read for it."""
    with pytest.raises(TrialTargetRefusedError) as refused:
        run_experiment(make_experiment(persistent=tmp_path, **phase))
    text = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )["remediation"]

    assert "is above what its grid or fixed configuration can run" in text, text
    assert bound in text, text
    assert "recorded study" not in text and "logs/r0.log" not in text, text


@pytest.mark.parametrize(
    ("error_type", "code"),
    [
        (PhaseAbortRefusedError, "trial_target_refused"),
        (PhaseTrialsFailedError, "trials_failed"),
        (PhaseTrialsInfeasibleError, "trials_infeasible"),
    ],
    ids=["standing", "live-failed", "live-infeasible"],
)
@pytest.mark.parametrize("settled", [False, True], ids=["awaiting", "settled"])
def test_a_cleanup_abort_asks_for_recovery_then_a_raised_target(
    error_type: type[PhaseAbortRefusedError | NoFeasibleTrialError], code: str, settled: bool
) -> None:
    """A phase aborted for unconfirmed trial cleanup tripped no streak: recovery while that cleanup awaits it, then only a raised ``n_trials`` retires the abort."""
    error = error_type(
        "m",
        action=OperatorAction.FIX_CONFIG if settled else OperatorAction.RUN_RECOVER_RUN,
        phase="p",
        abort_policy="unsafe_process_cleanup",
        retiring_raise="n_trials",
    )
    failure = terminal_failure_payload(
        error, run_id="r0", stage="execution", cleanup_confirmed=True
    )
    text = failure["remediation"]

    assert failure["code"] == code
    assert "unconfirmed trial cleanup" in text
    if settled:
        assert "`recover-run`" not in text and "now settled" in text, text
    else:
        assert text.index("`recover-run`") < text.index("`phases[p].n_trials`")
    assert "`phases[p].n_trials` above the target it aborted at" in text
    for streak_step in ("streak", "max_consecutive_failures", "trainer", "metric"):
        assert streak_step not in text, text


_STREAK_POLICY = "max_consecutive_failures"


@pytest.mark.parametrize(
    ("policy", "measured"),
    [
        ("active_attempt_persistence", False),
        ("unexpected_objective_exception", False),
        ("active_attempt_persistence", True),
        ("unexpected_objective_exception", True),
        ("unsafe_process_cleanup", True),
    ],
)
def test_a_fatal_abort_names_the_logged_error_then_a_raised_target(
    policy: str, measured: bool
) -> None:
    """A standing abort for a fatal error tripped no streak, and no corrected bound retires it: the operator fixes the error the run's log names, then raises ``n_trials``, or, once every draw was measured, tries another configuration."""
    error = PhaseAbortRefusedError(
        "m",
        phase="p",
        abort_policy=policy,
        retiring_raise=None if measured else "n_trials",
        exhausted_target="fixed" if measured else None,
    )
    failure = terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    text = failure["remediation"]

    assert failure["code"] == "trial_target_refused"
    assert text.startswith("A fatal error recorded in phase `p` stops it before any trial."), text
    if measured:
        assert "new `name`" in text and "raise" not in text, text
    else:
        assert text.index("`logs/r0.log`") < text.index(
            "raise `phases[p].n_trials` above the target it aborted at"
        )
    for streak_step in ("streak", "max_consecutive_failures", "trainer", "metric"):
        assert streak_step not in text, text


@pytest.mark.parametrize(
    ("error_type", "retiring", "purpose"),
    [
        (PhaseAbortRefusedError, "n_trials", "so more trials run"),
        (PhaseAbortRefusedError, "max_consecutive_failures", "to run the trials still left"),
        (PhaseTrialsFailedError, "n_trials", "so more trials run"),
        (PhaseTrialsFailedError, "max_consecutive_failures", "to run the trials still left"),
        (PhaseTrialsFailedError, None, "so more trials run"),
    ],
    ids=["standing", "standing-trials-left", "live", "live-trials-left", "met-target"],
)
def test_a_trainer_fix_comes_with_its_raise_and_a_correction_stands_alone(
    error_type: type[PhaseAbortRefusedError | PhaseTrialsFailedError],
    retiring: RetiringRaise | None,
    purpose: str,
) -> None:
    """A corrected bound or extractor re-judges or re-reads the recorded trials on its own, while a fixed trainer runs again only with the raise that retires the streak, or, without one, that buys trials past the met target."""
    error = error_type(
        "m",
        phase="p",
        abort_policy=None if retiring is None else _STREAK_POLICY,
        retiring_raise=retiring,
    )
    text = terminal_failure_payload(error, run_id="r0", stage="execution", cleanup_confirmed=True)[
        "remediation"
    ]

    assert (
        "Ask the operator to correct `metric.min`, `metric.max` or a constraint bound to "
        "re-judge the trials or the `metric` extractor to re-read them, or fix the trainer or the "
        "variables `execution.inherit_env` and `execution.passthrough_env` hand it (`logs/r0.log` "
        "under the catalog's `state_dir` has the details) and "
        f"raise `phases[p].{retiring or 'n_trials'}` {purpose}, then launch again."
    ) in text, text
    assert "retry the failed configurations" not in text
    if error_type is PhaseTrialsFailedError:
        # A streak can end a phase that already measured something, or took its parent's result.
        assert ("none finished feasible" in text) == (retiring is None), text


_GROWN_GRID = "add values to the search space and raise `phases[p].n_trials` to cover the new cells"


@pytest.mark.parametrize(
    ("error_type", "policy", "retiring", "exhausted", "step"),
    [
        (
            PhaseTrialsInfeasibleError,
            None,
            None,
            None,
            "raise `phases[p].n_trials` so more trials run",
        ),
        (
            PhaseTrialsInfeasibleError,
            _STREAK_POLICY,
            "max_consecutive_failures",
            None,
            "raise `phases[p].max_consecutive_failures` to run the trials still left",
        ),
        (PhaseTrialsInfeasibleError, _STREAK_POLICY, None, "grid", _GROWN_GRID),
        (ReplayWithoutFeasibleTrialError, None, None, "grid", _GROWN_GRID),
        (PhaseAbortRefusedError, _STREAK_POLICY, None, "grid", _GROWN_GRID),
    ],
    ids=["infeasible", "infeasible-trials-left", "infeasible-grid", "replay-grid", "standing-grid"],
)
def test_another_configuration_comes_with_the_target_that_runs_it(
    error_type: type[NoFeasibleTrialError | PhaseAbortRefusedError],
    policy: str | None,
    retiring: RetiringRaise | None,
    exhausted: ExhaustedTarget | None,
    step: str,
) -> None:
    """A changed search space alone runs nothing at a met target and a grown grid is refused below its new cells, so the way to other configurations names the target that runs them."""
    error = error_type(
        "m",
        phase="p",
        abort_policy=policy,
        retiring_raise=retiring,
        exhausted_target=exhausted,
    )
    text = terminal_failure_payload(error, run_id="r0", stage="execution", cleanup_confirmed=True)[
        "remediation"
    ]

    assert f"{step}, then launch again." in text, text
    assert "change the search space" not in text, text


@pytest.mark.parametrize(
    ("error", "budgets", "selects"),
    [
        (
            PhaseTimeoutError("m", budget_key="timeout_seconds_per_phase", partial_selection=True),
            ["`timeout_seconds_per_phase`"],
            True,
        ),
        (
            PhaseTimeoutError("m", budget_key="timeout_seconds_per_run"),
            ["`timeout_seconds_per_run`"],
            False,
        ),
        (TimeoutError("m"), ["`timeout_seconds_per_phase`", "`timeout_seconds_per_run`"], False),
    ],
    ids=["partial-selection", "no-selection", "bare"],
)
def test_a_timeout_offers_the_partial_opt_in_only_where_it_selects_a_winner(
    error: BaseException, budgets: list[str], selects: bool
) -> None:
    """``allow_incomplete_on_timeout`` is offered only for a timeout it turns into a selection; every other timeout names its budget alone."""
    text = terminal_failure_payload(error, run_id="r0", stage="execution", cleanup_confirmed=True)[
        "remediation"
    ]

    assert all(budget in text for budget in budgets), text
    assert ("allow_incomplete_on_timeout" in text) is selects, text


def _other_format_evidence() -> TrialEvidenceMissingError:
    """Raise the evidence refusal for a provenance record another PhaseSweep format wrote."""
    with pytest.raises(TrialEvidenceMissingError) as refused:
        _validate_objective_provenance(
            {"schema_version": EVIDENCE_PROVENANCE_SCHEMA_VERSION - 1}, subject="Trial 0"
        )
    return refused.value


@pytest.mark.parametrize(
    ("error", "steps", "absent"),
    [
        (TrialEvidenceMissingError("m"), ["restore the trial's directory"], []),
        (
            _other_format_evidence(),
            [FRESH_FORMAT_STUDY],
            ["restore", "`name`"],
        ),
        # The extractor check's raise: the record names another extractor than its study reads.
        (
            TrialEvidenceMissingError("m", action=OperatorAction.FRESH_NAMESPACE),
            ["give its phase a new `name`", "set a new `experiment` name"],
            ["restore", "ledger"],
        ),
    ],
    ids=["changed-files", "other-format", "other-extractor"],
)
def test_trial_evidence_refusals_name_the_step_their_raise_needs(
    error: TrialEvidenceMissingError, steps: list[str], absent: list[str]
) -> None:
    """Restoring the trial's files clears only changed files: a record in another format needs a fresh experiment and ledger, one naming another extractor a fresh study."""
    text = terminal_failure_payload(error, run_id="r0", stage="execution", cleanup_confirmed=True)[
        "remediation"
    ]

    assert all(step in text for step in steps), text
    assert not any(step in text for step in absent), text


def test_a_tracker_refusal_names_the_mlflow_experiment_and_the_way_past_a_lost_store() -> None:
    """A tracker that answered with a refusal was reachable: the configured MLflow experiment is missing or deleted, or the block reaches another server or experiment than this experiment's runs. Runs gone for good continue after the operator's `sync-tracking --new-store`, never under a new `experiment` name that retrains every trial."""
    text = terminal_failure_payload(
        TrackingTargetUnavailableError("m"), run_id="r0", stage="preflight", cleanup_confirmed=True
    )["remediation"]

    assert "create or restore the MLflow experiment the `mlflow` block names" in text, text
    assert "server and experiment that hold this experiment's earlier runs" in text, text
    assert "tracker is gone" not in text, text
    assert "ask the operator to run `phasesweep sync-tracking` with `--new-store`" in text, text
    assert "set a new `experiment` name" not in text, text


_A = OperatorAction
_CLEANUP = "unsafe_process_cleanup"
#: The action, abort policy and retiring raise a phase's failure carries: none for a phase that
#: ended without an abort or without storage, then each streak and cleanup state.
_ABORTS: list[tuple[OperatorAction, str | None, RetiringRaise | None]] = [
    (_A.INSPECT_LOGS, None, None),
    (_A.FIX_CONFIG, "max_consecutive_failures", None),
    (_A.FIX_CONFIG, "max_consecutive_failures", "n_trials"),
    (_A.FIX_CONFIG, "max_consecutive_failures", "max_consecutive_failures"),
    (_A.FIX_CONFIG, _CLEANUP, None),
    (_A.FIX_CONFIG, _CLEANUP, "n_trials"),
    (_A.RUN_RECOVER_RUN, _CLEANUP, "n_trials"),
]
#: Every error a run can end with, built as its raise sites build it: each distinct action a
#: raise site passes, with the typed fields its wording reads.
_RAISED: list[BaseException] = [
    PhaseTimeoutError("m", budget_key="timeout_seconds_per_phase"),
    PhaseTimeoutError("m", budget_key="timeout_seconds_per_phase", partial_selection=True),
    TimeoutError("m"),
    PhaseSweepShutdown(signal.SIGTERM, ShutdownCleanupReport(signal.SIGTERM, True, ())),
    RuntimeError("m"),
    ForeignPidNamespaceError("m"),
    UnsafeProcessCleanupError("m"),
    *(
        ProcessCleanupUncertainError("m", action=action)
        for action in (
            _A.RUN_RECOVER_RUN,
            _A.RESTORE_TREE,
            _A.RESTORE_LEDGER,
            _A.INSPECT_LOGS,
        )
    ),
    ExperimentLockBusyError("m"),
    *(
        ArtifactRootConflictError("m", action=action)
        for action in (_A.FRESH_NAMESPACE, _A.FIX_CONFIG, _A.RESTORE_TREE, _A.INSPECT_LOGS)
    ),
    ResumeSelectionChangedError("m", changed=("different metric or constraint bounds",)),
    ResumeWinnerMissingError("m"),
    StudyFingerprintMismatchError("m"),
    StudyFingerprintMismatchError("m", action=_A.FIX_CONFIG),
    StudySchemaMismatchError("m"),
    PublishedStudyMissingError("m"),
    IncompleteJournalRecordError("m"),
    IncompleteJournalRecordError("m", action=_A.RETRY),
    *(
        StudyStorageUnavailableError("m", action=action)
        for action in (_A.RESTORE_LEDGER, _A.INSPECT_LOGS, _A.FIX_CONFIG)
    ),
    *(
        UnsafeLockPathError("m", action=action)
        for action in (None, _A.FIX_CONFIG, _A.PROVISION_LOCK_DIR)
    ),
    DamagedStateError("m"),
    ActiveAttemptPersistenceError("m"),
    PublicationIntegrityError("m"),
    PublicationAccessError("m"),
    PublicationCommitError("m"),
    WinnerIntegrityError("m"),
    WinnerIntegrityError("m", action=_A.FIX_CONFIG),
    TrialEvidenceMissingError("m"),
    TrialEvidenceMissingError("m", action=_A.FRESH_NAMESPACE),
    TrialEvidenceMissingError("m", action=_A.FRESH_NAMESPACE, other_format=True),
    TrackingTargetUnavailableError("m"),
    TrackingTargetUnavailableError("m", action=_A.RETRY),
    TrialTargetRefusedError("m", phase="p", n_trials_at_least=7),
    LaunchEnvironmentError("m"),
    GpuConfigurationError("m"),
    GpuConfigurationError("m", opt_in_cures=True),
    GpuConfigurationError("m", nvidia_smi_blind=True),
    GpuConfigurationError("m", opt_in_cures=True, nvidia_smi_blind=True),
    *(
        PhaseAbortRefusedError(
            "m", action=action, phase="p", abort_policy=policy, retiring_raise=retiring
        )
        for action, policy, retiring in _ABORTS
        if action is not _A.INSPECT_LOGS
    ),
    *(
        error_type("m", action=action, phase="p", abort_policy=policy, retiring_raise=retiring)
        for error_type in (PhaseTrialsFailedError, PhaseTrialsInfeasibleError)
        for action, policy, retiring in _ABORTS
    ),
    # A replay carries the action of the selection refusal it wraps.
    ReplayWithoutFeasibleTrialError("m", action=_A.INSPECT_LOGS, phase="p"),
    *(
        PhaseSweepError("m", action=action)
        for action in (
            _A.INSPECT_LOGS,
            _A.RETRY,
            _A.FIX_CONFIG,
            _A.RESTORE_TREE,
            _A.RUN_RECOVER_RUN,
        )
    ),
]

#: Who the first instruction in a remediation addresses, by its wording.
_INSTRUCTIONS = {"ask the operator": "operator", "launch again": "agent", "a new run": "agent"}


@pytest.mark.contract
def test_every_failure_actor_is_who_its_remediation_first_addresses() -> None:
    """``actor`` names who takes the remediation's first step, and only the agent's step can be ``retryable``.

    An agent failure that is not retryable, a launch whose ``from_phase`` skipped a phase it
    cannot skip, names the changed call. Every code a run's error can carry is covered;
    ``result_snapshot_unavailable`` comes only from a read of the run's durable state.
    """
    codes: set[str] = set()
    for error in _RAISED:
        failure = terminal_failure_payload(
            error, run_id="r0", stage="execution", cleanup_confirmed=True
        )
        text = failure["remediation"]
        first = re.search("|".join(_INSTRUCTIONS), text, re.IGNORECASE)
        assert first is not None, text
        assert failure["actor"] == _INSTRUCTIONS[first[0].lower()], (repr(error), text)
        if failure["retryable"]:
            assert failure["actor"] == "agent", text
        elif failure["actor"] == "agent":
            assert "from_phase" in text, text
        codes.add(failure["code"])
    assert codes == set(get_args(FailureCode)) - {"result_snapshot_unavailable"}
