"""The path-free ``failure`` payload a run records and a run read reports."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from phasesweep.engine.errors import (
    COPY_SHARES_TEXT,
    ActiveAttemptPersistenceError,
    ArtifactRootConflictError,
    BudgetBelowOneTrialError,
    ConcurrentSweepError,
    ExperimentLockBusyError,
    IncompleteJournalRecordError,
    LaunchEnvironmentError,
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
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
    TrialEvidenceMissingError,
    WinnerIntegrityError,
)
from phasesweep.engine.fingerprints import capped_listing
from phasesweep.errors import (
    FRESH_FORMAT_STUDY,
    OTHER_FORMAT_STEP,
    AmbientCudaVisibilityError,
    ForeignPidNamespaceError,
    GpuConfigurationError,
    OperatorAction,
    PathFreeStep,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
)
from phasesweep.mcp.errors import (
    EXPERIMENT_LOCK_HELD,
    NEW_RUN_RESUMES,
    recover_run_step,
    run_log_reference,
    sweeps_running_text,
)
from phasesweep.mcp.runs import DamagedStateError, RunHandle, RunnerView, RunObservation, RunStore
from phasesweep.mcp.snapshots import McpPublicationState, parse_result_snapshot
from phasesweep.runtime.files import UnsafeLockPathError
from phasesweep.runtime.json import JsonObject, json_object
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown, signal_name
from phasesweep.runtime.terminal import command_line

FailureCode: TypeAlias = Literal[
    "fingerprint_mismatch",
    "artifact_root_conflict",
    "study_schema_mismatch",
    "storage_unavailable",
    "tracking_unavailable",
    "published_study_missing",
    "phase_stopped",
    "launch_environment_invalid",
    "experiment_busy",
    "trials_failed",
    "trials_infeasible",
    "replay_without_feasible_trial",
    "timeout",
    "cleanup_uncertain",
    "cancelled",
    "result_snapshot_unavailable",
    "publication_not_committed",
    "publication_corrupt",
    "publication_unreadable",
    "resume_refused",
    "winner_unusable",
    "trial_evidence_missing",
    "run_stopped",
    "internal_error",
]

FailureStage: TypeAlias = Literal["preflight", "execution", "cleanup"]
#: Where a sweep no MCP run describes stands: running, published, or stopped by a shutdown
#: signal, by its time limit with or without progress to carry forward, by another recorded error, or with
#: no outcome recorded.
OutsideSweepOutcome: TypeAlias = Literal[
    "running", "published", "signal", "timeout", "budget_below_one_trial", "error", "no_outcome"
]


class FailureCausePayload(BaseModel):
    """Safe secondary cause retained beneath an actionable terminal failure."""

    model_config = ConfigDict(extra="forbid")

    code: FailureCode
    stage: FailureStage
    retryable: bool = Field(
        description=(
            "Whether launch_run with the same arguments can succeed before anyone changes anything."
        )
    )
    remediation: str


class FailurePayload(FailureCausePayload):
    """Path-free terminal failure category and recovery policy."""

    cause: FailureCausePayload | None = None


def failure_payload(
    code: FailureCode,
    stage: FailureStage,
    remediation: str,
    *,
    retryable: bool = False,
) -> JsonObject:
    """Build one failure.

    :param FailureCode code: Failure category.
    :param FailureStage stage: Stage the failure is reported at.
    :param str remediation: What happened and at most one step, as the agent reads or relays it.
    :param bool retryable: The same launch, repeated unchanged, can succeed.
    :return JsonObject: The failure, with no cause.
    """
    return {
        "code": code,
        "stage": stage,
        "retryable": retryable,
        "remediation": remediation,
    }


def stop_for_recovery(run_id: str) -> str:
    """Give the user's recover-run step for one run.

    :param str run_id: Run the user recovers.
    :return str: One sentence.
    """
    return f"Ask the user to {recover_run_step(run_id)}."


def cleanup_uncertain_payload(run_id: str) -> JsonObject:
    """Build the failure of a run whose processes may still be alive.

    :param str run_id: Run whose cleanup is uncertain.
    :return JsonObject: The ``"cleanup_uncertain"`` failure.
    """
    return failure_payload("cleanup_uncertain", "cleanup", _cleanup_text(run_id))


def _cleanup_text(run_id: str) -> str:
    """Say that a run's processes may still be alive, and give the step that settles them.

    :param str run_id: Run whose cleanup is uncertain.
    :return str: Two sentences.
    """
    return f"Processes of this run could not be confirmed gone. {stop_for_recovery(run_id)}"


#: A lock directory a launch cannot use, which a run's preflight failure and a launch refused
#: before its spawn both report.
LOCK_DIR_UNUSABLE = "This MCP server cannot write PhaseSweep's lock directory."
#: An artifact root or journal directory a launch could not create its locks in.
EXPERIMENT_TREE_UNWRITABLE = (
    "This server cannot write under the experiment's `workdir` or beside its `storage` journal."
)
#: A configured path a launch cannot reach
#: (:func:`phasesweep.engine.locking.unreachable_launch_path`), as on a drive that is not mounted.
EXPERIMENT_PATH_UNREACHABLE = (
    "The experiment's `workdir` or `storage` journal is missing or behind a dangling link."
)

_OTHER_FORMAT = (
    f"The recorded results are in another PhaseSweep format. Ask the user to {FRESH_FORMAT_STUDY}."
)

# What each failure says over MCP. An exception's own message is forwarded only where no raise of
# its type names a host path or a sampled value; any other failure states its fact here and points
# at the run's log, which holds the message.
Wording: TypeAlias = Callable[[PhaseSweepError, str], str]


def _forwarded(error: PhaseSweepError, _run_id: str) -> str:
    """Give the error's own message, which names no path and no sampled value.

    :param PhaseSweepError error: The failure.
    :param str _run_id: Unused.
    :return str: The message.
    """
    return str(error)


def _with_log(fact: str, run_id: str) -> str:
    """Follow a fact with the log that holds the detail it leaves out.

    :param str fact: What happened, as a sentence.
    :param str run_id: Run whose log is named.
    :return str: Two sentences.
    """
    return f"{fact} {run_log_reference(run_id)} says why."


def _logged(fact: str) -> Wording:
    """Word every error of a type by one fact and the run's log.

    :param str fact: What happened, as a sentence.
    :return Wording: The wording.
    """
    return lambda _error, run_id: _with_log(fact, run_id)


def _with_users_step(fact: str, error: PhaseSweepError) -> str:
    """Follow a fact with the step the command line prints for the same error.

    :param str fact: What happened, as a sentence.
    :param PhaseSweepError error: The failure.
    :return str: The fact, then the step if the error has one that names no path.
    """
    step = error.remediation
    if not isinstance(step, PathFreeStep):
        return fact
    return f"{fact} Ask the user to {step[0].lower()}{step[1:]}"


def copy_wording(error: ArtifactRootConflictError) -> str | None:
    """Tell the agent, with no path, that the entry's tree is a copy of a standing project.

    A run's failure and a launch refused before its spawn both give it.

    :param ArtifactRootConflictError error: The conflict, marked where it is raised when it
        refuses a copy.
    :return str | None: The refusal, or ``None`` for a conflict that is not a copy's.
    """
    if error.copy_shares is None:
        return None
    return (
        "This experiment's artifact tree is a copy of another project's, which still stands, and "
        f"shares its {COPY_SHARES_TEXT[error.copy_shares]}"
    )


def _artifact_root_wording(error: PhaseSweepError, run_id: str) -> str:
    """Tell an unreadable, changing, unsupported or differently owned tree from a copied one.

    :param PhaseSweepError error: The conflict, whose action tells the cases apart.
    :param str run_id: Run whose log names the tree's files.
    :return str: The remediation.
    """
    copied = copy_wording(error) if isinstance(error, ArtifactRootConflictError) else None
    if copied is not None:
        return copied
    if error.action is OperatorAction.RESTORE_TREE:
        return _with_log("The experiment's artifact tree cannot be read or bound.", run_id)
    if error.action is OperatorAction.INSPECT_LOGS:
        return _with_log(
            "The experiment's artifact tree changed while its ledger was being read.", run_id
        )
    if error.action is OperatorAction.FRESH_NAMESPACE:
        return _with_log(
            "The experiment's artifact tree or ledger holds results this PhaseSweep cannot use.",
            run_id,
        )
    changed = (
        "The experiment's artifact tree or ledger was created under another `storage` or `workdir`."
    )
    return _with_users_step(_with_log(changed, run_id), error)


def _fingerprint_wording(error: PhaseSweepError, run_id: str) -> str:
    """Say that a study ran under another config, whose changed values the log lists.

    :param PhaseSweepError error: The mismatch, whose message can name a directory.
    :param str run_id: Run whose log lists what changed.
    :return str: The remediation.
    """
    changed = "A phase's recorded study ran under another config or trainer environment."
    if isinstance(error, StudyFingerprintMismatchError):
        keys = [f"`{key}`" for key in error.changed_keys if re.fullmatch(r"[A-Za-z0-9_.-]+", key)]
        if keys:
            changed += f" Changed keys are {capped_listing(keys)}."
    return _with_users_step(_with_log(changed, run_id), error)


def _resume_wording(error: PhaseSweepError, _run_id: str) -> str:
    """Say why a phase the launch skipped has no winner it can reuse.

    :param PhaseSweepError error: A missing winner, or one selected under a config that has
        since changed.
    :param str _run_id: Unused.
    :return str: The remediation.
    """
    why = (
        f"was selected under {error.selected_under}"
        if isinstance(error, ResumeSelectionChangedError)
        else "has no published winner"
    )
    # The agent chose what to skip, so the step is its own, not the command line's.
    return f"A phase this launch skipped {why}. Launch without `from_phase`."


def _storage_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name the store that failed: ledger, lock directory, state directory or attempt record.

    :param PhaseSweepError error: The storage failure; its type and action tell them apart.
    :param str run_id: Run whose log names the damaged path.
    :return str: The remediation.
    """
    if isinstance(error, StudyStorageUnavailableError) and error.action is OperatorAction.RETRY:
        return "The study ledger was busy or replaced while this run opened it."
    if isinstance(error, UnsafeLockPathError):
        return LOCK_DIR_UNUSABLE
    if isinstance(error, DamagedStateError):
        return "The MCP state directory is missing a part, or its format marker is unreadable."
    if isinstance(error, ActiveAttemptPersistenceError):
        return _with_log("No trainer was started: an attempt record could not be written.", run_id)
    return _with_log("The study ledger could not be read or written.", run_id)


def _publication_wording(state: Literal["failed", "permission_denied"]) -> str:
    """Word an unusable publication, which blocks every launch of the experiment.

    :param Literal["failed", "permission_denied"] state: The publication verdict.
    :return str: The remediation.
    """
    if state == "failed":
        return (
            "The experiment's published result is damaged, so no launch can start; "
            f"`{command_line('status', 'CONFIG')}` names the file."
        )
    return "This server cannot read the experiment's published result, so no launch can start."


def _winner_wording(error: PhaseSweepError, run_id: str) -> str:
    """Separate a partial winner a resume cannot reuse from an unreadable winner record.

    :param PhaseSweepError error: The winner failure; its only ``FIX_CONFIG`` raise is the
        partial winner of a phase ``from_phase`` skipped.
    :param str run_id: Run whose log names the unreadable record.
    :return str: The remediation.
    """
    if error.action is OperatorAction.FIX_CONFIG:
        return _with_users_step(
            "A phase this launch skipped has an incomplete result, and its "
            "`allow_incomplete_on_timeout` is false.",
            error,
        )
    return _with_log("A saved winner or generation record this run needs is damaged.", run_id)


def _evidence_wording(error: PhaseSweepError, run_id: str) -> str:
    """Separate a trial another extractor measured from one whose files are missing or changed.

    :param PhaseSweepError error: The refusal; ``FRESH_NAMESPACE`` marks a record that intact
        files cannot clear.
    :param str run_id: Run whose log names the trial and its phase.
    :return str: The remediation.
    """
    fact = (
        "A recorded trial was measured with another metric extractor."
        if error.action is OperatorAction.FRESH_NAMESPACE
        else "A recorded trial's files are missing or changed."
    )
    return _with_users_step(_with_log(fact, run_id), error)


def _tracking_wording(error: PhaseSweepError, run_id: str) -> str:
    """Separate a tracker that gave no usable answer from a target it refused.

    :param PhaseSweepError error: The tracking failure; ``RETRY`` marks a tracker that a later
        launch can find answering.
    :param str run_id: Run whose log holds the tracker's error.
    :return str: The remediation.
    """
    return _with_log(
        "The experiment tracker cannot be used; finished trials are kept."
        if error.action is OperatorAction.RETRY
        else "The `mlflow` block does not reach this experiment's MLflow experiment and runs.",
        run_id,
    )


#: Where the reason each trial failed is when the run launched none of them, so its log has none.
_TRIALS_SAY_WHY = "`phasesweep status CONFIG --trials` shows each trial's value or failure."


def _replay_wording(error: PhaseSweepError, _run_id: str) -> str:
    """Give the engine's own text for recorded trials without a winner, and where any failure is.

    :param PhaseSweepError error: The refusal, whose cause tells failed trials from infeasible ones.
    :param str _run_id: Unused; the run launched no trial, so its log holds no reason.
    :return str: The remediation.
    """
    failed = isinstance(error.__cause__, PhaseTrialsFailedError)
    return f"{error} {_TRIALS_SAY_WHY}" if failed else str(error)


def _stopped_phase_wording(error: PhaseSweepError, run_id: str) -> str:
    """Give the engine's own text for a phase that stopped, without an error that can name a path.

    :param PhaseSweepError error: The refusal of a phase whose study records a stop.
    :param str run_id: Run whose log quotes the recorded error.
    :return str: The remediation.
    """
    path_free = error.path_free if isinstance(error, PhaseAbortRefusedError) else None
    return f"{error} {_TRIALS_SAY_WHY}" if path_free is None else _with_log(path_free, run_id)


def _environment_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name the GPU or trainer settings that keep any trial from starting.

    :param PhaseSweepError error: A GPU isolation or trainer launch refusal.
    :param str run_id: Run whose log names the unusable setting.
    :return str: The remediation.
    """
    if isinstance(error, GpuConfigurationError):
        if error.nvidia_smi_blind:
            return "nvidia-smi provided no usable GPU inventory for this MCP server."
        if isinstance(error, AmbientCudaVisibilityError):
            return (
                "`CUDA_VISIBLE_DEVICES` in this MCP server's environment does not name GPUs that "
                "nvidia-smi lists."
            )
        if error.opt_in_cures:
            return (
                "A parallel phase needs a GPU or `allow_no_gpu_isolation: true`, and no GPU was "
                "found."
            )
        return _with_log(
            "The phase's `gpu_ids` or `CUDA_VISIBLE_DEVICES` cannot be used on this host.", run_id
        )
    return _with_log(
        "No trial could start: `execution.cwd`, `trial_command` or the environment it runs with "
        "cannot be used.",
        run_id,
    )


def _stopped_run_wording(error: PhaseSweepError, run_id: str) -> str:
    """Word a failure no narrower type describes by its action.

    :param PhaseSweepError error: The failure.
    :param str run_id: Run whose log holds the error.
    :return str: The remediation.
    """
    if error.action is OperatorAction.RETRY:
        return "The run stopped before finishing; finished trials are kept."
    if error.action is OperatorAction.RUN_RECOVER_RUN:
        return _cleanup_text(run_id)
    return _with_log("The run stopped on an error.", run_id)


class _Route(NamedTuple):
    """How one error type reaches the agent: its code and its wording."""

    error_type: type[PhaseSweepError]
    code: FailureCode
    wording: Wording


# First matching exception type determines the durable failure code and its wording. Every
# PhaseSweepError subclass a run, launch, read or recovery can raise has its own row, so a new
# class is mapped on purpose; the last row words the base class's direct raises.
_FAILURE_CODES: tuple[_Route, ...] = (
    _Route(BudgetBelowOneTrialError, "timeout", lambda e, _r: _with_users_step(str(e), e)),
    _Route(PhaseTimeoutError, "timeout", lambda e, _r: str(e)),
    _Route(ForeignPidNamespaceError, "cleanup_uncertain", lambda _e, r: _cleanup_text(r)),
    _Route(UnsafeProcessCleanupError, "cleanup_uncertain", lambda _e, r: _cleanup_text(r)),
    _Route(ProcessCleanupUncertainError, "cleanup_uncertain", lambda _e, r: _cleanup_text(r)),
    _Route(ExperimentLockBusyError, "experiment_busy", lambda _e, _r: EXPERIMENT_LOCK_HELD),
    _Route(
        ConcurrentSweepError,
        "experiment_busy",
        lambda e, _r: sweeps_running_text(
            [(None, name) for name in e.experiments] if isinstance(e, ConcurrentSweepError) else []
        ),
    ),
    _Route(ArtifactRootConflictError, "artifact_root_conflict", _artifact_root_wording),
    _Route(ResumeSelectionChangedError, "resume_refused", _resume_wording),
    _Route(ResumeWinnerMissingError, "resume_refused", _resume_wording),
    _Route(StudyFingerprintMismatchError, "fingerprint_mismatch", _fingerprint_wording),
    _Route(
        StudySchemaMismatchError,
        "study_schema_mismatch",
        _logged("The ledger or the artifact tree holds a record this PhaseSweep cannot read."),
    ),
    _Route(PublishedStudyMissingError, "published_study_missing", _forwarded),
    _Route(IncompleteJournalRecordError, "storage_unavailable", _storage_wording),
    _Route(StudyStorageUnavailableError, "storage_unavailable", _storage_wording),
    _Route(UnsafeLockPathError, "storage_unavailable", _storage_wording),
    _Route(DamagedStateError, "storage_unavailable", _storage_wording),
    _Route(ActiveAttemptPersistenceError, "storage_unavailable", _storage_wording),
    _Route(
        PublicationIntegrityError,
        "publication_corrupt",
        lambda _e, _r: _publication_wording("failed"),
    ),
    _Route(
        PublicationAccessError,
        "publication_unreadable",
        lambda _e, _r: _publication_wording("permission_denied"),
    ),
    _Route(
        PublicationCommitError,
        "publication_not_committed",
        _logged("This run's result was not published."),
    ),
    _Route(WinnerIntegrityError, "winner_unusable", _winner_wording),
    _Route(TrialEvidenceMissingError, "trial_evidence_missing", _evidence_wording),
    _Route(TrackingTargetUnavailableError, "tracking_unavailable", _tracking_wording),
    _Route(
        WorkerPreparationError,
        "launch_environment_invalid",
        _logged("The tracker worker's cache directory cannot be prepared."),
    ),
    _Route(PhaseAbortRefusedError, "phase_stopped", _stopped_phase_wording),
    _Route(LaunchEnvironmentError, "launch_environment_invalid", _environment_wording),
    _Route(AmbientCudaVisibilityError, "launch_environment_invalid", _environment_wording),
    _Route(GpuConfigurationError, "launch_environment_invalid", _environment_wording),
    _Route(
        PhaseTrialsFailedError,
        "trials_failed",
        lambda error, run_id: _with_log(str(error), run_id),
    ),
    _Route(PhaseTrialsInfeasibleError, "trials_infeasible", _forwarded),
    _Route(ReplayWithoutFeasibleTrialError, "replay_without_feasible_trial", _replay_wording),
    _Route(PhaseSweepError, "run_stopped", _stopped_run_wording),
)


def _error_failure(error: BaseException, *, run_id: str, stage: str | None) -> JsonObject:
    """Map one exception to its failure, worded from its type, action and typed attributes.

    :param BaseException error: Exception whose type selects the code.
    :param str run_id: Run whose log and recover-run step the remediation names.
    :param str | None stage: Stage the error occurred at; any other value reports ``execution``.
    :return JsonObject: The failure, ``internal_error`` for an exception that is no PhaseSweepError.
    """
    failure_stage: FailureStage = (
        "preflight" if stage == "preflight" else "cleanup" if stage == "cleanup" else "execution"
    )
    if not isinstance(error, PhaseSweepError):
        if isinstance(error, PhaseSweepShutdown):
            return failure_payload(
                "cancelled",
                failure_stage,
                f"The run was stopped by {signal_name(error.signum)}; {NEW_RUN_RESUMES}.",
                retryable=True,
            )
        if isinstance(error, TimeoutError):
            return failure_payload(
                "timeout", failure_stage, "The run reached its time limit.", retryable=True
            )
        return failure_payload(
            "internal_error",
            failure_stage,
            _with_log("The run stopped on an internal error.", run_id),
        )
    route = next(route for route in _FAILURE_CODES if isinstance(error, route.error_type))
    cleanup = route.code == "cleanup_uncertain"
    return failure_payload(
        route.code,
        "cleanup" if cleanup else failure_stage,
        _OTHER_FORMAT if error.remediation == OTHER_FORMAT_STEP else route.wording(error, run_id),
        # A fresh budget can carry on from a finished trial or a trainer's saved progress.
        retryable=not cleanup
        and (
            error.action is OperatorAction.RETRY
            or (
                isinstance(error, PhaseTimeoutError)
                and not isinstance(error, BudgetBelowOneTrialError)
            )
        ),
    )


def terminal_failure_payload(
    error: BaseException,
    *,
    run_id: str,
    stage: str | None,
    cleanup_confirmed: bool,
) -> dict[str, object]:
    """Classify a run's terminal error; unconfirmed cleanup outranks it and keeps it as the cause.

    :param BaseException error: Primary terminal error.
    :param str run_id: Run the failure is recorded for.
    :param str | None stage: Stage at which the primary error occurred.
    :param bool cleanup_confirmed: Whether child-process cleanup was confirmed.
    :return dict[str, object]: Validated, path-free failure payload.
    """
    payload = _error_failure(error, run_id=run_id, stage=stage)
    if not cleanup_confirmed:
        if not isinstance(error, ProcessCleanupUncertainError):
            payload = {**cleanup_uncertain_payload(run_id), "cause": payload}
        elif isinstance(error.__cause__, StudyStorageUnavailableError):
            payload["cause"] = _error_failure(error.__cause__, run_id=run_id, stage=stage)
    return FailurePayload.model_validate(payload).model_dump(mode="json", exclude_none=True)


def _with_cause(failure: JsonObject, cause: JsonObject | None) -> JsonObject:
    """Attach a failure beneath another as its cause, dropping the cause's own cause.

    :param JsonObject failure: Failure the response reports.
    :param JsonObject | None cause: Failure to keep beneath it, or ``None`` for none.
    :return JsonObject: ``failure`` with ``cause`` attached when one is given.
    """
    if cause is None:
        return failure
    return {**failure, "cause": {key: value for key, value in cause.items() if key != "cause"}}


_CLEANUP_SETTLED_REMEDIATION = (
    f"The run ended without completing, and its processes are gone; {NEW_RUN_RESUMES}."
)


# A run's claim refuses either verdict, so the failure precedes the next launch's preflight.
_PUBLICATION_FAILURES: dict[str, JsonObject] = {
    "failed": failure_payload("publication_corrupt", "preflight", _publication_wording("failed")),
    "permission_denied": failure_payload(
        "publication_unreadable", "preflight", _publication_wording("permission_denied")
    ),
}


def outside_sweep_failure(
    outcome: OutsideSweepOutcome, publication_integrity: McpPublicationState | None
) -> JsonObject | None:
    """Word how a sweep no MCP run describes, such as one started with ``phasesweep run``, stopped.

    :param OutsideSweepOutcome outcome: What its lock and current-generation pointer say.
    :param McpPublicationState | None publication_integrity: The read's publication verdict,
        which a published sweep reports when unusable, or ``None`` when the response has none.
    :return JsonObject | None: The failure, or ``None`` when there is none.
    """
    if outcome == "running":
        return None
    if outcome == "signal":
        return failure_payload(
            "cancelled",
            "execution",
            f"The sweep was stopped by a signal; {NEW_RUN_RESUMES}.",
            retryable=True,
        )
    if outcome == "timeout":
        return failure_payload(
            "timeout",
            "execution",
            "The sweep reached its time limit. A new run keeps finished trials. If none finished, "
            "rerun only if the trainer can resume from its saved files. Otherwise ask the user to "
            "raise the limit.",
            retryable=True,
        )
    if outcome == "budget_below_one_trial":
        return failure_payload(
            "timeout",
            "execution",
            "The sweep reached its time limit before it finished a trial. Ask the user to raise "
            "that limit.",
        )
    if outcome == "no_outcome":
        return failure_payload(
            "run_stopped",
            "execution",
            "The sweep ended without recording an outcome, as when its process is killed; "
            f"{NEW_RUN_RESUMES} and waits for trainers that still have a live supervisor and "
            "can give it a usable result.",
            retryable=True,
        )
    if outcome == "error":
        return failure_payload(
            "run_stopped",
            "execution",
            "The sweep stopped on an error; its finished trials are kept. "
            f"`{command_line('status', 'CONFIG')}` or `run.log` in its artifact tree says why.",
        )
    return (
        None if publication_integrity is None else _PUBLICATION_FAILURES.get(publication_integrity)
    )


def response_failure(
    runs: RunStore,
    handle: RunHandle,
    *,
    view: RunnerView,
    observation: RunObservation,
    force_snapshot_unavailable: bool = False,
    publication_integrity: McpPublicationState | None = None,
) -> JsonObject | None:
    """Return the failure a run read reports, naming recover-run whenever it can settle the run.

    A stopped run with no failure of its own reports a ``failed`` or ``permission_denied``
    publication instead.

    :param RunStore runs: Store holding the run's durable state.
    :param RunHandle handle: Run being read.
    :param RunnerView view: The read's derivation of the runner.
    :param RunObservation observation: The read's observation of the run.
    :param bool force_snapshot_unavailable: The response reports the terminal snapshot unavailable.
    :param McpPublicationState | None publication_integrity: The response's publication verdict,
        or ``None`` when it reports none.
    :return JsonObject | None: The failure, or ``None`` when the run has none.
    """
    diagnosis = diagnose(
        runs,
        handle,
        view=view,
        observation=observation,
        force_snapshot_unavailable=force_snapshot_unavailable,
    )
    if observation.recovery_required and not diagnosis.names_recover_run:
        if handle.launch_state == "launching" and observation.terminal_status is None:
            # A later launch removes the record of a server that stopped before its spawn, and
            # recover-run refuses a launch that is still starting, so there is no step.
            return failure_payload(
                "cleanup_uncertain",
                "cleanup",
                f"Run {handle.run_id} has no recorded runner: it is still starting, or its "
                "server stopped before any trial ran.",
            )
        if observation.snapshot_recovery_required and not observation.cleanup_recovery_required:
            snapshot_unfinished = failure_payload(
                "result_snapshot_unavailable",
                "cleanup",
                "The runner stopped before it finished recording this run's results. "
                f"{stop_for_recovery(handle.run_id)}",
            )
            return _with_cause(snapshot_unfinished, diagnosis.recorded)
        return _with_cause(cleanup_uncertain_payload(handle.run_id), diagnosis.recorded)
    if (
        diagnosis.failure is None
        and publication_integrity is not None
        and observation.state != "running"
    ):
        return _PUBLICATION_FAILURES.get(publication_integrity)
    return diagnosis.failure


@dataclass(frozen=True)
class Diagnosis:
    """A run's diagnosed failure, its own recorded failure, and whether the first names recover-run."""

    failure: JsonObject | None
    recorded: JsonObject | None
    names_recover_run: bool


def diagnose(
    runs: RunStore,
    handle: RunHandle,
    *,
    view: RunnerView,
    observation: RunObservation,
    force_snapshot_unavailable: bool = False,
) -> Diagnosis:
    """Diagnose one run's failure from its recorded status, cleanup record and runner.

    :param RunStore runs: Store holding the run's durable state.
    :param RunHandle handle: Run being diagnosed.
    :param RunnerView view: The read's derivation of the runner.
    :param RunObservation observation: The read's observation of the run.
    :param bool force_snapshot_unavailable: The response reports the terminal snapshot unavailable.
    :return Diagnosis: The failure to report, the run's validated recorded failure, and whether
        the reported failure asks the user for ``recover-run``.
    """
    terminal: Mapping[str, object] = observation.terminal_status or {}
    persisted: JsonObject | None = None
    recorded_failure = terminal.get("failure")
    if recorded_failure is None and observation.terminal_status is None:
        recorded_failure = runs.cleanup_failure(handle)
    if recorded_failure is not None:
        with contextlib.suppress(ValidationError):
            persisted = json_object(
                FailurePayload.model_validate(recorded_failure).model_dump(
                    mode="json", exclude_none=True
                )
            )
    if persisted is not None and observation.cleanup_recovery_required:
        return Diagnosis(persisted, persisted, persisted["code"] == "cleanup_uncertain")
    if observation.cleanup_recovery_required and terminal.get("returncode") == 0:
        tracking_cleanup = failure_payload(
            "cleanup_uncertain",
            "cleanup",
            "The run succeeded and its results are unaffected, but its MLflow worker may still be "
            f"running. {stop_for_recovery(handle.run_id)}",
        )
        return Diagnosis(tracking_cleanup, persisted, True)
    recorded = persisted
    if persisted is not None and persisted["code"] == "cleanup_uncertain":
        # The recorded step was recover-run, and cleanup recovery is no longer required, so a new
        # run is the only way on.
        persisted = {
            **persisted,
            "remediation": _CLEANUP_SETTLED_REMEDIATION,
            "retryable": True,
        }
    runner_ended_with_boot = (
        observation.terminal_status is None
        and handle.launch_state == "spawned"
        and view.visibility == "gone"
    )
    runner_exited = terminal.get("error_class") == "RunnerExitedWithoutStatus" or (
        observation.terminal_status is None
        and handle.launch_state == "spawned"
        and not observation.runner_awaiting_terminal_status
    )
    # The trials it finished are in the shared study; only its own result snapshot is missing.
    unrecorded = (
        f"Run {handle.run_id} ended before it recorded its results. The next launch keeps "
        "finished trials and waits for trainers that still have a live supervisor and can give "
        "it a usable result."
    )
    if runner_exited or runner_ended_with_boot:
        # An earlier host boot took its processes with it, so nothing is left to recover.
        recovery_required = observation.recovery_required and not runner_ended_with_boot
        runner_failure = failure_payload(
            "cleanup_uncertain" if observation.recovery_required else "result_snapshot_unavailable",
            "cleanup",
            "The runner ended without recording how; its trial processes may still be running, and "
            "recovery stops them. Waiting for a trainer to finish can keep its result. "
            f"{stop_for_recovery(handle.run_id)}"
            if recovery_required
            else unrecorded,
            retryable=not recovery_required,
        )
        return Diagnosis(runner_failure, recorded, observation.recovery_required)
    if force_snapshot_unavailable or (
        observation.state != "running" and parse_result_snapshot(terminal) is None
    ):
        snapshot_unavailable = failure_payload(
            "result_snapshot_unavailable",
            "cleanup",
            _with_log(unrecorded, handle.run_id),
            retryable=True,
        )
        return Diagnosis(_with_cause(snapshot_unavailable, persisted), recorded, False)
    # Other recorded diagnoses survive user recovery; recovery_required says whether
    # recovery is still needed.
    return Diagnosis(persisted, recorded, False)
