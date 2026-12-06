"""The path-free ``failure`` payload a run records and a run read reports."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, ValidationError

from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    ArtifactRootConflictError,
    ExperimentLockBusyError,
    LaunchEnvironmentError,
    PhaseTimeoutError,
    PublicationAccessError,
    PublicationIntegrityError,
    PublishedStudyMissingError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
    TrialTargetRefusedError,
)
from phasesweep.engine.selection import (
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.errors import (
    OPERATOR_STEPS,
    GpuConfigurationError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
)
from phasesweep.mcp.errors import (
    NEW_RUN_RESUMES,
    PUBLICATION_STEPS,
    recover_run_step,
    run_log_reference,
)
from phasesweep.mcp.runs import RunHandle, RunnerView, RunObservation, RunStore
from phasesweep.mcp.snapshots import McpPublicationState, parse_result_snapshot
from phasesweep.runtime.files import UnsafeLockPathError, UnsafePrivatePathError
from phasesweep.runtime.json import JsonObject, json_object
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from phasesweep.tracking.session import SYNC_TRACKING_STEP

FailureCode: TypeAlias = Literal[
    "fingerprint_mismatch",
    "artifact_root_conflict",
    "study_schema_mismatch",
    "storage_unavailable",
    "tracking_unavailable",
    "published_study_missing",
    "trial_target_refused",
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
    "internal_error",
]

FailureStage: TypeAlias = Literal["preflight", "execution", "cleanup"]
FailureActor: TypeAlias = Literal["agent", "operator"]


class FailureCausePayload(BaseModel):
    """Safe secondary cause retained beneath an actionable terminal failure."""

    model_config = ConfigDict(extra="forbid")

    code: FailureCode
    stage: FailureStage
    retryable: bool
    actor: FailureActor
    remediation: str


class FailurePayload(FailureCausePayload):
    """Path-free terminal failure category and recovery policy."""

    cause: FailureCausePayload | None = None


def failure_payload(
    code: FailureCode, stage: FailureStage, remediation: str, *, agent_retries: bool = False
) -> JsonObject:
    """Build one failure: the agent's to retry, or else the operator's to clear.

    :param FailureCode code: Failure category.
    :param FailureStage stage: Stage the failure is reported at.
    :param str remediation: The step, as the agent reads or relays it.
    :param bool agent_retries: The agent retries; otherwise only the operator can clear it.
    :return JsonObject: The failure, with no cause.
    """
    return {
        "code": code,
        "stage": stage,
        "retryable": agent_retries,
        "actor": "agent" if agent_retries else "operator",
        "remediation": remediation,
    }


def _operator_remediation(steps: Sequence[OperatorAction], *, run_id: str, before: str = "") -> str:
    """Compose operator steps for one run into one remediation, in the order they happen.

    :param Sequence[OperatorAction] steps: Non-empty operator steps, none of them ``RETRY``.
    :param str run_id: Run whose recover-run step and log the steps name.
    :param str before: Clause naming what every step must precede, if any.
    :return str: The remediation, pointing at the run's log when a step needs its details.
    """
    phrases = [
        recover_run_step(run_id)
        if step is OperatorAction.RUN_RECOVER_RUN
        else f"inspect {run_log_reference(run_id)}"
        if step is OperatorAction.INSPECT_LOGS
        else OPERATOR_STEPS[step]
        for step in steps
    ]
    joined = phrases[0]
    if len(phrases) > 1:
        joined = f"{', and '.join(phrases[:-1])}, then {phrases[-1]}"
    remediation = f"Ask the operator to {joined}{before}."
    if not {OperatorAction.RUN_RECOVER_RUN, OperatorAction.INSPECT_LOGS}.issuperset(steps):
        remediation = f"{remediation} Details: {run_log_reference(run_id)}."
    return remediation


def cleanup_uncertain_payload(actions: Sequence[OperatorAction], *, run_id: str) -> JsonObject:
    """Build a cleanup-uncertain failure: the routed repairs, then recover-run.

    :param Sequence[OperatorAction] actions: Steps the cleanup routes, in order.
    :param str run_id: Run whose cleanup is uncertain.
    :return JsonObject: The ``"cleanup_uncertain"`` failure.
    """
    last = OperatorAction.RUN_RECOVER_RUN
    repairs = dict.fromkeys(a for a in actions if a not in (OperatorAction.RETRY, last))
    return failure_payload(
        "cleanup_uncertain",
        "cleanup",
        _operator_remediation([*repairs, last], run_id=run_id, before=" before another launch"),
    )


# First matching exception type determines the durable failure code.
_FAILURE_CODES: tuple[tuple[type[PhaseSweepError], FailureCode], ...] = (
    (PhaseTimeoutError, "timeout"),
    (ProcessCleanupUncertainError, "cleanup_uncertain"),
    (ExperimentLockBusyError, "experiment_busy"),
    (ArtifactRootConflictError, "artifact_root_conflict"),
    (StudyFingerprintMismatchError, "fingerprint_mismatch"),
    (StudySchemaMismatchError, "study_schema_mismatch"),
    (PublishedStudyMissingError, "published_study_missing"),
    (StudyStorageUnavailableError, "storage_unavailable"),
    (UnsafeLockPathError, "storage_unavailable"),
    (UnsafePrivatePathError, "storage_unavailable"),
    (PublicationIntegrityError, "publication_corrupt"),
    (PublicationAccessError, "publication_unreadable"),
    (TrackingTargetUnavailableError, "tracking_unavailable"),
    (ActiveAttemptPersistenceError, "storage_unavailable"),
    (TrialTargetRefusedError, "trial_target_refused"),
    (PhaseAbortRefusedError, "trial_target_refused"),
    (LaunchEnvironmentError, "launch_environment_invalid"),
    (GpuConfigurationError, "launch_environment_invalid"),
    (PhaseTrialsFailedError, "trials_failed"),
    (PhaseTrialsInfeasibleError, "trials_infeasible"),
    (ReplayWithoutFeasibleTrialError, "replay_without_feasible_trial"),
)


def _error_failure(error: BaseException, *, run_id: str, stage: str | None) -> JsonObject:
    """Map one exception to its failure, worded only from its code and routed action.

    The exception's message and remediation can name host paths, so neither is forwarded: the
    agent reads the fixed step of the error's action and the run's log reference, and the
    operator reads the detail in that log.

    :param BaseException error: Exception whose type selects the code.
    :param str run_id: Run whose log and recover-run step the remediation names.
    :param str | None stage: Stage the error occurred at; any other value reports ``execution``.
    :return JsonObject: The failure, ``internal_error`` for an unrecognized exception.
    """
    failure_stage: FailureStage = (
        "preflight" if stage == "preflight" else "cleanup" if stage == "cleanup" else "execution"
    )
    if not isinstance(error, PhaseSweepError):
        if isinstance(error, PhaseSweepShutdown):
            return failure_payload(
                "cancelled",
                failure_stage,
                f"The run was cancelled; {NEW_RUN_RESUMES}.",
                agent_retries=True,
            )
        if isinstance(error, TimeoutError):
            return failure_payload(
                "timeout",
                failure_stage,
                "Ask the operator to review the configured wallclock budget before retrying.",
            )
        return failure_payload(
            "internal_error",
            failure_stage,
            _operator_remediation([OperatorAction.INSPECT_LOGS], run_id=run_id),
        )
    code: FailureCode = next(
        (code for error_type, code in _FAILURE_CODES if isinstance(error, error_type)),
        "internal_error",
    )
    if code == "cleanup_uncertain":
        return cleanup_uncertain_payload([error.action], run_id=run_id)
    if error.action is OperatorAction.RETRY:
        # A tracker outage keeps the finished training, which tells the agent a retry is cheap.
        step = (
            "Launch again once the tracker answers; finished training is kept."
            if code == "tracking_unavailable"
            else f"{OPERATOR_STEPS[OperatorAction.RETRY].capitalize()}."
        )
        failure = failure_payload(code, failure_stage, step, agent_retries=True)
    else:
        failure = failure_payload(
            code, failure_stage, _operator_remediation([error.action], run_id=run_id)
        )
    if code == "experiment_busy":
        failure["remediation"] = f"{failure['remediation']} MCP cannot cancel a CLI operation."
    return failure


def terminal_failure_payload(
    error: BaseException,
    *,
    run_id: str,
    stage: str | None,
    cleanup_confirmed: bool,
    cleanup_error: BaseException | None = None,
) -> dict[str, object]:
    """Classify a run's terminal error; unconfirmed cleanup outranks it and keeps it as the cause.

    :param BaseException error: Primary terminal error.
    :param str run_id: Run the failure is recorded for.
    :param str | None stage: Stage at which the primary error occurred.
    :param bool cleanup_confirmed: Whether child-process cleanup was confirmed.
    :param BaseException | None cleanup_error: The engine's recorded cleanup failure.
    :return dict[str, object]: Validated, path-free failure payload.
    """
    if cleanup_confirmed:
        payload = _error_failure(error, run_id=run_id, stage=stage)
    elif isinstance(error, ProcessCleanupUncertainError):
        payload = cleanup_uncertain_payload([error.action], run_id=run_id)
        if isinstance(error.__cause__, StudyStorageUnavailableError):
            payload["cause"] = _error_failure(error.__cause__, run_id=run_id, stage=stage)
    else:
        # A storage primary adds the ledger that recover-run must read first.
        steps = (
            [OperatorAction.RESTORE_LEDGER]
            if isinstance(error, StudyStorageUnavailableError)
            else []
        )
        steps.append(
            cleanup_error.action
            if isinstance(cleanup_error, ProcessCleanupUncertainError)
            else ProcessCleanupUncertainError.default_action
        )
        payload = cleanup_uncertain_payload(steps, run_id=run_id)
        payload["cause"] = _error_failure(error, run_id=run_id, stage=stage)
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
    "Operator recovery settled this run's process cleanup. The run ended without completing; "
    f"{NEW_RUN_RESUMES}."
)


def stop_for_recovery(run_id: str, *, outside_sandbox: bool = False) -> str:
    """Tell the agent to stop and relay the operator's recover-run step for one run.

    :param str run_id: Run the operator recovers.
    :param bool outside_sandbox: The runner is in another PID namespace.
    :return str: One sentence.
    """
    step = recover_run_step(run_id, outside_sandbox=outside_sandbox)
    return f"Stop monitoring and ask the operator to {step}."


# A run's claim refuses either verdict, so the step precedes the next launch's preflight.
_PUBLICATION_FAILURES: dict[str, JsonObject] = {
    "failed": failure_payload(
        "publication_corrupt",
        "preflight",
        "The experiment's last published result no longer validates. Ask the operator to "
        f"{PUBLICATION_STEPS['failed']}.",
    ),
    "permission_denied": failure_payload(
        "publication_unreadable",
        "preflight",
        "This server cannot read the experiment's published result (not necessarily "
        f"corrupt). Ask the operator to {PUBLICATION_STEPS['permission_denied']}.",
    ),
}


def response_failure(
    runs: RunStore,
    handle: RunHandle,
    *,
    view: RunnerView,
    observation: RunObservation | None = None,
    force_snapshot_unavailable: bool = False,
    publication_integrity: McpPublicationState | None = None,
) -> JsonObject | None:
    """Return the failure a run read reports, naming recover-run whenever recovery is required.

    A stopped run with no failure of its own reports a ``failed`` or ``permission_denied``
    publication instead.

    :param RunStore runs: Store holding the run's durable state.
    :param RunHandle handle: Run being read.
    :param RunnerView view: The read's derivation of the runner.
    :param RunObservation | None observation: The read's observation, or ``None`` to observe here.
    :param bool force_snapshot_unavailable: The response reports the terminal snapshot unavailable.
    :param McpPublicationState | None publication_integrity: The response's publication verdict,
        or ``None`` when it reports none.
    :return JsonObject | None: The failure, or ``None`` when the run has none.
    """
    if observation is None:
        observation = runs.observe(handle, view=view)
    diagnosis = diagnose(
        runs,
        handle,
        view=view,
        observation=observation,
        force_snapshot_unavailable=force_snapshot_unavailable,
    )
    if observation.recovery_required and not diagnosis.names_recover_run:
        if handle.launch_state == "launching" and observation.terminal_status is None:
            return failure_payload(
                "cleanup_uncertain",
                "cleanup",
                "The server saved this run's launch but never recorded whether its runner "
                f"started. {stop_for_recovery(handle.run_id)}",
            )
        if observation.snapshot_recovery_required and not observation.cleanup_recovery_required:
            snapshot_unfinished = failure_payload(
                "result_snapshot_unavailable",
                "cleanup",
                "The runner stopped before it finished recording this run's result snapshot. "
                f"{stop_for_recovery(handle.run_id)}",
            )
            return _with_cause(snapshot_unfinished, diagnosis.recorded)
        return _with_cause(cleanup_uncertain_payload([], run_id=handle.run_id), diagnosis.recorded)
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
        the reported failure asks the operator for ``recover-run``.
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
        # The worker may have handled an earlier generation's records, so the sync is unscoped.
        tracking_cleanup = failure_payload(
            "cleanup_uncertain",
            "cleanup",
            "The run succeeded and its results are unaffected, but cleanup of its MLflow "
            "tracking worker is unconfirmed. Stop monitoring and ask the operator to run "
            f"{SYNC_TRACKING_STEP} (the config this run launched with), then "
            f"{recover_run_step(handle.run_id)}.",
        )
        return Diagnosis(tracking_cleanup, persisted, True)
    recorded = persisted
    if persisted is not None and persisted["code"] == "cleanup_uncertain":
        # The recorded step was recover-run, and cleanup recovery is no longer required.
        persisted = {**persisted, "remediation": _CLEANUP_SETTLED_REMEDIATION}
    runner_ended_with_boot = (
        observation.terminal_status is None
        and handle.launch_state == "spawned"
        and view.visibility == "gone"
    )
    runner_exited = terminal.get("error_class") == "RunnerExitedWithoutStatus" or (
        observation.terminal_status is None
        and handle.launch_state == "spawned"
        and observation.recovery_required
        and not observation.runner_heartbeat_stale
        and not runs.runner_may_be_alive(handle, view=view)
    )
    if runner_exited or runner_ended_with_boot or observation.runner_heartbeat_stale:
        recovery_required = observation.recovery_required or observation.runner_heartbeat_stale
        if runner_ended_with_boot:
            remedy = (
                "The runner ended with an earlier host boot, so no recover-run step is needed. "
                f"This run recorded no results; {NEW_RUN_RESUMES}."
            )
        elif observation.runner_heartbeat_stale:
            remedy = (
                "The runner is in another PID namespace and its heartbeat is stale; it may "
                f"have stopped. {stop_for_recovery(handle.run_id, outside_sandbox=True)}"
            )
        else:
            remedy = (
                "The runner exited without writing a final status; its trial processes may "
                f"still be alive. {stop_for_recovery(handle.run_id)}"
                if recovery_required
                else "The runner exited without writing a final status, and operator recovery "
                f"settled its process cleanup. This run recorded no results; {NEW_RUN_RESUMES}."
            )
        runner_failure = failure_payload(
            "cleanup_uncertain" if recovery_required else "result_snapshot_unavailable",
            "cleanup",
            remedy,
        )
        return Diagnosis(runner_failure, recorded, recovery_required)
    if force_snapshot_unavailable or (
        observation.state != "running" and parse_result_snapshot(terminal) is None
    ):
        snapshot_unavailable = failure_payload(
            "result_snapshot_unavailable",
            "cleanup",
            "This run's results are unavailable. "
            + _operator_remediation([OperatorAction.INSPECT_LOGS], run_id=handle.run_id),
        )
        return Diagnosis(_with_cause(snapshot_unavailable, persisted), recorded, False)
    # Other recorded diagnoses survive operator recovery; recovery_required says whether
    # recovery is still needed.
    return Diagnosis(persisted, recorded, False)
