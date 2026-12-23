"""The path-free ``failure`` payload a run records and a run read reports."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    ArtifactRootConflictError,
    ConcurrentSweepError,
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
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
    WinnerIntegrityError,
)
from phasesweep.errors import (
    FRESH_FORMAT_STUDY,
    FRESH_STUDY,
    OPERATOR_STEPS,
    UNSET_CUDA_VISIBILITY_STEP,
    AmbientCudaVisibilityError,
    ForeignPidNamespaceError,
    GpuConfigurationError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
    grown_grid_step,
    new_configuration_step,
)
from phasesweep.mcp.errors import (
    EXPERIMENT_LOCK_HELD,
    NEW_RUN_RESUMES,
    PUBLICATION_STEPS,
    recover_run_step,
    run_log_reference,
    sweeps_running_text,
)
from phasesweep.mcp.runs import DamagedStateError, RunHandle, RunnerView, RunObservation, RunStore
from phasesweep.mcp.snapshots import McpPublicationState, parse_result_snapshot
from phasesweep.runtime.files import UnsafeLockPathError
from phasesweep.runtime.json import JsonObject, json_object
from phasesweep.runtime.remote_worker import WORKER_CACHE_STEP, WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown, signal_name
from phasesweep.runtime.terminal import command_line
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
    "resume_refused",
    "winner_unusable",
    "trial_evidence_missing",
    "run_stopped",
    "internal_error",
]

FailureStage: TypeAlias = Literal["preflight", "execution", "cleanup"]
#: Where a sweep no MCP run describes stands: running, published, or stopped by a shutdown
#: signal, by a recorded error, or with no outcome recorded.
OutsideSweepOutcome: TypeAlias = Literal["running", "published", "signal", "error", "no_outcome"]
FailureActor: TypeAlias = Literal["agent", "operator"]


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
    actor: FailureActor = Field(
        description=(
            "Who takes the remediation's first step: agent for the agent's own next call, "
            "operator for a step the agent relays and waits for before launching again."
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
    agent_retries: bool = False,
    agent_acts: bool = False,
) -> JsonObject:
    """Build one failure: the agent's to retry or to answer with a changed call, else the operator's.

    :param FailureCode code: Failure category.
    :param FailureStage stage: Stage the failure is reported at.
    :param str remediation: The step, as the agent reads or relays it.
    :param bool agent_retries: The same launch, repeated unchanged, can succeed.
    :param bool agent_acts: The agent's own changed call, which the remediation names, is the
        way out; otherwise, unless the agent retries, only the operator can clear it.
    :return JsonObject: The failure, with no cause.
    """
    return {
        "code": code,
        "stage": stage,
        "retryable": agent_retries,
        "actor": "agent" if agent_retries or agent_acts else "operator",
        "remediation": remediation,
    }


def _cleanup_remediation(
    repairs: Sequence[OperatorAction],
    *,
    run_id: str,
    cleanup_error: BaseException | None = None,
) -> str:
    """Compose the repairs a cleanup routes, then recover-run, in the order they happen.

    :param Sequence[OperatorAction] repairs: Steps that precede the cleanup failure's own, in order.
    :param str run_id: Run whose recover-run step and log the steps name.
    :param BaseException | None cleanup_error: The cleanup failure, whose action follows the
        repairs; one in another PID namespace is provable only from a host shell, which the
        recover-run step names in place of its environment action.
    :return str: The remediation, pointing at the run's log when a repair needs its details.
    """
    last = OperatorAction.RUN_RECOVER_RUN
    actions = [*repairs]
    # A foreign namespace's FIX_CONFIG means the shell recovery runs from, which the recover-run
    # step names; any other action, such as reading the log that lists the refusals collected
    # beside it, still comes first.
    if isinstance(cleanup_error, ProcessCleanupUncertainError) and not (
        isinstance(cleanup_error, ForeignPidNamespaceError)
        and cleanup_error.action is OperatorAction.FIX_CONFIG
    ):
        actions.append(cleanup_error.action)
    skipped = (OperatorAction.RETRY, last)
    steps = [*dict.fromkeys(a for a in actions if a not in skipped), last]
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
    remediation = f"Ask the operator to {joined} before another launch."
    if not {OperatorAction.RUN_RECOVER_RUN, OperatorAction.INSPECT_LOGS}.issuperset(steps):
        remediation = f"{remediation} Details: {run_log_reference(run_id)}."
    return remediation


def cleanup_uncertain_payload(
    repairs: Sequence[OperatorAction],
    *,
    run_id: str,
    cleanup_error: BaseException | None = None,
) -> JsonObject:
    """Build a cleanup-uncertain failure: the routed repairs, then recover-run.

    :param Sequence[OperatorAction] repairs: Steps that precede the cleanup failure's own, in order.
    :param str run_id: Run whose cleanup is uncertain.
    :param BaseException | None cleanup_error: The cleanup failure, if one was recorded.
    :return JsonObject: The ``"cleanup_uncertain"`` failure.
    """
    return failure_payload(
        "cleanup_uncertain",
        "cleanup",
        _cleanup_remediation(repairs, run_id=run_id, cleanup_error=cleanup_error),
    )


# The wording below names each failure's ways out from its type, action and typed attributes
# alone: an exception's message and remediation can name host paths or sampled values, so
# neither is forwarded, and the operator reads the detail in the run's log.
Wording: TypeAlias = Callable[[PhaseSweepError, str], str]


def _relaunch(step: str) -> str:
    """Put the operator's step before the agent's launch that follows it.

    :param str step: What the operator changes, after "Ask the operator to".
    :return str: One sentence.
    """
    return f"Ask the operator to {step}, then launch again."


#: The way out of a lock directory a launch cannot use, which a run's preflight failure and a
#: launch refused before its spawn both give.
LOCK_DIR_UNUSABLE = "The host's PhaseSweep lock directory is missing or not writable. " + _relaunch(
    OPERATOR_STEPS[OperatorAction.PROVISION_LOCK_DIR]
)
#: The way out of an experiment lock file, beside the artifact tree or journal it guards, that a
#: launch's probe cannot read.
EXPERIMENT_LOCK_UNREADABLE = "This server cannot read the experiment's lock file. " + _relaunch(
    "restore this server's access to the experiment's `workdir` and `storage` journal"
)
#: The way out of an artifact root or journal directory a launch could not create its locks in.
EXPERIMENT_TREE_UNWRITABLE = (
    "This server cannot write under the experiment's `workdir` or beside its `storage` journal. "
    + _relaunch("restore this server's write access to both")
)
#: The way out of a configured path a launch cannot reach
#: (:func:`phasesweep.engine.locking.unreachable_launch_path`), as on a drive that is not mounted.
EXPERIMENT_PATH_UNREACHABLE = (
    "The experiment's `workdir` or `storage` journal cannot be reached: a link on its path "
    "dangles, or the journal of a sweep that ran is missing. " + _relaunch("mount or restore it")
)


def _logged(run_id: str) -> str:
    """Point at the run's log for the detail a step leaves to the operator.

    :param str run_id: Run whose log is named.
    :return str: A parenthesis.
    """
    return f"({run_log_reference(run_id)} has the details)"


def _phase_key(phase: str | None, key: str) -> str:
    """Name a phase's config key, or the key alone when the phase is unknown.

    :param str | None phase: The phase, if the error records it.
    :param str key: The key under ``phases[<name>]``.
    :return str: Such as ``phases[lr].n_trials`` in backticks.
    """
    return f"`phases[{phase}].{key}`" if phase else f"the phase's `{key}`"


def _phase_named(phase: str | None) -> str:
    """Name a phase, or say "a phase" when the error does not record which.

    :param str | None phase: The phase, if known.
    :return str: Such as ``phase `lr```.
    """
    return f"phase `{phase}`" if phase else "a phase"


def _cleanup_wording(error: PhaseSweepError, run_id: str) -> str:
    """Route the error's repair, then recover-run, from wherever the processes can be proven gone.

    :param PhaseSweepError error: The cleanup failure.
    :param str run_id: Run whose recover-run step and log the steps name.
    :return str: The remediation.
    """
    return _cleanup_remediation([], run_id=run_id, cleanup_error=error)


def _timeout_wording(error: BaseException, _run_id: str) -> str:
    """Name the operator's larger budget, or a partial phase where that selects a winner.

    :param BaseException error: The timeout; a :class:`PhaseTimeoutError` names its budget key
        and whether ``allow_incomplete_on_timeout`` would select from its finished trials.
    :param str _run_id: Unused; the wording names no run.
    :return str: The remediation.
    """
    key = error.budget_key if isinstance(error, PhaseTimeoutError) else None
    budget = f"`{key}`" if key else "`timeout_seconds_per_phase` or `timeout_seconds_per_run`"
    # Every other deadline stops the phase before or outside the point the opt-in decides at.
    partial = (
        ", or set the phase's `allow_incomplete_on_timeout: true` to select from the trials "
        "that finished"
        if isinstance(error, PhaseTimeoutError) and error.partial_selection
        else ""
    )
    return "The wallclock budget ran out; finished trials are kept. " + _relaunch(
        f"raise {budget}{partial}"
    )


def _sweeps_running_wording(error: PhaseSweepError, _run_id: str) -> str:
    """Name the sweeps the run would have competed with and the two ways out.

    :param PhaseSweepError error: The guard's refusal, which names the running experiments.
    :param str _run_id: Unused.
    :return str: The remediation.
    """
    experiments = error.experiments if isinstance(error, ConcurrentSweepError) else ()
    return sweeps_running_text([(None, name) for name in experiments])


def _busy_wording(_error: PhaseSweepError, _run_id: str) -> str:
    """Name the lock holder's end as the way out of a busy experiment.

    :param PhaseSweepError _error: Unused; every busy lock has one way out.
    :param str _run_id: Unused.
    :return str: The remediation.
    """
    return EXPERIMENT_LOCK_HELD


def copy_wording(error: ArtifactRootConflictError) -> str | None:
    """Tell the agent, with no path, that the entry's tree is a copy of a standing project.

    A run's failure and a launch refused before its spawn both give it.

    :param ArtifactRootConflictError error: The conflict, marked where it is raised when it
        refuses a copy.
    :return str | None: The way out, or ``None`` for a conflict that is not a copy's.
    """
    if error.copy_shares == "trainers":
        return (
            "A sweep, or a trainer it started, is running in the tree this experiment's artifact "
            f"tree was copied from. Launch again once they stop, or ask the operator to "
            f"{FRESH_STUDY}."
        )
    if error.copy_shares == "lock":
        return (
            "This copy shares the original project's experiment lock. Continue through the "
            "original project's catalog entry, or ask the operator to copy the whole idle "
            "project without hard links and launch through that copy's entry."
        )
    if error.copy_shares is None:
        return None
    # The copy's catalog entry names a copy; the original's own entry runs that sweep.
    why = (
        "its studies are in that project's journal"
        if error.copy_shares == "journal"
        else "its MLflow records name that project's runs"
    )
    return (
        "This experiment's artifact tree is a copy of a project that still stands, and "
        f"{why}. Continue that sweep through the catalog entry of that project, or ask the "
        f"operator to {FRESH_STUDY}, then launch again."
    )


def _artifact_root_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name the repair for an unreadable, concurrently modified, unsupported or differently owned tree, or a copy of a project that still stands.

    :param PhaseSweepError error: The conflict whose action identifies the repair.
    :param str run_id: Run whose log names the tree's files.
    :return str: The remediation.
    """
    copied = copy_wording(error) if isinstance(error, ArtifactRootConflictError) else None
    if copied is not None:
        return copied
    if error.action is OperatorAction.RESTORE_TREE:
        return "The experiment's artifact tree cannot be read or bound. " + _relaunch(
            f"restore its files and permissions {_logged(run_id)}"
        )
    if error.action is OperatorAction.INSPECT_LOGS:
        return "Another process changed the experiment's artifact tree during this launch. " + (
            _relaunch("stop whatever else writes to the experiment's `workdir`")
        )
    if error.action is OperatorAction.FRESH_NAMESPACE:
        return "The artifact tree or ledger holds unsupported study state. " + _relaunch(
            FRESH_FORMAT_STUDY
        )
    return (
        "The experiment's artifact tree or ledger was created under another `experiment`, "
        "`storage` or `workdir`. "
        + _relaunch("restore those values, or set a new `experiment` name to start a fresh study")
    )


def _fingerprint_wording(error: PhaseSweepError, run_id: str) -> str:
    """Offer restoring the changed config, renaming the phase or a fresh study.

    :param PhaseSweepError error: The mismatch.
    :param str run_id: Run whose log lists what changed.
    :return str: The remediation.
    """
    return "A phase's recorded study was produced under another config or trainer environment. " + (
        _relaunch(
            f"restore what changed {_logged(run_id)}, give the phase a new `name` so it runs "
            "again from scratch, or set a new `experiment` name"
        )
    )


def _resume_wording(error: PhaseSweepError, _run_id: str) -> str:
    """Name the launch that runs a skipped phase whose winner cannot be reused.

    :param PhaseSweepError error: A missing winner, or one selected under bounds, a
        ``repeats.reduce`` or reading settings the config has since changed.
    :param str _run_id: Unused.
    :return str: The remediation.
    """
    why = (
        f"was selected under {error.selected_under}"
        if isinstance(error, ResumeSelectionChangedError)
        else "has no published winner"
    )
    return (
        f"A phase this launch skipped {why}. Launch again without from_phase, or with the "
        "from_phase a refused launch names, so that phase runs or reselects first."
    )


def _schema_wording(_error: PhaseSweepError, _run_id: str) -> str:
    """Offer restoring the recorded goal or ledger, or a fresh study.

    :param PhaseSweepError _error: Unused; every schema mismatch has these ways out.
    :param str _run_id: Unused.
    :return str: The remediation.
    """
    return (
        "The recorded study holds a record this config cannot use: another PhaseSweep format, "
        "another `metric.goal`, or a damaged entry. "
        + _relaunch(f"restore `metric.goal` or the ledger, or {FRESH_FORMAT_STUDY}")
    )


def _published_study_wording(_error: PhaseSweepError, _run_id: str) -> str:
    """Offer restoring the ledger or a fresh study for a published trial gone from its study.

    :param PhaseSweepError _error: Unused.
    :param str _run_id: Unused.
    :return str: The remediation.
    """
    return "A published winner's trial is missing from its study ledger. " + _relaunch(
        "restore the ledger `storage` names from a backup, or set a new `experiment` name to "
        "start a fresh study"
    )


def _storage_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name the store each storage failure needs back: ledger, lock directory or state directory.

    :param PhaseSweepError error: The storage failure; its type and action tell them apart.
    :param str run_id: Run whose log names the damaged path.
    :return str: The remediation.
    """
    if isinstance(error, StudyStorageUnavailableError) and error.action is OperatorAction.RETRY:
        return "The study ledger was busy or replaced while this run opened it. Launch again."
    if isinstance(error, UnsafeLockPathError):
        return LOCK_DIR_UNUSABLE
    if isinstance(error, DamagedStateError):
        return "The MCP state directory is missing a part or its format marker is unreadable. " + (
            _relaunch(f"restore the state directory {_logged(run_id)}")
        )
    if isinstance(error, ActiveAttemptPersistenceError):
        return "No trainer started: an attempt record could not be written. " + _relaunch(
            "free space or fix permissions under the experiment's `workdir`"
        )
    return "The study ledger could not be read or written; its finished trials stay in it. " + (
        _relaunch("restore the ledger `storage` names and this host's access to it")
    )


def _publication_wording(state: Literal["failed", "permission_denied"]) -> str:
    """Word an unusable publication, which blocks every launch of the experiment.

    :param Literal["failed", "permission_denied"] state: The publication verdict.
    :return str: The remediation.
    """
    if state == "failed":
        return (
            "The experiment's published result no longer validates, so every launch fails before its first trial. "
            + _relaunch(
                f"{PUBLICATION_STEPS['failed']}, or set a new `experiment` name to start a fresh study"
            )
        )
    return (
        "This server cannot read the experiment's published result (not necessarily corrupt), "
        "so every launch fails before its first trial. "
        + _relaunch(PUBLICATION_STEPS["permission_denied"])
    )


def _commit_wording(_error: PhaseSweepError, run_id: str) -> str:
    """Offer a new launch for a generation that failed validation before it was published.

    :param PhaseSweepError _error: Unused.
    :param str run_id: Run whose log holds the validation failure.
    :return str: The remediation.
    """
    return (
        "This run's result failed validation before publication, so the earlier published "
        "result stands. Launch again, which keeps finished trials; if it fails the same way, "
        f"ask the operator to inspect {run_log_reference(run_id)}."
    )


def _skipped_phase(_error: PhaseSweepError) -> bool:
    """Say that a refusal concerns a phase the launch's own ``from_phase`` skipped.

    :param PhaseSweepError _error: Unused; every such refusal is answered by the next launch.
    :return bool: Always true.
    """
    return True


def _partial_skipped_winner(error: PhaseSweepError) -> bool:
    """Say whether a winner failure is a skipped phase's partial winner, not an unreadable record.

    :param PhaseSweepError error: The winner failure; its only ``FIX_CONFIG`` raise is the
        partial winner of a phase ``from_phase`` skipped.
    :return bool: Whether the next launch's ``from_phase`` is the way out.
    """
    return error.action is OperatorAction.FIX_CONFIG


def _winner_wording(error: PhaseSweepError, run_id: str) -> str:
    """Separate a partial winner a resume cannot reuse from an unreadable winner record.

    :param PhaseSweepError error: The winner failure.
    :param str run_id: Run whose log names the unreadable record.
    :return str: The remediation.
    """
    if _partial_skipped_winner(error):
        return (
            "A skipped phase's winner came from a phase its timeout left partial. Launch again "
            "with from_phase at that phase to finish its interrupted trials, or ask the operator "
            "to set its `allow_incomplete_on_timeout: true`."
        )
    return "A saved winner or generation record this run needs is unreadable or malformed. " + (
        _relaunch(f"restore it {_logged(run_id)}, or set a new `experiment` name")
    )


def _evidence_wording(error: PhaseSweepError, run_id: str) -> str:
    """Offer restoring a trial's evidence, retraining its phase, or a fresh study.

    :param PhaseSweepError error: The refusal; ``FRESH_NAMESPACE`` marks a record that intact
        files cannot clear, written in another format or naming another extractor.
    :param str run_id: Run whose log names the trial.
    :return str: The remediation.
    """
    if error.action is OperatorAction.FRESH_NAMESPACE:
        if isinstance(error, TrialEvidenceMissingError) and error.other_format:
            return "A recorded trial's evidence is in another PhaseSweep record format. " + (
                _relaunch(FRESH_FORMAT_STUDY)
            )
        # A changed extractor addresses another study, so no config edit restores this one's.
        return (
            "A recorded trial's evidence names a metric extractor other than the one its study "
            "reads with. "
            + _relaunch(
                "give its phase a new `name` so it retrains, or set a new `experiment` name"
            )
        )
    return (
        "A recorded trial's evidence (its files, provenance or trainer input) is missing or changed. "
        + (
            _relaunch(
                f"restore the trial's directory {_logged(run_id)}, give its phase a new `name` so "
                "it retrains, or set a new `experiment` name"
            )
        )
    )


def _tracking_wording(error: PhaseSweepError, run_id: str) -> str:
    """Separate a tracker that could not serve finished training, which a later launch can outlast, from a refused target.

    :param PhaseSweepError error: The tracking failure; ``RETRY`` marks a tracker that was silent or serves a store without a run the experiment recorded.
    :param str run_id: Run whose log names the refusal.
    :return str: The remediation.
    """
    if error.action is OperatorAction.RETRY:
        return (
            "The experiment tracker gave no usable answer about finished training, which is kept. "
            "Launch again once it answers, or ask the operator to start it, fix its credentials "
            "or `mlflow.tracking_uri`, or serve the store that holds this experiment's runs "
            f"{_logged(run_id)}."
        )
    # The tracker answered, so it is reachable: the MLflow experiment the block names is missing
    # or deleted, or the block reaches another server or experiment than the one holding this
    # experiment's runs. Runs gone for good need no new `experiment` name, which would retrain
    # every finished trial: the operator's `sync-tracking --new-store` gives their store up.
    return (
        "The experiment tracker refused this experiment's target. Ask the operator to create or "
        f"restore the MLflow experiment the `mlflow` block names, or point that block back at "
        f"the server and experiment that hold this experiment's earlier runs {_logged(run_id)}. "
        "If those runs are gone for good, ask the operator to run `phasesweep sync-tracking` "
        "with `--new-store` on this experiment's config, so new runs go to the store served now "
        "and finished trials keep their results. Then launch again."
    )


def _worker_cache_wording(_error: PhaseSweepError, run_id: str) -> str:
    """Point the operator at the unsent request's directory and its shared repair step.

    :param PhaseSweepError _error: Unused; cache preparation has one repair step.
    :param str run_id: Run whose log names the directory and OS error.
    :return str: Path-free remediation.
    """
    return (
        f"The tracker request was not sent; the worker cache directory is named {_logged(run_id)}. "
        f"{WORKER_CACHE_STEP} Launch again after the operator fixes it."
    )


def _cleanup_abort_wording(error: PhaseSweepError, effect: str) -> str | None:
    """Word a phase abort for unconfirmed trial cleanup: recover-run while it awaits one, then a raised target.

    Such an abort tripped no failure streak, and once recover-run confirms the cleanup only an
    ``n_trials`` above the target the phase aborted at retires it.

    :param PhaseSweepError error: A live or standing phase abort; ``RUN_RECOVER_RUN`` marks one
        that still awaits cleanup recovery.
    :param str effect: What the abort did to the phase, completing "The abort of <phase> ...".
    :return str | None: The remediation, or ``None`` for any other abort, or a settled cleanup
        abort that no raised target retires.
    """
    if not isinstance(error, NoFeasibleTrialError | PhaseAbortRefusedError):
        return None
    awaiting = error.action is OperatorAction.RUN_RECOVER_RUN
    settled = error.abort_policy == "unsafe_process_cleanup" and error.retiring_raise is not None
    if not awaiting and not settled:
        return None
    named = f"The abort of {_phase_named(error.phase)} for unconfirmed trial cleanup {effect}"
    if awaiting:
        raise_target = _abort_raise(error.phase, None)
        return f"{named}. " + _relaunch(
            f"settle that cleanup with `recover-run` for the run that left it, then {raise_target}"
        )
    return f"{named}; that cleanup is now settled. " + _relaunch(
        _abort_raise(error.phase, error.raised_n_trials)
    )


def _abort_raise(phase: str | None, to: int | None) -> str:
    """Name the raised ``n_trials`` that retires a non-streak abort.

    :param str | None phase: The phase, if the error records it.
    :param int | None to: The target the operator advice names, if the error carries it.
    :return str: A lower-case step ending without punctuation.
    """
    n_trials = _phase_key(phase, "n_trials")
    return f"raise {n_trials} to {to}" if to else f"raise {n_trials} above the target it aborted at"


_BOUNDS = "`metric.min`, `metric.max` or a constraint bound"
# Either correction stands alone: the next launch re-judges the recorded trials under corrected
# bounds, or re-reads their kept evidence under a corrected extractor, and replays the failure
# streak under the result, without retraining. A fixed trainer runs again only with a raise.
_CORRECTIONS = f"correct {_BOUNDS} to re-judge the trials or the `metric` extractor to re-read them"


def _fix_trainer(run_id: str) -> str:
    """Name the trainer fix, whose cause may be a variable the narrowed environment withheld.

    A trainer that exits nonzero for a missing variable leaves its stderr line in the run's log,
    and the agent has no other view of a failure's reason.

    :param str run_id: Run whose log holds the trainer's stderr line.
    :return str: A lower-case step ending without punctuation.
    """
    return (
        "fix the trainer or the variables `execution.inherit_env` and "
        f"`execution.passthrough_env` hand it {_logged(run_id)}"
    )


def _raise_step(phase: str | None, key: RetiringRaise, to: int | None) -> str:
    """Name the raise that runs more of a phase and what it runs, or the value it runs at.

    :param str | None phase: The phase, if the error records it.
    :param RetiringRaise key: ``n_trials``, which buys trials past a met target, or
        ``max_consecutive_failures``, which runs the trials the current target still leaves.
    :param int | None to: The ``n_trials`` the operator advice names; under seeded random with
        ``repeats`` a smaller raise can run nothing. ``None`` when any larger target runs trials.
    :return str: A lower-case step ending without punctuation.
    """
    if key == "n_trials" and to:
        return f"raise {_phase_key(phase, key)} to {to}"
    runs = (
        "to run the trials still left"
        if key == "max_consecutive_failures"
        else "so more trials run"
    )
    return f"raise {_phase_key(phase, key)} {runs}"


def _change_search(phase: str | None, exhausted: ExhaustedTarget | None) -> str:
    """Name a way to try other configurations once every draw of a phase was measured, as the CLI does.

    :param str | None phase: The phase, if the error records it.
    :param ExhaustedTarget | None exhausted: The kind of phase with no trial capacity left.
    :return str: A lower-case step ending without punctuation.
    """
    if exhausted == "fixed":
        return new_configuration_step("`name`")
    return grown_grid_step(_phase_key(phase, "n_trials"))


def _target_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name the ``n_trials`` bound, the cleanup recovery, or the way past a standing abort.

    A streak abort is replayed under the current bounds and extractor, so a correction alone
    retires it; any other abort records a fatal error that only a raised ``n_trials`` retires.

    :param PhaseSweepError error: A refused target, or a standing abort.
    :param str run_id: Run whose log names a bound or fatal error the error does not record.
    :return str: The remediation.
    """
    if isinstance(error, TrialTargetRefusedError) and error.n_trials_at_most is not None:
        most = error.n_trials_at_most
        bound = f"to {most}" if error.n_trials_at_least == most else f"to at most {most}"
        return (
            f"The `n_trials` of {_phase_named(error.phase)} is above what its grid or fixed "
            "configuration can run. "
            + _relaunch(f"set {_phase_key(error.phase, 'n_trials')} {bound}")
        )
    if isinstance(error, TrialTargetRefusedError):
        bound = (
            f"to at least {error.n_trials_at_least}"
            if error.n_trials_at_least is not None
            else f"to the bound given in {run_log_reference(run_id)}"
        )
        return (
            f"The `n_trials` of {_phase_named(error.phase)} contradicts its recorded study. "
            + _relaunch(f"set {_phase_key(error.phase, 'n_trials')} {bound}")
        )
    if (cleanup := _cleanup_abort_wording(error, "stops it before any trial")) is not None:
        return cleanup
    phase = error.phase if isinstance(error, PhaseAbortRefusedError) else None
    retiring = error.retiring_raise if isinstance(error, PhaseAbortRefusedError) else None
    exhausted = error.exhausted_target if isinstance(error, PhaseAbortRefusedError) else None
    policy = error.abort_policy if isinstance(error, PhaseAbortRefusedError) else None
    to = error.raised_n_trials if isinstance(error, PhaseAbortRefusedError) else None
    change_search = _change_search(phase, exhausted)
    if policy != "max_consecutive_failures":
        step = (
            f"fix that error {_logged(run_id)} and {_abort_raise(phase, to)}"
            if retiring is not None
            else change_search
        )
        return f"A fatal error recorded in {_phase_named(phase)} stops it before any trial. " + (
            _relaunch(step)
        )
    step = (
        f"{_CORRECTIONS}, or {_fix_trainer(run_id)} and {_raise_step(phase, retiring, to)}"
        if retiring is not None
        else f"{_CORRECTIONS}, or {change_search}"
    )
    return f"A recorded failure streak stops {_phase_named(phase)} before any trial. " + (
        _relaunch(step)
    )


def _environment_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name the GPU or trainer settings that keep any trial from starting.

    :param PhaseSweepError error: A GPU isolation or trainer launch refusal.
    :param str run_id: Run whose log names the unusable setting.
    :return str: The remediation.
    """
    if isinstance(error, AmbientCudaVisibilityError) and not error.nvidia_smi_blind:
        return f"The ambient CUDA mask cannot be resolved {_logged(run_id)}. " + _relaunch(
            UNSET_CUDA_VISIBILITY_STEP
        )
    if isinstance(error, GpuConfigurationError):
        devices = f"fix the phase's `gpu_ids` or `CUDA_VISIBLE_DEVICES` {_logged(run_id)}"
        # The pool consults the CPU-only opt-in only where nothing configures a device.
        opt_in = "set the phase's `allow_no_gpu_isolation: true` for a CPU-only sweep"
        if error.nvidia_smi_blind:
            # A runner sees the GPUs its server sees; a sandbox around the server hides them.
            remedy = "run the MCP server from a host shell with GPU access or fix nvidia-smi"
            if not isinstance(error, AmbientCudaVisibilityError):
                remedy += " or " + (opt_in if error.opt_in_cures else devices)
            return (
                "nvidia-smi could not list this host's GPUs, as when the MCP server runs inside "
                "a sandbox. " + _relaunch(remedy)
            )
        if error.opt_in_cures:
            return "A parallel phase found no GPU on this host. " + _relaunch(opt_in)
        return "The configured GPU isolation cannot be honored on this host. " + _relaunch(devices)
    return "No trial could start: the trainer's directory, program or environment is unusable. " + (
        _relaunch(
            f"fix `execution.cwd`, `trial_command` or the `env` and PATH it runs with "
            f"{_logged(run_id)}"
        )
    )


def _no_feasible_wording(error: PhaseSweepError, run_id: str) -> str:
    """Name what gives a phase without a feasible trial one: the trainer, bounds or budget.

    Such a phase either met its target or stopped on a failure streak, never on a fatal error,
    which ends the run as itself; so without a retiring raise, a raised ``n_trials`` runs more.

    :param PhaseSweepError error: A failed, infeasible or replayed phase.
    :param str run_id: Run whose log holds the trainer's stderr line.
    :return str: The remediation.
    """
    if (cleanup := _cleanup_abort_wording(error, "ended it; finished trials are kept")) is not None:
        return cleanup
    phase = error.phase if isinstance(error, NoFeasibleTrialError) else None
    exhausted = error.exhausted_target if isinstance(error, NoFeasibleTrialError) else None
    retiring = error.retiring_raise if isinstance(error, NoFeasibleTrialError) else None
    to = error.raised_n_trials if isinstance(error, NoFeasibleTrialError) else None
    # An abort names only the raise that retires it; any other phase met its target.
    more = _raise_step(phase, retiring or "n_trials", to)
    rejudge = f"correct {_BOUNDS} to re-judge the trials"
    change_search = _change_search(phase, exhausted)
    if isinstance(error, ReplayWithoutFeasibleTrialError) and not isinstance(
        error.__cause__, PhaseTrialsFailedError
    ):
        step = (
            f"{rejudge}, or {change_search}" if exhausted is not None else f"{more}, or {rejudge}"
        )
        return (
            f"The recorded trials of {_phase_named(phase)} already meet its `n_trials` and none "
            "is feasible. " + _relaunch(step)
        )
    if isinstance(error, PhaseTrialsInfeasibleError):
        return (
            f"Every trial of {_phase_named(phase)} fell outside a metric bound or constraint. "
            + _relaunch(
                f"correct {_BOUNDS}, which re-judges the recorded trials without retraining, "
                f"or {change_search if exhausted is not None else more}"
            )
        )
    if exhausted is not None:
        step = f"{_CORRECTIONS}, or {change_search}"
    else:
        step = f"{_CORRECTIONS}, or {_fix_trainer(run_id)} and {more}"
    causes = "(trainer exit, unreadable objective or non-finite metric)"
    failed = (
        f"A trial of {_phase_named(phase)} failed {causes} and none finished feasible"
        if retiring is None
        else f"Consecutive trials of {_phase_named(phase)} failed {causes}, which stopped it"
    )
    return f"{failed}; finished trials are kept. " + _relaunch(step)


def _logged_action_wording(error: PhaseSweepError, run_id: str) -> str:
    """Word a failure no narrower type describes by its action, pointing at the run's log.

    :param PhaseSweepError error: The failure.
    :param str run_id: Run whose log names the cause and its fix.
    :return str: The remediation.
    """
    if error.action is OperatorAction.RETRY:
        return "The run stopped before finishing; finished trials are kept. Launch again."
    if error.action is OperatorAction.INSPECT_LOGS:
        return _relaunch(f"read {run_log_reference(run_id)}, which names the cause and its fix")
    if error.action is OperatorAction.RUN_RECOVER_RUN:
        return _relaunch(recover_run_step(run_id))
    return _relaunch(f"{OPERATOR_STEPS[error.action]} {_logged(run_id)}")


class _Route(NamedTuple):
    """How one error type reaches the agent: its code, its wording, and who acts first."""

    error_type: type[PhaseSweepError]
    code: FailureCode
    wording: Wording
    # Whether the agent's own changed call is the way out, as when its from_phase skipped a
    # phase it cannot skip; a RETRY action makes the agent act without this.
    agent_acts: Callable[[PhaseSweepError], bool] | None = None


# First matching exception type determines the durable failure code and its wording. Every
# PhaseSweepError subclass a run, launch, read or recovery can raise has its own row, so a new
# class is mapped on purpose; the last row words the base class's direct raises.
_FAILURE_CODES: tuple[_Route, ...] = (
    _Route(PhaseTimeoutError, "timeout", _timeout_wording),
    _Route(ForeignPidNamespaceError, "cleanup_uncertain", _cleanup_wording),
    _Route(UnsafeProcessCleanupError, "cleanup_uncertain", _cleanup_wording),
    _Route(ProcessCleanupUncertainError, "cleanup_uncertain", _cleanup_wording),
    _Route(ExperimentLockBusyError, "experiment_busy", _busy_wording),
    _Route(ConcurrentSweepError, "experiment_busy", _sweeps_running_wording),
    _Route(ArtifactRootConflictError, "artifact_root_conflict", _artifact_root_wording),
    _Route(ResumeSelectionChangedError, "resume_refused", _resume_wording, _skipped_phase),
    _Route(ResumeWinnerMissingError, "resume_refused", _resume_wording, _skipped_phase),
    _Route(StudyFingerprintMismatchError, "fingerprint_mismatch", _fingerprint_wording),
    _Route(StudySchemaMismatchError, "study_schema_mismatch", _schema_wording),
    _Route(PublishedStudyMissingError, "published_study_missing", _published_study_wording),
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
    _Route(PublicationCommitError, "publication_not_committed", _commit_wording),
    _Route(WinnerIntegrityError, "winner_unusable", _winner_wording, _partial_skipped_winner),
    _Route(TrialEvidenceMissingError, "trial_evidence_missing", _evidence_wording),
    _Route(TrackingTargetUnavailableError, "tracking_unavailable", _tracking_wording),
    _Route(WorkerPreparationError, "launch_environment_invalid", _worker_cache_wording),
    _Route(TrialTargetRefusedError, "trial_target_refused", _target_wording),
    _Route(PhaseAbortRefusedError, "trial_target_refused", _target_wording),
    _Route(LaunchEnvironmentError, "launch_environment_invalid", _environment_wording),
    _Route(AmbientCudaVisibilityError, "launch_environment_invalid", _environment_wording),
    _Route(GpuConfigurationError, "launch_environment_invalid", _environment_wording),
    _Route(PhaseTrialsFailedError, "trials_failed", _no_feasible_wording),
    _Route(PhaseTrialsInfeasibleError, "trials_infeasible", _no_feasible_wording),
    _Route(ReplayWithoutFeasibleTrialError, "replay_without_feasible_trial", _no_feasible_wording),
    _Route(PhaseSweepError, "run_stopped", _logged_action_wording),
)


#: What sends a detached runner each shutdown signal. It leads its own session, so no terminal
#: hangs it up or interrupts it, and only SIGTERM has senders besides a kill.
_SIGNAL_SENDERS = {"SIGTERM": "cancel_run, a logout, a host shutdown or a kill"}


def _error_failure(error: BaseException, *, run_id: str, stage: str | None) -> JsonObject:
    """Map one exception to its failure, worded from its code, type, action and typed attributes.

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
            # cancel_run leaves no record of its own, so the signal is named, never its sender.
            name = signal_name(error.signum)
            senders = _SIGNAL_SENDERS.get(name, "a kill")
            return failure_payload(
                "cancelled",
                failure_stage,
                f"The run was stopped by {name} ({senders}); {NEW_RUN_RESUMES}.",
                agent_retries=True,
            )
        if isinstance(error, TimeoutError):
            return failure_payload("timeout", failure_stage, _timeout_wording(error, run_id))
        return failure_payload(
            "internal_error",
            failure_stage,
            _relaunch(f"read {run_log_reference(run_id)}, which names the cause"),
        )
    route = next(route for route in _FAILURE_CODES if isinstance(error, route.error_type))
    cleanup = route.code == "cleanup_uncertain"
    return failure_payload(
        route.code,
        "cleanup" if cleanup else failure_stage,
        route.wording(error, run_id),
        agent_retries=not cleanup and error.action is OperatorAction.RETRY,
        agent_acts=route.agent_acts is not None and route.agent_acts(error),
    )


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
        payload = _error_failure(error, run_id=run_id, stage=stage)
        if isinstance(error.__cause__, StudyStorageUnavailableError):
            payload["cause"] = _error_failure(error.__cause__, run_id=run_id, stage=stage)
    else:
        # A storage primary adds the ledger that recover-run must read first.
        repairs = (
            [OperatorAction.RESTORE_LEDGER]
            if isinstance(error, StudyStorageUnavailableError)
            else []
        )
        payload = cleanup_uncertain_payload(repairs, run_id=run_id, cleanup_error=cleanup_error)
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


def stop_for_recovery(run_id: str) -> str:
    """Tell the agent to stop and relay the operator's recover-run step for one run.

    :param str run_id: Run the operator recovers.
    :return str: One sentence.
    """
    return f"Stop monitoring and ask the operator to {recover_run_step(run_id)}."


# A run's claim refuses either verdict, so the step precedes the next launch's preflight.
_PUBLICATION_FAILURES: dict[str, JsonObject] = {
    "failed": failure_payload("publication_corrupt", "preflight", _publication_wording("failed")),
    "permission_denied": failure_payload(
        "publication_unreadable", "preflight", _publication_wording("permission_denied")
    ),
}


#: The operator's way back into a sweep started outside MCP: the same command resumes it.
_RERUN_OUTSIDE_SWEEP = (
    f"rerun the same `{command_line('run')}` command, which resumes it and keeps its finished "
    "trials"
)


def outside_sweep_failure(
    outcome: OutsideSweepOutcome, publication_integrity: McpPublicationState | None
) -> JsonObject | None:
    """Word how a sweep no MCP run describes, such as one started with ``phasesweep run``, stopped.

    This server did not start that sweep and cannot restart it, so every way out is the
    operator's command in their own shell.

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
            "The sweep was stopped by a signal (Ctrl-C, SIGTERM or SIGHUP). Ask the operator to "
            f"{_RERUN_OUTSIDE_SWEEP}.",
        )
    if outcome != "published":
        how = (
            "stopped on an error"
            if outcome == "error"
            else "ended without recording an outcome, as when its process is killed"
        )
        return failure_payload(
            "run_stopped",
            "execution",
            f"The sweep {how}. Ask the operator to check `{command_line('status', 'CONFIG')}` "
            f"and the sweep's own output, then {_RERUN_OUTSIDE_SWEEP}.",
        )
    return (
        None if publication_integrity is None else _PUBLICATION_FAILURES.get(publication_integrity)
    )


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
        # The recorded step was recover-run, and cleanup recovery is no longer required, so the
        # agent's new run is the only step left.
        persisted = {
            **persisted,
            "remediation": _CLEANUP_SETTLED_REMEDIATION,
            "actor": "agent",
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
        and observation.recovery_required
        and not runs.runner_may_be_alive(handle, view=view)
    )
    if runner_exited or runner_ended_with_boot:
        recovery_required = observation.recovery_required
        # The trials it finished are in the shared study; only its own result snapshot is missing.
        # The experiment id names this same run until a newer one, so no MCP read shows them.
        unpublished = (
            "The run ended before it published a result snapshot; the trials it finished are "
            "kept, and a new run of this experiment resumes from them. Until then the operator "
            "can read them with `phasesweep status CONFIG --trials`."
        )
        if runner_ended_with_boot:
            remedy = (
                "The runner ended with an earlier host boot, so no recover-run step is needed. "
                f"{unpublished}"
            )
        else:
            remedy = (
                "The runner exited without writing a final status; its trial processes may "
                f"still be alive. {stop_for_recovery(handle.run_id)}"
                if recovery_required
                else "The runner exited without writing a final status, and operator recovery "
                f"settled its process cleanup. {unpublished}"
            )
        runner_failure = failure_payload(
            "cleanup_uncertain" if recovery_required else "result_snapshot_unavailable",
            "cleanup",
            remedy,
            # Without a recover-run step, the agent's new run is the way out.
            agent_retries=runner_ended_with_boot or not recovery_required,
        )
        return Diagnosis(runner_failure, recorded, recovery_required)
    if force_snapshot_unavailable or (
        observation.state != "running" and parse_result_snapshot(terminal) is None
    ):
        snapshot_unavailable = failure_payload(
            "result_snapshot_unavailable",
            "cleanup",
            "This run's results are unavailable and are not rebuilt from the shared study; "
            f"{run_log_reference(handle.run_id)} holds the cause. A new run of this experiment "
            "keeps its finished trials and reports the winners it publishes. Until then the "
            "operator can read what is on disk with `phasesweep status CONFIG`.",
            agent_retries=True,
        )
        return Diagnosis(_with_cause(snapshot_unavailable, persisted), recorded, False)
    # Other recorded diagnoses survive operator recovery; recovery_required says whether
    # recovery is still needed.
    return Diagnosis(persisted, recorded, False)
