"""Phase execution through Optuna."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.artifacts import _warn_environment_drift, _write_trials_csv
from phasesweep.engine.attempts import (
    _active_attempt_persistence_error,
    _cleanup_recovered_trial_numbers,
    _register_active_attempt,
    _retire_active_attempt,
    _stale_trial_settlement,
    _trial_requires_cleanup_recovery,
)
from phasesweep.engine.bounds import bound_violations
from phasesweep.engine.cleanup import _recover_study_trials
from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    phase_timeout,
    tracker_unreadable,
)
from phasesweep.engine.evidence import (
    _preserve_shared_measurements,
    _shared_measurements,
    _SharedMeasurement,
    _validate_selection_evidence,
    _verify_winner_evidence,
)
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    _verify_fingerprint,
    new_study_note,
    phase_study_name,
)
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.ledger import ClaimedLedger, open_phase_study
from phasesweep.engine.optuna import (
    _measured_trial_count,
    _suggest_all,
    _trial_count_state,
)
from phasesweep.engine.paths import _attempt_dir, _phase_dir, _trials_csv_path
from phasesweep.engine.progress import (
    _log_reruns,
    _log_trial_start,
    _warn_deferred_extraction,
    log_trial_line,
)
from phasesweep.engine.repeats import repeat_axis
from phasesweep.engine.reread import (
    Deadline,
    adopt_kept_attempts,
    launch_batch,
    stamp_adoption_identity,
)
from phasesweep.engine.selection import (
    NoFeasibleTrialError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    ReplayWithoutFeasibleTrialError,
    _phase_refusal,
    select_winner,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    GENERATION_ID_ATTR,
    OVERRIDES_ATTR,
    PHASE_DECISION_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    STUDY_SCHEMA_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
    Winner,
    WinnerSource,
    _completed_trainer_duration,
    _finished_trials,
    _parsed_trial_outcome,
    _trial_lifecycle,
    _trial_outcome_payload,
)
from phasesweep.engine.study_policy import (
    _abort_decision,
    _abort_sequence,
    _AcceptedPartialDecision,
    _at_accepted_partial_target,
    _launch_preflight,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _next_consecutive_failures,
    _pending_rerun_count,
    _PhasePolicyState,
    _record_accepted_partial_decision,
    _record_allocation_context,
    _record_recovery_boundary,
    _record_reruns,
    _recovery_action,
    _recovery_advice,
    _settled_trial_count,
    _standing_abort,
    _streak_trials_all_infeasible,
    _validate_study_direction,
    _validate_study_schema,
    _validate_trial_target,
)
from phasesweep.engine.trial import (
    _STOPPED_BY_PHASESWEEP,
    EnvironmentIdentity,
    TrialExecutionError,
    _fresh_rerun_reason,
    extract_trial_result,
    launch_trial,
    prepare_trainer_input,
    record_trial_result,
    trial_run_name,
)
from phasesweep.engine.trial_dirs import (
    _trial_dir_for_attempt,
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.engine.workers import _await_worker_trials, _WorkerTrials
from phasesweep.errors import (
    ABORT_START_AGAIN_STEP,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
    as_sentence,
)
from phasesweep.formats import STUDY_SCHEMA_VERSION
from phasesweep.run_report import phase_start, report
from phasesweep.runtime.gpu import GpuLeaseCancelledError, GpuLeaseTimeoutError, GpuPool
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    ShutdownCleanupReport,
    ShutdownLaunchRefusedError,
    interruption_cause,
    servicing_shutdown_signal,
    shutdown_raised_over,
)
from phasesweep.runtime.terminal import plural

if TYPE_CHECKING:
    from phasesweep.tracking.session import DeliveryTally

log = logging.getLogger("phasesweep.engine.phase")


def _winner_completion(
    *,
    requested_trials: int,
    finished_trials: int,
    measured_trials: int,
    incomplete: bool,
    reason: str | None,
    timeout_scope: str | None,
) -> JsonObject:
    """Build the completion metadata a phase's winner persists.

    :param int requested_trials: Trial target the phase was configured to reach.
    :param int finished_trials: Finished trial count backing this completion.
    :param int measured_trials: Finished trials that measured their values, feasible or not.
    :param bool incomplete: Whether the phase stopped short of its trial target.
    :param str | None reason: Why the phase is incomplete, or ``None`` when complete.
    :param str | None timeout_scope: Timeout guard that stopped the phase, or ``None``.
    :return JsonObject: Completion metadata in the shape ``Winner.completion`` expects.
    """
    return {
        "requested_trials": requested_trials,
        "finished_trials": finished_trials,
        "measured_trials": measured_trials,
        "incomplete": incomplete,
        "reason": reason,
        "timeout_scope": timeout_scope,
    }


class _DeadlineTrialExecutionError(TrialExecutionError):
    """Raised when a trial fails because a run deadline expired."""


class _UnlaunchedAbortError(TrialExecutionError):
    """Raised when a phase abort stops a trial before its trainer launched."""


class _InterruptedTrialError(TrialExecutionError):
    """Raised for a trial owed a rerun: stopped or unstarted trainer, or nothing to score."""


_UNLAUNCHED_ABORT_CAUSE = "phase aborted before this trial's trainer launched"


class _TrialLeftRunning(BaseException):
    """Keep a trial RUNNING for recovery and stop the phase with ``error``."""

    def __init__(self, error: PhaseSweepError) -> None:
        """Carry the operator error the phase stops with.

        :param PhaseSweepError error: Error raised after workers drain.
        """
        super().__init__(str(error))
        self.error = error


_OUTCOME_WRITE_RETRY_DELAYS = (0.05, 0.25)
_OUTCOME_WRITE_ATTEMPTS = len(_OUTCOME_WRITE_RETRY_DELAYS) + 1


@dataclass
class CsvSnapshotThrottle:
    """Debounce expensive full ``trials.csv`` snapshots during a phase."""

    min_trials: int = 10
    min_seconds: float = 30.0
    last_finished: int = 0
    last_write_at: float = 0.0

    def should_write(self, finished: int, now: float) -> bool:
        """Return whether another full CSV snapshot should be written.

        :param int finished: Current number of finished trials.
        :param float now: Current timestamp in the throttle's clock domain.
        :return bool: Whether the trial or elapsed-time threshold was reached.
        """
        return (
            finished - self.last_finished >= self.min_trials
            or now - self.last_write_at >= self.min_seconds
        )

    def mark_written(self, finished: int, now: float) -> None:
        """Record a successful snapshot write.

        :param int finished: Number of finished trials included in the snapshot.
        :param float now: Snapshot timestamp in the throttle's clock domain.
        """
        self.last_finished = finished
        self.last_write_at = now


def _composed_overrides(
    phase: Phase, params: JsonObject, inherited_winners: dict[str, Winner], *, winner: bool
) -> JsonObject:
    """Merge inherited winners, fixed overrides and params, each layer replacing the one before.

    :param Phase phase: The phase whose ``fixed_overrides`` and inheritance list apply.
    :param JsonObject params: A trial's sampled values, or a winner's params.
    :param dict[str, Winner] inherited_winners: Parent-phase winners.
    :param bool winner: Whether the overrides are a winner's.
    :return JsonObject: The composed overrides.
    """
    out = _inherited_override_payload(phase, inherited_winners)
    out.update(phase.fixed_overrides)
    if not winner:
        out.update(params)
        return out
    out.update({key: params[key] for key in phase.search_space if key in params})
    if phase.repeats is not None:
        out.pop(phase.repeats.key, None)
    return out


@dataclass(frozen=True)
class _PhaseResume:
    """A live phase's durable state, validated before it may launch new work."""

    policy_state: _PhasePolicyState
    phase_fingerprint: str
    partial_decision: _AcceptedPartialDecision | None
    recovery_abort: JsonObject | None


def _judge_recorded_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
    *,
    policy_state: _PhasePolicyState,
    phase_fingerprint: str,
    verify_evidence: bool,
    emit_advisories: bool = True,
) -> _PhaseResume | Winner:
    """Apply the trial-target, partial-decision and abort rules to a phase's recorded study.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being judged.
    :param dict[str, Winner] inherited_winners: Winners for phases earlier in the chain.
    :param optuna.Study study: The phase's study, live or a read-only snapshot.
    :param _PhasePolicyState policy_state: The study's replayed failure-policy state.
    :param str phase_fingerprint: Fingerprint carried on a replayed winner.
    :param bool verify_evidence: Whether a replayed winner's evidence is re-proved.
    :param bool emit_advisories: Whether a replayed partial result logs selection diagnostics.
    :raises TrialTargetRefusedError: ``phase.n_trials`` is below the accepted target.
    :raises PhaseAbortRefusedError: A recorded abort or failure streak still stops the phase.
    :raises TimeoutError: An accepted partial-timeout decision replays with no feasible trial.
    :raises StudySchemaMismatchError: Durable phase state contradicts the study's trials.
    :raises TrialEvidenceMissingError: A replayed winner's evidence is missing or altered.
    :return _PhaseResume | Winner: The validated state, or the replayed partial-timeout winner.
    """
    _validate_trial_target(study, phase)
    partial_decision = _load_accepted_partial_decision(study)
    if _at_accepted_partial_target(partial_decision, phase):
        trials = study.get_trials(deepcopy=False)
        if (
            policy_state.max_sequence != partial_decision.outcome_sequence
            or len(_finished_trials(trials)) != partial_decision.finished_trials
            or _measured_trial_count(trials) != partial_decision.measured_trials
        ):
            raise StudySchemaMismatchError(
                f"Study {study.study_name!r} changed after its accepted partial-timeout "
                "decision was committed."
            )
        return _select_phase_winner(
            experiment,
            phase,
            inherited_winners,
            study,
            phase_fingerprint=phase_fingerprint,
            completion=_winner_completion(
                requested_trials=partial_decision.trial_target,
                finished_trials=partial_decision.finished_trials,
                measured_trials=partial_decision.measured_trials,
                incomplete=True,
                reason="timeout",
                timeout_scope=partial_decision.timeout_scope,
            ),
            study_outcome_sequence=policy_state.max_sequence,
            deadline_scope=partial_decision.timeout_scope,
            verify_evidence=verify_evidence,
            emit_advisories=emit_advisories,
        )
    refusal = _phase_refusal(experiment, phase, study, policy_state)
    if refusal is not None:
        raise refusal
    return _PhaseResume(
        policy_state=policy_state,
        phase_fingerprint=phase_fingerprint,
        partial_decision=partial_decision,
        recovery_abort=_standing_abort(phase, study, policy_state)[0],
    )


class _PhaseBudget(NamedTuple):
    """Wallclock budget of a phase's optimize loop; ``None`` means unbounded."""

    timeout: float | None
    deadline: float | None
    source: str | None


def _phase_budget(experiment: Experiment, phase: Phase, run_deadline: float | None) -> _PhaseBudget:
    """Combine the phase timeout and the remaining run wallclock into one budget.

    :param Experiment experiment: Experiment named in a timeout refusal.
    :param Phase phase: Phase supplying ``timeout_seconds_per_phase``.
    :param float | None run_deadline: Whole-run ``time.monotonic()`` deadline, if configured.
    :raises TimeoutError: The run deadline has already passed.
    :return _PhaseBudget: Timeout in seconds, monotonic deadline, and guard (``"phase"``/``"run"``).
    """
    timeout_source: str | None = None
    optimize_timeout = phase.timeout_seconds_per_phase
    if optimize_timeout is not None:
        timeout_source = "phase"
    if run_deadline is not None:
        remaining_run_seconds = max(0.0, run_deadline - time.monotonic())
        if optimize_timeout is None or remaining_run_seconds <= optimize_timeout:
            timeout_source = "run"
        optimize_timeout = (
            remaining_run_seconds
            if optimize_timeout is None
            else min(optimize_timeout, remaining_run_seconds)
        )
    if optimize_timeout is not None and optimize_timeout <= 0.0:
        raise phase_timeout(
            f"Run wallclock deadline reached before phase {phase.name!r} could launch.",
            scope="run",
            experiment=experiment,
        )
    optimize_deadline = None if optimize_timeout is None else time.monotonic() + optimize_timeout
    return _PhaseBudget(optimize_timeout, optimize_deadline, timeout_source)


@dataclass
class _PhaseExecution:
    """One live phase execution, shared by its objective workers and callbacks."""

    experiment: Experiment
    phase: Phase
    study: optuna.Study
    inherited_winners: dict[str, Winner]
    generation_id: str
    environment_identity: EnvironmentIdentity
    gpu_pool: GpuPool
    optimize_deadline: float | None
    timeout_source: str | None
    other_studies: Sequence[optuna.Study] = ()
    shared_measurements: dict[str, set[_SharedMeasurement]] | None = None
    completion_sequence: int = 0
    consecutive_failures: int = 0
    recorded_outcomes: dict[int, str] = field(default_factory=dict)
    # Trials counting toward n_trials; ``finished_ordinals`` keeps the count each trial took.
    finished_trials: int = 0
    finished_ordinals: dict[int, int] = field(default_factory=dict)
    aborted: bool = False
    # Set once an outcome carrying this execution's abort record is durable.
    abort_recorded: bool = False
    # An outcome write could not be verified, so the next completion sequence is unknown.
    unconfirmed_outcome: StudyStorageUnavailableError | None = None
    deadline_exhausted: bool = False
    fatal_error: BaseException | None = None
    csv_throttle: CsvSnapshotThrottle = field(default_factory=CsvSnapshotThrottle)
    csv_lock: threading.Lock = field(default_factory=threading.Lock)
    outcome_lock: threading.Lock = field(default_factory=threading.Lock)
    fatal_lock: threading.Lock = field(default_factory=threading.Lock)
    workers: _WorkerTrials = field(default_factory=_WorkerTrials)

    def resume_from(self, policy_state: _PhasePolicyState) -> None:
        """Continue the completion order the durable outcome ledger replays.

        :param _PhasePolicyState policy_state: Replayed durable policy state.
        """
        self.completion_sequence = policy_state.max_sequence
        self.consecutive_failures = policy_state.consecutive_failures

    def advance(self, trial_number: int, outcome: str) -> None:
        """Apply one durably recorded outcome in completion order.

        :param int trial_number: Trial whose outcome was recorded.
        :param str outcome: The recorded terminal outcome.
        """
        self.completion_sequence += 1
        self.recorded_outcomes[trial_number] = outcome
        if outcome != "interrupted":
            self.finished_trials += 1
        self.finished_ordinals[trial_number] = self.finished_trials
        self.consecutive_failures = _next_consecutive_failures(self.consecutive_failures, outcome)

    def stop_launches(self) -> None:
        """Stop every queued and future trial from launching."""
        self.aborted = True
        self.gpu_pool.cancel_waiters()

    def stop_for_deadline(self) -> None:
        """Record deadline exhaustion and stop scheduling peer trials."""
        self.deadline_exhausted = True
        with contextlib.suppress(Exception):
            self.study.stop()

    def record_fatal(self, error: BaseException) -> None:
        """Record the first fatal objective or post-trial exception and stop peer launches.

        Unconfirmed process cleanup replaces an earlier trial left RUNNING.

        :param BaseException error: The fatal exception a worker observed.
        """
        with self.fatal_lock:
            recorded = self.fatal_error is None or (
                isinstance(self.fatal_error, _TrialLeftRunning)
                and isinstance(error, ProcessCleanupUncertainError)
            )
            if recorded:
                self.fatal_error = error
        if recorded:
            log.info(
                "phase=%s FATAL OBJECTIVE ERROR (%s): %s",
                self.phase.name,
                type(error).__name__,
                error,
            )
        self.stop_launches()
        with contextlib.suppress(Exception):
            self.study.stop()

    def raise_if_fatal(self) -> None:
        """Re-raise the first fatal worker exception, if any, with its original traceback.

        :raises BaseException: The first exception a worker recorded as fatal.
        """
        with self.fatal_lock:
            error = self.fatal_error
        if error is not None:
            raise error.with_traceback(error.__traceback__)


def _refuse_launch_after_deadline(run: _PhaseExecution) -> None:
    """Refuse to launch a trial once the optimize deadline has passed.

    :param _PhaseExecution run: The phase execution whose deadline is checked.
    :raises _DeadlineTrialExecutionError: The deadline has passed.
    """
    if run.optimize_deadline is not None and run.optimize_deadline - time.monotonic() <= 0.0:
        run.stop_for_deadline()
        raise _DeadlineTrialExecutionError(
            f"{run.timeout_source or 'wallclock'} deadline reached before trial launch."
        )


def _refuse_launch_during_shutdown() -> None:
    """Refuse to start a trial while a shutdown signal is being serviced.

    :raises _InterruptedTrialError: A shutdown is being serviced.
    """
    signum = servicing_shutdown_signal()
    if signum is not None:
        raise _InterruptedTrialError(interruption_cause(signum))


def _trial_recording_error(
    run: _PhaseExecution, trial: optuna.Trial, record: str, detail: str
) -> StudyStorageUnavailableError:
    """Build the refusal for an unconfirmed trial write.

    :param _PhaseExecution run: Phase execution whose study owns the trial.
    :param optuna.Trial trial: Trial whose evidence or outcome could not be confirmed.
    :param str record: Name of the trial record being written.
    :param str detail: Cause of the write or readback failure.
    :return StudyStorageUnavailableError: The operator refusal.
    """
    message = (
        f"Could not confirm {record} for trial {trial.number} "
        f"in study {run.study.study_name!r} {detail}."
    )
    if not run.experiment.persistent:
        return StudyStorageUnavailableError(
            f"{message} The trial result was lost.",
            action=OperatorAction.INSPECT_LOGS,
            remediation="Resolve the error and rerun.",
        )
    return StudyStorageUnavailableError(
        f"{message} The trial stays RUNNING; the next run recovers it once the ledger is writable."
    )


def _record_outcome(
    run: _PhaseExecution,
    trial: optuna.Trial,
    outcome: str,
    *,
    metric: float | None = None,
    cause: str | None = None,
    fatal_policy: str | None = None,
    within_bounds: bool = True,
) -> None:
    """Persist an outcome and its abort decision before the trial becomes terminal.

    :param _PhaseExecution run: Phase execution whose counters advance after the write.
    :param optuna.Trial trial: Trial receiving the outcome record.
    :param str outcome: ``success``, ``failure``, ``interrupted``, or ``fatal``.
    :param float | None metric: Measured objective of a ``success``, also when out of bounds.
    :param str | None cause: Optional explanation stored in the outcome.
    :param str | None fatal_policy: Optional policy stored in the outcome and fatal abort.
    :param bool within_bounds: Whether a ``success`` is inside the bounds, defaults to True.
    :raises _TrialLeftRunning: Retries exhausted or an outcome remains unconfirmed.
    """
    write_error: Exception | None = None
    abort_record: JsonObject | None = None
    counted = outcome if within_bounds else "failure"
    for attempt_index in range(_OUTCOME_WRITE_ATTEMPTS):
        if attempt_index:
            time.sleep(_OUTCOME_WRITE_RETRY_DELAYS[attempt_index - 1])
        with run.outcome_lock:
            if trial.number in run.recorded_outcomes:
                return
            if run.unconfirmed_outcome is not None:
                raise _TrialLeftRunning(run.unconfirmed_outcome)
            abort_record = _abort_decision(
                run.phase,
                trial.number,
                counted,
                completion_sequence=run.completion_sequence,
                consecutive_failures=run.consecutive_failures,
                abort_recorded=run.abort_recorded,
                cause=cause,
                fatal_policy=fatal_policy,
            )
            payload = _trial_outcome_payload(
                run.completion_sequence + 1,
                outcome,
                metric=metric,
                cause=cause,
                policy=fatal_policy,
                abort=abort_record,
            )
            try:
                trial.set_user_attr(TRIAL_OUTCOME_ATTR, payload)
            except Exception as exc:
                write_error = exc
                # Trial.user_attrs is Optuna's local cache, which may lag the journal.
                stored: object
                try:
                    stored = run.study._storage.get_trial(trial._trial_id).user_attrs.get(
                        TRIAL_OUTCOME_ATTR
                    )
                except Exception as read_error:
                    stored = None
                    detail = f"readback failed ({type(read_error).__name__}: {read_error})"
                else:
                    if stored is None:
                        continue
                    detail = "readback found a different outcome"
                if stored != payload:
                    run.unconfirmed_outcome = _trial_recording_error(
                        run,
                        trial,
                        "the terminal outcome",
                        f"after its write failed ({type(exc).__name__}: {exc}) and {detail}",
                    )
                    unconfirmed = _TrialLeftRunning(run.unconfirmed_outcome)
                    run.record_fatal(unconfirmed)
                    raise unconfirmed from exc

            write_error = None
            run.advance(trial.number, counted)
            if abort_record is None:
                return
            run.abort_recorded = True
            run.stop_launches()
            break
    if write_error is not None:
        unrecorded = _TrialLeftRunning(
            _trial_recording_error(
                run,
                trial,
                "the terminal outcome",
                f"after {_OUTCOME_WRITE_ATTEMPTS} write attempts "
                f"({type(write_error).__name__}: {write_error})",
            )
        )
        run.record_fatal(unrecorded)
        raise unrecorded from write_error

    with contextlib.suppress(Exception):
        run.study.stop()


@contextlib.contextmanager
def _persist_trial_evidence(run: _PhaseExecution, trial: optuna.Trial) -> Iterator[None]:
    """Leave the trial RUNNING when the ledger cannot save its evidence.

    :param _PhaseExecution run: Live phase whose workers stop on a storage failure.
    :param optuna.Trial trial: Trial whose evidence is being saved.
    :raises _TrialLeftRunning: The trial's evidence could not be written.
    :return Iterator[None]: Context around ledger evidence reads and writes.
    """
    try:
        yield
    except Exception as exc:
        refusal = _trial_recording_error(
            run,
            trial,
            "trial evidence",
            f"after a ledger operation failed ({type(exc).__name__}: {exc})",
        )
        error = _TrialLeftRunning(refusal)
        run.record_fatal(error)
        raise error from exc


def _execute_objective(run: _PhaseExecution, trial: optuna.Trial) -> float:
    """Sample, launch the trial subprocess, extract its result and return the metric.

    :param _PhaseExecution run: The phase execution the trial belongs to.
    :param optuna.Trial trial: The active Optuna trial being evaluated.
    :raises _UnlaunchedAbortError: A peer's abort or fatal error stopped this trial before launch.
    :raises UnsafeProcessCleanupError: The subprocess's cleanup could not be confirmed.
    :raises TrialExecutionError: The subprocess returned non-zero or produced no metric.
    :raises PhaseSweepShutdown: Shutdown interrupted the trial or left training pending extraction.
    :raises ActiveAttemptPersistenceError: Attempt recovery metadata could not be persisted.
    :raises _TrialLeftRunning: Evidence or outcome could not be persisted or confirmed.
    :return float: The extracted metric value.
    """
    experiment = run.experiment
    phase = run.phase

    trial.set_user_attr(TRAINER_ENV_DIGEST_ATTR, run.environment_identity.digest)
    trial.set_user_attr(TRAINER_ENV_ATTR, dict(run.environment_identity.tracked))

    if run.aborted:
        raise _UnlaunchedAbortError(_UNLAUNCHED_ABORT_CAUSE)
    _refuse_launch_during_shutdown()

    sampled = _suggest_all(trial, phase)
    overrides = _composed_overrides(phase, sampled, run.inherited_winners, winner=False)

    attempt_id = uuid4().hex
    try:
        trials = {frozen.number: frozen for frozen in run.study.get_trials(deepcopy=False)}
        directory = _trial_dir_for_attempt(
            experiment,
            phase.name,
            trials,
            trials[trial.number],
            attempt_id=attempt_id,
            recovered=frozenset(_cleanup_recovered_trial_numbers(run.study)),
            studies=(run.study, *run.other_studies),
        )
        reusing_directory = directory.opener_attempt_id != attempt_id
        earlier_attempts: tuple[tuple[str, str], ...] = ()
        if reusing_directory:
            attempts = producing_attempts((run.study, *run.other_studies))
            earlier_attempts = directory_history(
                directory_launches(attempts, directory=directory.path),
                directory.path,
                trials,
                trials[trial.number],
                attempts,
            ).earlier
    except PhaseSweepError as exc:
        run.record_fatal(exc)
        raise _TrialLeftRunning(exc) from exc
    trial_dir = directory.path
    opened_by = (directory.opener_number, directory.opener_attempt_id)
    attempt_dir = _attempt_dir(_phase_dir(experiment, phase.name), attempt_id)
    try:
        trial_dir.mkdir(parents=True, exist_ok=True)
        attempt_dir.mkdir(parents=True, exist_ok=True)
        write_attempt_lifecycle(attempt_dir, attempt_id=attempt_id, state="allocated")
    except OSError as exc:
        raise _active_attempt_persistence_error(
            "persist",
            f"the allocated lifecycle marker for trial {trial.number} (attempt {attempt_id})",
            attempt_dir,
            exc,
        ) from exc
    _register_active_attempt(
        experiment,
        attempt_id=attempt_id,
        phase_name=phase.name,
        study_name=run.study.study_name,
        trial_number=trial.number,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        generation_id=run.generation_id,
    )
    trial.set_user_attr(GENERATION_ID_ATTR, run.generation_id)
    trial.set_user_attr(ATTEMPT_ID_ATTR, attempt_id)
    trial.set_user_attr(TRIAL_DIR_ATTR, str(trial_dir))
    if directory.restart_reason is not None:
        log.warning(
            "Trial %d reruns trial %s from step 0 with the same parameters in %s because %s.",
            trial.number,
            trial.user_attrs.get(RERUN_OF_ATTR),
            trial_dir,
            directory.restart_reason,
        )
    trial.set_user_attr(OVERRIDES_ATTR, json.dumps(overrides, default=str, sort_keys=True))
    try:
        _refuse_launch_after_deadline(run)
        if reusing_directory and run.other_studies:
            with run.outcome_lock:
                if run.shared_measurements is None:
                    run.shared_measurements = _shared_measurements(run.other_studies)
                measurements = run.shared_measurements.get(trial_dir.name)
            if measurements:
                _preserve_shared_measurements(trial_dir, measurements)
        prepared_input = prepare_trainer_input(
            experiment=experiment,
            phase_name=phase.name,
            trial_id=opened_by[0],
            attempt_id=opened_by[1],
            trial_dir=trial_dir,
            overrides=overrides,
        )
        trial.set_user_attr(TRAINER_INPUT_ATTR, prepared_input.record())
        if experiment.mlflow is not None:
            from phasesweep.tracking.session import prepare_attempt

            try:
                prepare_attempt(
                    experiment,
                    phase=phase.name,
                    generation_id=run.generation_id,
                    attempt_id=attempt_id,
                    run_name=trial_run_name(experiment, phase.name, *opened_by),
                    overrides_sha256=prepared_input.sha256,
                    inherited=run.inherited_winners,
                    environment=run.environment_identity.values,
                    deadline=run.optimize_deadline,
                )
            except ProcessCleanupUncertainError as exc:
                run.record_fatal(exc)
                raise _TrialLeftRunning(exc) from exc
            except (OSError, ValueError, RuntimeError) as exc:
                _refuse_launch_during_shutdown()
                reason = f"MLflow run preparation: {exc}"
                log.warning("[%s/trial_%d] %s", phase.name, trial.number, reason)
                trial.set_user_attr(FAILURE_REASON_ATTR, reason)
                if run.optimize_deadline is not None and time.monotonic() >= run.optimize_deadline:
                    raise _DeadlineTrialExecutionError(reason) from exc
                raise TrialExecutionError(reason) from exc
        with run.gpu_pool.acquire(deadline=run.optimize_deadline) as gpu_assignment:
            if run.aborted:
                raise _UnlaunchedAbortError(_UNLAUNCHED_ABORT_CAUSE)
            _refuse_launch_during_shutdown()

            _refuse_launch_after_deadline(run)
            _log_trial_start(
                experiment,
                phase,
                trial,
                gpu=gpu_assignment.visible_devices,
                in_place=reusing_directory,
            )
            try:
                executed = launch_trial(
                    experiment=experiment,
                    phase_name=phase.name,
                    trial_id=trial.number,
                    generation_id=run.generation_id,
                    attempt_id=attempt_id,
                    trial_dir=trial_dir,
                    attempt_dir=attempt_dir,
                    opened_by=opened_by,
                    earlier_attempts=earlier_attempts,
                    overrides=overrides,
                    timeout_seconds=phase.timeout_seconds_per_trial,
                    wallclock_deadline=run.optimize_deadline,
                    gpu_id=gpu_assignment.visible_devices,
                    gpu_lease_fds=gpu_assignment.lease_fds,
                    prepared_input=prepared_input,
                    environment_identity=run.environment_identity,
                )
            except ShutdownLaunchRefusedError as exc:
                raise _InterruptedTrialError(interruption_cause(exc.signum)) from exc

            if not executed.process.cleanup_confirmed:
                cleanup_error = UnsafeProcessCleanupError(
                    f"Trial {trial.number} cleanup could not be confirmed: "
                    f"{executed.process.failure_reason or 'no reason was recorded'} "
                    f"(attempt_dir={attempt_dir}, pid={executed.process.pid})."
                )
                run.record_fatal(cleanup_error)

                with contextlib.suppress(Exception):
                    trial.set_user_attr(
                        FAILURE_REASON_ATTR,
                        executed.process.failure_reason or "process cleanup could not be confirmed",
                    )

                raise cleanup_error
    except GpuLeaseTimeoutError as exc:
        run.stop_for_deadline()
        raise _DeadlineTrialExecutionError(str(exc)) from exc
    except GpuLeaseCancelledError as exc:
        _refuse_launch_during_shutdown()
        raise _UnlaunchedAbortError(_UNLAUNCHED_ABORT_CAUSE) from exc

    with _persist_trial_evidence(run, trial):
        if executed.process.failure_reason is not None:
            trial.set_user_attr(FAILURE_REASON_ATTR, executed.process.failure_reason)
        trial.set_user_attr(DURATION_ATTR, executed.process.duration_seconds)
        trial.set_user_attr(RETURN_CODE_ATTR, executed.process.return_code)

    def check_shutdown_after_trainer_exit() -> None:
        """Raise the stale-trial settlement of a trial whose trainer exited during a shutdown.

        :raises PhaseSweepShutdown: The finished training is left for recovery to extract.
        :raises _InterruptedTrialError: The trial owes a rerun.
        :raises TrialExecutionError: The trainer failed by itself before the shutdown.
        """
        signum = servicing_shutdown_signal()
        if signum is None:
            return
        try:
            settlement = _stale_trial_settlement(trial, None)
        except ProcessCleanupUncertainError as exc:
            raise PhaseSweepShutdown(signum, ShutdownCleanupReport(signum, True, ())) from exc
        if settlement.refused is not None:
            log.warning(settlement.refused)
        if settlement.state == "EVIDENCE_PENDING":
            raise PhaseSweepShutdown(signum, ShutdownCleanupReport(signum, True, ()))
        if settlement.failure is None:
            raise _InterruptedTrialError(interruption_cause(signum))
        raise TrialExecutionError(settlement.failure)

    check_shutdown_after_trainer_exit()
    if not executed.process.timed_out:
        try:
            lifecycle = _trial_lifecycle(trial)
        except ValueError:
            lifecycle = None
        if lifecycle is not None and lifecycle.ended_by in _STOPPED_BY_PHASESWEEP:
            raise _InterruptedTrialError(
                executed.process.failure_reason or "PhaseSweep stopped the trainer"
            )
    try:
        result = extract_trial_result(
            experiment=experiment,
            executed=executed,
            gates=phase.gates,
            deadline=run.optimize_deadline,
        )
    except ShutdownLaunchRefusedError as exc:
        raise PhaseSweepShutdown(exc.signum, ShutdownCleanupReport(exc.signum, True, ())) from exc
    check_shutdown_after_trainer_exit()
    if result.evidence_unreadable and not result.deadline_exhausted and experiment.persistent:
        _warn_deferred_extraction(attempt_id, phase.name, trial.number, persistent=True)
        left_running = _TrialLeftRunning(
            tracker_unreadable(
                f"Trial {trial.number} in phase {phase.name!r} finished training, but the "
                f"tracker could not be read: {(result.failure_reason or '').rstrip('.')}."
            )
        )
        run.record_fatal(left_running)
        raise left_running
    if result.deadline_exhausted:
        run.stop_for_deadline()
        if experiment.persistent and _completed_trainer_duration(trial, None) is not None:
            _warn_deferred_extraction(attempt_id, phase.name, trial.number, persistent=True)
            left_running = _TrialLeftRunning(
                phase_timeout(
                    f"Phase {phase.name!r} timed out via {run.timeout_source or 'wallclock'} "
                    f"guard while reading the evidence of trial {trial.number}, which finished "
                    "training.",
                    scope=run.timeout_source,
                    experiment=experiment,
                )
            )
            run.record_fatal(left_running)
            raise left_running

    with _persist_trial_evidence(run, trial):
        for key, value in record_trial_result(
            trial.user_attrs,
            result,
            overrides_json=json.dumps(overrides, default=str, sort_keys=True),
        ).items():
            trial.set_user_attr(key, value)

    if result.failure_reason:
        if result.deadline_exhausted:
            with _persist_trial_evidence(run, trial):
                trial.set_user_attr(FAILURE_REASON_ATTR, result.failure_reason)
            raise _DeadlineTrialExecutionError(result.failure_reason)
        if result.nothing_to_score:
            raise _InterruptedTrialError(_fresh_rerun_reason(result.failure_reason))
        raise TrialExecutionError(result.failure_reason)

    assert result.metric is not None  # guaranteed when failure_reason is None
    _record_outcome(
        run,
        trial,
        "success",
        metric=result.metric,
        within_bounds=not bound_violations(result.metric, result.constraints, experiment),
    )

    return result.metric


def _objective(run: _PhaseExecution, trial: optuna.Trial) -> float:
    """Run one trial and record its outcome, including failures and interruptions.

    :param _PhaseExecution run: Phase execution receiving the outcome and any fatal error.
    :param optuna.Trial trial: Active Optuna trial.
    :return float: Extracted metric.
    """
    with run.workers.track(trial.number):
        try:
            return _execute_objective(run, trial)
        except _TrialLeftRunning:
            raise
        except (_DeadlineTrialExecutionError, _UnlaunchedAbortError) as exc:
            _record_outcome(run, trial, "interrupted", cause=str(exc))
            raise
        except TrialExecutionError as exc:
            interrupted = isinstance(exc, _InterruptedTrialError)
            cause = str(exc)
            _record_outcome(run, trial, "interrupted" if interrupted else "failure", cause=cause)
            if interrupted or FAILURE_REASON_ATTR not in trial.user_attrs:
                with _persist_trial_evidence(run, trial):
                    trial.set_user_attr(FAILURE_REASON_ATTR, cause)
            raise
        except UnsafeProcessCleanupError as exc:
            run.record_fatal(exc)
            with contextlib.suppress(Exception):
                trial.set_user_attr(CLEANUP_CONFIRMED_ATTR, False)
            _record_outcome(
                run,
                trial,
                "fatal",
                cause=str(exc),
                fatal_policy="unsafe_process_cleanup",
            )
            raise
        except ActiveAttemptPersistenceError as exc:
            run.record_fatal(exc)
            _record_outcome(
                run,
                trial,
                "fatal",
                cause=str(exc),
                fatal_policy="active_attempt_persistence",
            )
            raise
        except PhaseSweepShutdown as exc:
            try:
                # Shutdown can arrive after the durable write and before the phase advances.
                stored = run.study._storage.get_trial(trial._trial_id)
                recorded = _parsed_trial_outcome(stored.user_attrs.get(TRIAL_OUTCOME_ATTR))
                settlement = _stale_trial_settlement(stored, recorded)
            except Exception as read_error:
                # Leave settlement to recovery when its inputs cannot be read.
                raise exc from read_error
            attempt_id = stored.user_attrs.get(ATTEMPT_ID_ATTR)
            persistent = run.experiment.persistent
            if settlement.state == "EVIDENCE_PENDING":
                if isinstance(attempt_id, str) and (recorded is None or not persistent):
                    _warn_deferred_extraction(
                        attempt_id, run.phase.name, trial.number, persistent=persistent
                    )
            elif recorded is None:
                if settlement.failure is not None:
                    _record_outcome(run, trial, "failure", cause=settlement.failure)
                    with contextlib.suppress(Exception):
                        trial.set_user_attr(FAILURE_REASON_ATTR, settlement.failure)
                else:
                    if settlement.refused is not None:
                        log.warning(settlement.refused)
                    _record_outcome(run, trial, "interrupted", cause=interruption_cause(exc.signum))
            raise
        except BaseException as exc:
            run.record_fatal(exc)
            _record_outcome(
                run,
                trial,
                "fatal",
                cause=f"{type(exc).__name__}: {exc}",
                fatal_policy="unexpected_objective_exception",
            )
            raise


def _after_trial(
    run: _PhaseExecution,
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
) -> None:
    """Log a finished trial, retire its cleaned attempt, snapshot the CSV and mirror MLflow.

    :param _PhaseExecution run: The phase execution the trial belongs to.
    :param optuna.Study study: The running Optuna study.
    :param optuna.trial.FrozenTrial trial: The just-finished trial.
    """
    experiment, phase = run.experiment, run.phase
    try:
        if run.aborted:
            with contextlib.suppress(Exception):
                study.stop()
        finished = len(_finished_trials(study.get_trials(deepcopy=False)))
        ordinal = run.finished_ordinals.get(trial.number, finished)
        log_trial_line(experiment, phase, trial, ordinal, recovered=False)
        outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        if outcome is not None and outcome.abort is not None:
            log.info("phase=%s ABORTED: %s", phase.name, outcome.abort["cause"])
        cleaned = not _trial_requires_cleanup_recovery(trial)
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        if isinstance(attempt_id, str) and attempt_id and cleaned:
            _retire_active_attempt(experiment, attempt_id)
        with run.csv_lock:
            now = time.monotonic()
            if not experiment.persistent or run.csv_throttle.should_write(finished, now):
                with contextlib.suppress(Exception):
                    _write_trials_csv(
                        study,
                        _trials_csv_path(experiment, phase.name),
                        experiment,
                        repeats=repeat_axis(phase.repeats, phase.sampler.type),
                    )
                    run.csv_throttle.mark_written(finished, now)
        complete = trial.state == optuna.trial.TrialState.COMPLETE
        if experiment.mlflow is not None and (complete or cleaned):
            from phasesweep.tracking.publication import publish_trial

            publish_trial(experiment, run.generation_id, trial, run.environment_identity.values)
    except PhaseSweepShutdown:
        raise
    except BaseException as exc:
        run.record_fatal(exc)
        raise


def _finish_phase(run: _PhaseExecution, *, phase_fingerprint: str) -> Winner:
    """Turn how the optimize loop ended into the phase's winner or refusal.

    :param _PhaseExecution run: The drained phase execution.
    :param str phase_fingerprint: Verified semantic fingerprint for the phase.
    :raises NoFeasibleTrialError: The phase aborted or no finished trial is feasible.
    :raises TimeoutError: The deadline left the phase incomplete without partial publication.
    :raises RuntimeError: Optuna returned short of the trial target without a timeout or abort.
    :return Winner: The selected phase winner.
    """
    experiment = run.experiment
    phase = run.phase
    study = run.study
    trials_after = study.get_trials(deepcopy=False)
    finished_after = len(_finished_trials(trials_after))
    measured_after = _measured_trial_count(trials_after)
    incomplete = finished_after < phase.n_trials
    if incomplete and run.optimize_deadline is not None:
        run.deadline_exhausted |= time.monotonic() >= run.optimize_deadline
    timed_out_incomplete = run.deadline_exhausted and incomplete
    accepted_partial_timeout = phase.allow_incomplete_on_timeout and timed_out_incomplete
    if run.aborted and not timed_out_incomplete:
        aborted_state = _load_phase_policy_state(study, experiment)
        abort = aborted_state.abort
        assert abort is not None  # an aborted run recorded its abort with the tripping outcome
        advice = (
            _recovery_advice(experiment, phase, study, abort)
            if experiment.persistent
            else ABORT_START_AGAIN_STEP
        )
        all_infeasible = _streak_trials_all_infeasible(study, aborted_state)
        evidence = (
            "The tripping trials were INFEASIBLE: outside the metric bounds or constraints."
            if all_infeasible
            else f"Inspect {_phase_dir(experiment, phase.name) / 'attempts'} for stderr logs."
        )
        abort_error = PhaseTrialsInfeasibleError if all_infeasible else PhaseTrialsFailedError
        raise abort_error(
            f"Phase {phase.name!r} aborted: {as_sentence(abort['cause'])} {evidence}",
            action=(
                _recovery_action(study, abort)
                if experiment.persistent
                else OperatorAction.INSPECT_LOGS
            ),
            remediation=advice,
        )
    if incomplete and not timed_out_incomplete:
        interrupted = _pending_rerun_count(study, None)
        if interrupted:
            raise PhaseSweepError(
                f"Phase {phase.name!r} stopped after {finished_after}/{phase.n_trials} "
                f"finished trials with {plural(interrupted, 'interrupted trial')} left to rerun.",
                action=OperatorAction.RETRY,
                remediation=(
                    f"Inspect {_phase_dir(experiment, phase.name) / 'attempts'} and run.log, "
                    "then run the same command again; the interrupted trials rerun in place."
                ),
            )
        raise RuntimeError(
            f"Phase {phase.name!r} stopped after {finished_after}/{phase.n_trials} "
            "finished trials without an accepted timeout; refusing to publish "
            "an incomplete winner."
        )
    current_policy_state = _load_phase_policy_state(study, experiment)
    recorded_abort = current_policy_state.abort
    if accepted_partial_timeout:
        recovered_abort_sequence = (
            _abort_sequence(recorded_abort) if recorded_abort is not None else None
        )
        assert run.timeout_source is not None  # Only a deadline accepts a partial result.
        _record_accepted_partial_decision(
            study,
            phase.n_trials,
            outcome_sequence=current_policy_state.max_sequence,
            finished_trials=finished_after,
            measured_trials=measured_after,
            timeout_scope=run.timeout_source,
            recovered_abort_sequence=recovered_abort_sequence,
        )
    if recorded_abort is not None and timed_out_incomplete:
        _record_recovery_boundary(study, phase, _abort_sequence(recorded_abort))
    if timed_out_incomplete and not phase.allow_incomplete_on_timeout:
        completed_after = sum(
            _trial_count_state(trial, experiment) == "COMPLETE" for trial in trials_after
        )
        raise phase_timeout(
            f"Phase {phase.name!r} timed out via {run.timeout_source or 'wallclock'} guard "
            f"after {finished_after}/{phase.n_trials} finished trials "
            f"({completed_after} completed).",
            scope=run.timeout_source,
            experiment=experiment,
        )
    return _select_phase_winner(
        experiment,
        phase,
        run.inherited_winners,
        study,
        phase_fingerprint=phase_fingerprint,
        completion=_winner_completion(
            requested_trials=phase.n_trials,
            finished_trials=finished_after,
            measured_trials=measured_after,
            incomplete=accepted_partial_timeout,
            reason="timeout" if accepted_partial_timeout else None,
            timeout_scope=run.timeout_source if accepted_partial_timeout else None,
        ),
        study_outcome_sequence=current_policy_state.max_sequence,
        deadline_scope=(run.timeout_source or "wallclock") if run.deadline_exhausted else None,
    )


def _run_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    *,
    generation: InvocationGeneration,
    ledger: ClaimedLedger,
    run_deadline: float | None = None,
    tracking: DeliveryTally | None = None,
) -> Winner:
    """Execute one phase end-to-end: open its study, optimize, and select the winner.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase to execute.
    :param dict[str, Winner] inherited_winners: Winners loaded for phases earlier in the chain.
    :param InvocationGeneration generation: The current engine invocation's generation.
    :param ClaimedLedger ledger: The claimed ledger this phase opens its live study through.
    :param float | None run_deadline: Optional ``time.monotonic()`` deadline for the whole run.
    :param DeliveryTally | None tracking: The run's MLflow delivery tally, or ``None``.
    :raises NoFeasibleTrialError: The failure limit tripped or no finished trial is feasible.
    :raises PhaseAbortRefusedError: A recorded abort or failure streak stops the phase.
    :raises UnsafeProcessCleanupError: A trial's process group could not be confirmed dead.
    :raises ProcessCleanupUncertainError: An MLflow worker may still be running.
    :raises ArtifactRootConflictError: The study is bound to a different artifact root.
    :raises TrialEvidenceMissingError: The selected winner's evidence is missing or altered.
    :raises ActiveAttemptPersistenceError: A trial's recovery metadata could not be persisted.
    :raises StudyStorageUnavailableError: A trial's evidence or outcome could not be persisted.
    :raises StudySchemaMismatchError: Persisted recovery state contradicts the study's trials.
    :raises TimeoutError: The deadline expires before the target without partial publication.
    :raises PhaseSweepShutdown: The orchestrator received a handled shutdown signal.
    :raises RuntimeError: Optuna returned short of the target without a timeout or abort.
    :return Winner: The selected phase winner.
    """
    inherited = _inherited_override_payload(phase, inherited_winners)
    study_name = phase_study_name(experiment, phase, inherited)
    others = [
        other for other in ledger.studies.get(phase.name, ()) if other.study_name != study_name
    ]
    study = open_phase_study(ledger, phase, study_name)
    _validate_study_direction(study, experiment.metric.goal)
    _validate_study_schema(study)
    if study.user_attrs.get(STUDY_SCHEMA_ATTR) is None:
        study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    stamp_adoption_identity(experiment, phase, inherited, study, others)
    _recover_study_trials(study, experiment, phase.name, confirm=True)
    _load_phase_policy_state(study, experiment)
    phase_fingerprint = _verify_fingerprint(study, experiment, phase, inherited_winners)
    adopted = adopt_kept_attempts(
        experiment,
        phase,
        study,
        others,
        None if run_deadline is None else Deadline(run_deadline, "run"),
        generation.generation_id,
        before_launch=True,
    )
    resumed = _judge_recorded_phase(
        experiment,
        phase,
        inherited_winners,
        study,
        policy_state=_load_phase_policy_state(study, experiment),
        phase_fingerprint=phase_fingerprint,
        verify_evidence=True,
    )
    if not study.get_trials(deepcopy=False):
        note = new_study_note(experiment, phase, inherited, others)
        if note is not None:
            report.info("%s  %s", phase.name, note)
    if phase.inherits or adopted.total:
        _validate_selection_evidence(experiment, {phase.name: study})
    if others:
        with contextlib.suppress(Exception):
            _write_trials_csv(
                study,
                _trials_csv_path(experiment, phase.name),
                experiment,
                repeats=repeat_axis(phase.repeats, phase.sampler.type),
            )
    if isinstance(resumed, Winner):
        return resumed
    resume = resumed

    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    remaining = max(0, phase.n_trials - finished)
    reruns = _pending_rerun_count(study, phase)
    report.info(
        phase_start(
            experiment, phase, finished=finished, remaining=remaining, reruns=reruns, study=None
        )
    )

    if remaining == 0:
        return _replay_met_target(
            experiment, phase, inherited_winners, study, resume, verify_evidence=True
        )

    environment_identity = _launch_preflight(experiment, phase.name, study)

    from phasesweep.config.models import _wandb_query
    from phasesweep.evidence.wandb import require_wandb_sdk
    from phasesweep.tracking.mlflow import require_mlflow_sdk

    if _wandb_query(experiment, phase.gates) is not None:
        require_wandb_sdk()
    if experiment.mlflow is not None:
        require_mlflow_sdk()

    gpu_pool = GpuPool.for_phase(
        phase,
        cuda_visible_devices=experiment.env.get("CUDA_VISIBLE_DEVICES"),
    )
    budget = _phase_budget(experiment, phase, run_deadline)
    if experiment.mlflow is not None:
        from phasesweep.tracking.session import require_tracking_target

        log.info("phase=%s checking MLflow target %s", phase.name, experiment.mlflow.tracking_uri)
        bound, _ = require_tracking_target(
            experiment,
            generation_id=generation.generation_id,
            environment=environment_identity.values,
            deadline=budget.deadline,
        )
        if bound and tracking is not None:
            from phasesweep.tracking.publication import deliver_ended_generations

            deliver_ended_generations(
                experiment, ledger, generation.generation_id, tracking, deadline=run_deadline
            )
            budget = _phase_budget(experiment, phase, run_deadline)
    generation_id = generation.claim()
    run = _PhaseExecution(
        experiment=experiment,
        phase=phase,
        study=study,
        inherited_winners=inherited_winners,
        generation_id=generation_id,
        environment_identity=environment_identity,
        gpu_pool=gpu_pool,
        optimize_deadline=budget.deadline,
        timeout_source=budget.source,
        other_studies=others,
        finished_trials=finished,
    )
    run.resume_from(resume.policy_state)
    if resume.recovery_abort is not None:
        _record_recovery_boundary(study, phase, _abort_sequence(resume.recovery_abort))
        run.resume_from(_load_phase_policy_state(study, experiment))
    if phase.n_trials != study.user_attrs.get(TRIAL_TARGET_ATTR):
        study.set_user_attr(TRIAL_TARGET_ATTR, phase.n_trials)
    if resume.partial_decision is not None:
        study.set_user_attr(PHASE_DECISION_ATTR, None)
    try:
        try:
            _record_allocation_context(
                study,
                generation_id=generation_id,
                trainer_environment=environment_identity.digest,
            )
            recorded_reruns = _record_reruns(study, phase)
            explain_reruns = True
            timeout = budget.timeout
            try:
                while True:
                    _log_reruns(experiment, phase, study, recorded_reruns, explain=explain_reruns)
                    settled_before = _settled_trial_count(study)
                    batch = launch_batch(experiment, phase, study, others)
                    bounded = batch < remaining
                    study.optimize(
                        functools.partial(_objective, run),
                        n_trials=batch,
                        n_jobs=phase.n_jobs,
                        timeout=timeout,
                        gc_after_trial=True,
                        callbacks=[functools.partial(_after_trial, run)],
                        catch=(TrialExecutionError,),
                    )
                    finished_after = len(_finished_trials(study.get_trials(deepcopy=False)))
                    remaining = phase.n_trials - finished_after
                    if (
                        remaining <= 0
                        or _settled_trial_count(study) == settled_before
                        or run.aborted
                        or run.deadline_exhausted
                        or run.fatal_error is not None
                    ):
                        break
                    if budget.deadline is not None:
                        timeout = budget.deadline - time.monotonic()
                        if timeout <= 0:
                            break
                    if bounded:
                        between = adopt_kept_attempts(
                            experiment,
                            phase,
                            study,
                            others,
                            None
                            if budget.deadline is None
                            else Deadline(budget.deadline, budget.source),
                            generation_id,
                            before_launch=False,
                        )
                        if between.total:
                            _validate_selection_evidence(experiment, {phase.name: study})
                            state = _load_phase_policy_state(study, experiment)
                            run.resume_from(state)
                            run.finished_trials = len(
                                _finished_trials(study.get_trials(deepcopy=False))
                            )
                            if state.abort is not None:
                                run.abort_recorded = True
                                run.stop_launches()
                                break
                            remaining = phase.n_trials - run.finished_trials
                            if remaining <= 0:
                                break
                        if budget.deadline is not None:
                            timeout = max(0.0, budget.deadline - time.monotonic())
                    recorded_reruns = _record_reruns(study, phase)
                    explain_reruns = False
                    if not recorded_reruns and not bounded:
                        break
            except BaseException as exc:
                if phase.n_jobs > 1:
                    _await_worker_trials(run.workers, study)
                if not isinstance(exc, _TrialLeftRunning):
                    # Optuna's tell raises UnboundLocalError over a shutdown from its finally block.
                    shutdown = shutdown_raised_over(exc)
                    if shutdown is None or shutdown is exc:
                        raise
                    raise shutdown from None
                run.record_fatal(exc)
        finally:
            with contextlib.suppress(Exception):
                _write_trials_csv(
                    study,
                    _trials_csv_path(experiment, phase.name),
                    experiment,
                    repeats=repeat_axis(phase.repeats, phase.sampler.type),
                )

        run.raise_if_fatal()
    except _TrialLeftRunning as exc:
        raise exc.error from exc

    return _finish_phase(run, phase_fingerprint=resume.phase_fingerprint)


def _replay_met_target(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
    resume: _PhaseResume,
    *,
    verify_evidence: bool,
) -> Winner:
    """Select the winner of a phase whose trial target is already met, launching nothing.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase whose recorded trials meet its target.
    :param dict[str, Winner] inherited_winners: Winners from earlier phases in the chain.
    :param optuna.Study study: The phase's study, live or a read-only snapshot.
    :param _PhaseResume resume: The phase's validated durable state.
    :param bool verify_evidence: Whether the winner's evidence is re-proved.
    :raises StudySchemaMismatchError: An abort recovery target was accepted with no slots left.
    :raises ReplayWithoutFeasibleTrialError: No recorded trial is complete, feasible and in bounds.
    :raises TrialEvidenceMissingError: The selected winner's evidence is missing or altered.
    :return Winner: The winner the recorded trials select.
    """
    if resume.recovery_abort is not None:
        raise StudySchemaMismatchError(
            f"Phase {phase.name!r} accepted an abort recovery target but has no "
            "remaining trial slots."
        )
    trials = study.get_trials(deepcopy=False)
    try:
        return _select_phase_winner(
            experiment,
            phase,
            inherited_winners,
            study,
            phase_fingerprint=resume.phase_fingerprint,
            completion=_winner_completion(
                requested_trials=phase.n_trials,
                finished_trials=len(_finished_trials(trials)),
                measured_trials=_measured_trial_count(trials),
                incomplete=False,
                reason=None,
                timeout_scope=None,
            ),
            study_outcome_sequence=resume.policy_state.max_sequence,
            deadline_scope=None,
            verify_evidence=verify_evidence,
            emit_advisories=False,
        )
    except NoFeasibleTrialError as exc:
        raise ReplayWithoutFeasibleTrialError.rewrap(
            exc,
            f"Phase {phase.name!r} launched no trial: its recorded trials already meet "
            f"n_trials={phase.n_trials}. {exc}",
        ) from exc


def _select_phase_winner(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
    *,
    phase_fingerprint: str,
    completion: JsonObject,
    study_outcome_sequence: int,
    deadline_scope: str | None,
    verify_evidence: bool = True,
    emit_advisories: bool = True,
) -> Winner:
    """Select the phase winner and preserve its execution identity.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: Phase whose winner is selected.
    :param dict[str, Winner] inherited_winners: Winners from earlier phases in the chain.
    :param optuna.Study study: Study whose completed trials supply the winner.
    :param str phase_fingerprint: Verified semantic fingerprint for the phase.
    :param JsonObject completion: Completion metadata persisted with the winner.
    :param int study_outcome_sequence: Last durable outcome sequence that stood at selection.
    :param str | None deadline_scope: The deadline that cut the phase short, if one did.
    :param bool verify_evidence: Whether to verify the winner's evidence and environment.
    :param bool emit_advisories: Whether to log fresh selection diagnostics.
    :raises NoFeasibleTrialError: No trial is complete, feasible and inside the metric's bounds.
    :raises PhaseTimeoutError: No trial is feasible and ``deadline_scope`` is set.
    :raises TrialEvidenceMissingError: The selected trial's evidence is missing or altered.
    :return Winner: The selected winner with composed overrides and source identity.
    """
    try:
        selected = select_winner(
            study, experiment, phase_name=phase.name, emit_advisories=emit_advisories
        )
    except NoFeasibleTrialError as exc:
        if deadline_scope is None:
            raise
        raise phase_timeout(
            f"Phase {phase.name!r} hit its {deadline_scope} deadline before any trial completed "
            "inside the metric bounds and constraints; no winner can be selected.",
            scope=deadline_scope,
            experiment=experiment,
        ) from exc
    if verify_evidence:
        _verify_winner_evidence(experiment, phase, selected)
        _warn_environment_drift(
            experiment, phase.name, selected.trainer_env_digest, selected.trainer_env
        )
    effective = _composed_overrides(phase, selected.params, inherited_winners, winner=True)
    return Winner(
        trial_number=selected.trial_number,
        params=selected.params,
        effective_overrides=effective,
        metric=selected.metric,
        constraints=selected.constraints,
        gates=selected.gates,
        completion=completion,
        phase_fingerprint=phase_fingerprint,
        study_name=study.study_name,
        study_outcome_sequence=study_outcome_sequence,
        generation_id=selected.generation_id,
        attempt_id=selected.attempt_id,
        trial_dir=selected.trial_dir,
        source=WinnerSource(
            kind="phase_trial",
            phase=phase.name,
            trial_number=selected.trial_number,
            generation_id=selected.generation_id,
            attempt_id=selected.attempt_id,
        ),
        objective_provenance=selected.objective_provenance,
        trainer_input=dict(selected.trainer_input),
        trainer_env_digest=selected.trainer_env_digest,
        confound=selected.confound,
        observed=selected.observed,
        repeats=selected.repeats,
    )
