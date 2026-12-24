"""Phase execution through Optuna."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

import optuna

from phasesweep.config.composition import trial_overrides
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.artifacts import _write_trials_csv
from phasesweep.engine.attempts import (
    _active_attempt_persistence_error,
    _cleanup_recovered_trial_numbers,
    _register_active_attempt,
    _retire_active_attempt,
    _stale_trial_settlement,
    _trial_requires_cleanup_recovery,
)
from phasesweep.engine.bounds import bound_violations
from phasesweep.engine.code_state import CodeStateReader, record_launch, trial_code_identity
from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
    phase_timeout,
    tracker_unreadable,
)
from phasesweep.engine.evidence import (
    _preserve_attempt_files,
    _preserve_shared_measurements,
    _shared_measurements,
    _SharedFiles,
    _trainer_input_measurement,
    _validate_selection_evidence,
)
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    _stamp_identity,
    _verify_fingerprint,
    new_study_note,
    phase_study_name,
)
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.launch_environment import (
    _launch_preflight,
    checkpoint_from_elsewhere,
    warn_unset_listed,
)
from phasesweep.engine.ledger import (
    ClaimedLedger,
    experiment_studies_for,
    open_phase_study,
)
from phasesweep.engine.optuna import (
    _measured_trial_count,
    _suggest_all,
    _trial_target,
    taken_rows,
)
from phasesweep.engine.paths import (
    _attempt_dir,
    _experiment_dir,
    _phase_dir,
    _trial_dir_reference,
    _trials_csv_path,
)
from phasesweep.engine.progress import (
    _log_reruns,
    _log_trial_start,
    _warn_deferred_extraction,
    log_trial_line,
)
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.repeats import study_repeat_axis
from phasesweep.engine.reread import (
    Deadline,
    adopt_kept_attempts,
    adoption_identity,
    changed_environment_note,
    launch_batch,
    next_slot,
    reusable_studies,
)
from phasesweep.engine.resume import (
    _judge_recorded_phase,
    _replay_met_target,
    _select_phase_winner,
    _winner_completion,
    no_result_timeout,
)
from phasesweep.engine.selection import has_partial_result, retries_ended, trials_left
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    GENERATION_ID_ATTR,
    OVERRIDES_ATTR,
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
    _completed_trainer_duration,
    _finished_trials,
    _parsed_trial_outcome,
    _recorded_identity,
    _trainer_seconds,
    _trial_lifecycle,
    _trial_outcome_payload,
)
from phasesweep.engine.study_policy import (
    _abort_decision,
    _load_phase_policy_state,
    _next_consecutive_failures,
    _pending_rerun_count,
    _PhasePolicyState,
    _record_accepted_partial_decision,
    _record_allocation_context,
    _record_recovery_boundary,
    _record_reruns,
    _rerun_slots,
    _retire_partial_decision,
    _settled_trial_count,
    _streak_outside_bounds,
    _validate_recorded_adoption_target,
    _validate_study_direction,
    _validate_study_schema,
    with_next_launch,
)
from phasesweep.engine.taking import NOTHING_LENT, lend, log_takes, winning_attempts
from phasesweep.engine.trainings import training_pool
from phasesweep.engine.trial import (
    _STOPPED_BY_PHASESWEEP,
    EnvironmentIdentity,
    TrialExecutionError,
    extract_trial_result,
    launch_trial,
    prepare_trainer_input,
    record_trial_result,
    result_verdict,
)
from phasesweep.engine.trial_dirs import (
    DirectoryLaunch,
    ProducingAttempt,
    _trial_dir_for_attempt,
    directory_history,
    directory_launches,
    fresh_trial_directory,
    next_launch_after,
    producing_attempts,
    started_launches,
)
from phasesweep.engine.workers import _await_worker_trials, _WorkerTrials
from phasesweep.errors import (
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
    as_sentence,
)
from phasesweep.evidence.baseline import read_paths, trial_read_paths
from phasesweep.formats import STUDY_SCHEMA_VERSION
from phasesweep.run_report import phase_start, progress_line, report
from phasesweep.runtime.gpu import GpuLeaseCancelledError, GpuLeaseTimeoutError, GpuPool
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    ShutdownCleanupReport,
    ShutdownLaunchRefusedError,
    defer_parallel_shutdown_exit,
    interruption_cause,
    servicing_shutdown_signal,
    shutdown_raised_over,
)
from phasesweep.runtime.terminal import PhaseWarning, plural

if TYPE_CHECKING:
    from pathlib import Path

    from phasesweep.tracking.session import DeliveryTally

log = logging.getLogger("phasesweep.engine.phase")


class _InterruptedTrialError(TrialExecutionError):
    """A stopped or unstarted trainer, or a finished trainer whose read did not count."""

    def __init__(self, reason: str, *, report_reason: bool = True) -> None:
        """Carry the reason and whether it replaces the trial's more specific failure text.

        :param str reason: Cause written to the interrupted outcome.
        :param bool report_reason: Also write the cause to the separate failure attribute.
        """
        super().__init__(reason)
        self.report_reason = report_reason


_UNLAUNCHED_ABORT_CAUSE = "the phase stopped before this trial launched"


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


def _phase_deadline(phase: Phase, run_deadline: float | None, *, trained: bool) -> Deadline | None:
    """Fix the phase's one deadline as it starts: the earlier of its own timeout and the run's.

    Everything the phase does before its first launch (re-reading kept attempts, MLflow delivery)
    spends this budget, so ``timeout_seconds_per_phase`` bounds the whole phase.

    :param Phase phase: Phase supplying ``timeout_seconds_per_phase``.
    :param float | None run_deadline: Whole-run ``time.monotonic()`` deadline, if configured.
    :param bool trained: Whether an earlier phase trained in this run, on the run's budget.
    :return Deadline | None: The phase's deadline and its guard, or ``None`` when unbounded.
    """
    deadline: Deadline | None = None
    if phase.timeout_seconds_per_phase is not None:
        deadline = Deadline(time.monotonic() + phase.timeout_seconds_per_phase, "phase")
    if run_deadline is not None and (deadline is None or run_deadline <= deadline.at):
        deadline = Deadline(run_deadline, "run", trained)
    return deadline


def _require_launch_time(experiment: Experiment, phase: Phase, deadline: Deadline | None) -> None:
    """Refuse to prepare launches once the phase's deadline has passed.

    :param Experiment experiment: Experiment whose budgets and storage the refusal names.
    :param Phase phase: Phase about to launch trials.
    :param Deadline | None deadline: The phase's deadline.
    :raises TimeoutError: The deadline has already passed.
    """
    if deadline is not None and deadline.at <= time.monotonic():
        raise phase_timeout(
            "before it launched a trial",
            scope=deadline.scope,
            experiment=experiment,
            phase=phase,
            finished=deadline.finished,
        )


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
    # Whether an earlier phase of this run trained on the budget that sets the deadline.
    trained_before: bool = False
    other_studies: Sequence[optuna.Study] = ()
    # Records the trainer code each trial launches under; None records nothing.
    code_state: CodeStateReader | None = None
    shared_measurements: dict[str, _SharedFiles] | None = None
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

    def finished_within_budget(self) -> bool:
        """Say whether this run finished a trial on the budget that sets the deadline.

        :return bool: Whether a trial finished here, or in an earlier phase on the run's budget.
        """
        return self.trained_before or any(
            outcome != "interrupted" for outcome in self.recorded_outcomes.values()
        )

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
            if self.fatal_error is None or (
                isinstance(self.fatal_error, _TrialLeftRunning)
                and isinstance(error, ProcessCleanupUncertainError)
            ):
                self.fatal_error = error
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


@contextlib.contextmanager
def _tracker_preparation(run: _PhaseExecution, trial: optuna.Trial) -> Iterator[None]:
    """Stop the phase on a target refusal or an unanswered request, and fail the trial its own request was refused for.

    An outage says nothing about the trial's values, so it leaves the trial for the next run. An
    in-memory study has no next run, and stopping would lose its finished trials, so there the
    trial fails and the phase continues.

    :param _PhaseExecution run: The phase execution the trial belongs to.
    :param optuna.Trial trial: The trial about to launch.
    :raises _TrialLeftRunning: The target check refused, a persistent study's request got no
        answer, or worker cleanup is uncertain.
    :raises _InterruptedTrialError: A request was cut at the optimize deadline.
    :raises TrialExecutionError: The tracker refused this trial's request, or gave an in-memory
        study's no answer.
    :return Iterator[None]: The guarded block.
    """
    try:
        yield
    except ProcessCleanupUncertainError as exc:
        run.record_fatal(exc)
        raise _TrialLeftRunning(exc) from exc
    except (WorkerPreparationError, TrackingTargetUnavailableError) as exc:
        left_running = _TrialLeftRunning(exc)
        run.record_fatal(left_running)
        raise left_running from exc
    except (OSError, ValueError, RuntimeError) as exc:
        from phasesweep.tracking.session import gave_no_answer, unready_target_text

        _refuse_launch_during_shutdown()
        expired = run.optimize_deadline is not None and time.monotonic() >= run.optimize_deadline
        if run.experiment.persistent and gave_no_answer(exc) and not expired:
            left_running = _TrialLeftRunning(
                tracker_unreadable(unready_target_text(run.experiment, exc))
            )
            run.record_fatal(left_running)
            raise left_running from exc
        reason = str(exc)
        log.warning(PhaseWarning(run.phase.name, reason, trial=trial.number))
        trial.set_user_attr(FAILURE_REASON_ATTR, reason)
        if expired:
            raise _InterruptedTrialError(reason, report_reason=False) from exc
        raise TrialExecutionError(reason) from exc


def _refuse_launch_after_deadline(run: _PhaseExecution) -> None:
    """Refuse to launch a trial once the optimize deadline has passed.

    :param _PhaseExecution run: The phase execution whose deadline is checked.
    :raises _InterruptedTrialError: The deadline has passed.
    """
    if run.optimize_deadline is not None and run.optimize_deadline - time.monotonic() <= 0.0:
        run.stop_for_deadline()
        raise _InterruptedTrialError(
            "stopped at the phase or run deadline before the trainer started",
            report_reason=False,
        )


def _refuse_launch_during_shutdown() -> None:
    """Refuse to start a trial while a shutdown signal is being serviced.

    :raises _InterruptedTrialError: A shutdown is being serviced.
    """
    signum = servicing_shutdown_signal()
    if signum is not None:
        raise _InterruptedTrialError(interruption_cause(signum))


def _trial_recording_error(
    run: _PhaseExecution, trial: optuna.Trial, cause: object
) -> StudyStorageUnavailableError:
    """Build the refusal for a trial write that failed or could not be confirmed.

    :param _PhaseExecution run: Phase execution whose study owns the trial.
    :param optuna.Trial trial: Trial whose evidence or outcome could not be confirmed.
    :param object cause: The write or readback failure.
    :return StudyStorageUnavailableError: The operator refusal.
    """
    persistent = run.experiment.persistent
    return StudyStorageUnavailableError(
        f"Trial {trial.number} of phase {run.phase.name!r} could not be recorded: "
        f"{as_sentence(cause)} "
        f"{'The next run recovers it.' if persistent else 'Its result is lost.'}",
        action=None if persistent else OperatorAction.INSPECT_LOGS,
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
                    detail = f"the check of the write failed ({read_error})"
                else:
                    if stored is None:
                        continue
                    detail = "the ledger holds a different outcome"
                if stored != payload:
                    run.unconfirmed_outcome = _trial_recording_error(run, trial, detail)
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
        unrecorded = _TrialLeftRunning(_trial_recording_error(run, trial, write_error))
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
        error = _TrialLeftRunning(_trial_recording_error(run, trial, exc))
        run.record_fatal(error)
        raise error from exc


def _keep_earlier_attempt_files(
    run: _PhaseExecution,
    trial_dir: Path,
    launches: Mapping[str, Sequence[DirectoryLaunch]],
    attempts: Mapping[str, ProducingAttempt],
) -> None:
    """Copy into earlier attempts' retained evidence what a later reading of them reads in a directory a launch reuses.

    The launch rewrites the trainer input and its trainer may rewrite any file here. Each
    attempt another reading measured keeps its recorded files and the value files of the
    launching config, the producing reading's observations and the gates that measured it.
    The launch before this one keeps its trainer input whether or not a reading measured it,
    since a launch after a move writes other bytes there and a later reading can still re-read
    that attempt from the files this launch's trainer leaves as they were; a trainer that did
    not exit 0 left nothing to re-read. An attempt no reading measured keeps no value file: one
    this launch's trainer rewrites is this launch's result, which stands for the configuration.

    :param _PhaseExecution run: The phase execution about to launch.
    :param Path trial_dir: The trainer directory the launch reuses.
    :param Mapping[str, Sequence[DirectoryLaunch]] launches: Recorded launches by directory name.
    :param Mapping[str, ProducingAttempt] attempts: Producing rows across the phase's studies.
    :raises TrialPathError: A retained copy is unusable.
    :raises TrialEvidenceMissingError: A launch baseline needed for attribution is unreadable.
    :raises OSError: A file could not be inspected or copied.
    """
    with run.outcome_lock:
        if run.shared_measurements is None:
            # Another phase can have taken an attempt this one retries, and read more files of it.
            run.shared_measurements = _shared_measurements(
                study
                for study in experiment_studies_for(run.study)
                if study.study_name != run.study.study_name
            )
        shared = run.shared_measurements.get(_trial_dir_reference(trial_dir), _SharedFiles())
    recorded = set(shared.measurements)
    for launch in started_launches(launches.get(trial_dir.name, ()))[-1:]:
        producing = attempts[launch.attempt_id].trial
        if _trainer_seconds(producing) is None:
            continue
        if (trainer_input := _trainer_input_measurement(producing, launch.attempt_id)) is not None:
            recorded.add(trainer_input)
    _preserve_shared_measurements(trial_dir, recorded)
    values = {
        path.relative for path in read_paths(run.experiment, run.phase) if path.kind == "value"
    }
    for attempt_id, gate_values in sorted(shared.gate_values.items()):
        paths = values | gate_values
        later = next_launch_after(launches, trial_dir, attempts, attempt_id)
        if later is None:
            producing = attempts[attempt_id].trial
            if producing.state == optuna.trial.TrialState.COMPLETE:
                # Only the producing config names the observations its reading made.
                original = _load_generation_experiment(
                    _experiment_dir(run.experiment), producing.user_attrs[GENERATION_ID_ATTR]
                )
                observed = trial_read_paths(item.extractor for item in original.observe)
                paths.update(path.relative for path in observed)
        _preserve_attempt_files(trial_dir, attempt_id, paths, later)


def _execute_objective(run: _PhaseExecution, trial: optuna.Trial) -> float:
    """Sample, launch the trial subprocess, extract its result and return the metric.

    :param _PhaseExecution run: The phase execution the trial belongs to.
    :param optuna.Trial trial: The active Optuna trial being evaluated.
    :raises _InterruptedTrialError: A peer's abort or fatal error stopped this trial before launch.
    :raises UnsafeProcessCleanupError: The subprocess's cleanup could not be confirmed.
    :raises TrialExecutionError: The subprocess returned non-zero or produced no metric.
    :raises PhaseSweepShutdown: Shutdown interrupted the trial or left training pending extraction.
    :raises ActiveAttemptPersistenceError: Attempt recovery metadata could not be persisted.
    :raises _TrialLeftRunning: Tracker preparation was interrupted or the evidence or outcome could not be persisted or confirmed.
    :return float: The extracted metric value.
    """
    experiment = run.experiment
    phase = run.phase

    trial.set_user_attr(TRAINER_ENV_DIGEST_ATTR, run.environment_identity.digest)
    trial.set_user_attr(TRAINER_ENV_ATTR, dict(run.environment_identity.tracked))

    if run.aborted:
        raise _InterruptedTrialError(_UNLAUNCHED_ABORT_CAUSE, report_reason=False)
    _refuse_launch_during_shutdown()

    sampled = _suggest_all(trial, phase)
    overrides = trial_overrides(
        phase, _inherited_override_payload(phase, run.inherited_winners), sampled
    )

    attempt_id = uuid4().hex
    try:
        trials = {frozen.number: frozen for frozen in run.study.get_trials(deepcopy=False)}
        current = trials[trial.number]
        # Only a rerun can continue a directory that an earlier attempt opened.
        root = _experiment_dir(experiment)
        attempts = (
            producing_attempts((run.study, *run.other_studies), root=root)
            if current.user_attrs.get(RERUN_OF_ATTR) is not None
            else {}
        )
        directory = _trial_dir_for_attempt(
            experiment,
            phase.name,
            trials,
            current,
            attempt_id=attempt_id,
            recovered=frozenset(_cleanup_recovered_trial_numbers(run.study)),
            attempts=attempts,
        )
        reusing_directory = directory.opener_attempt_id != attempt_id
        earlier_attempts: tuple[tuple[str, str], ...] = ()
        code: dict[str, str] = {}
        launches = (
            directory_launches(attempts, root, directory=directory.path)
            if reusing_directory
            else {}
        )
        if reusing_directory and (
            elsewhere := checkpoint_from_elsewhere(
                run.environment_identity,
                (
                    attempts[launch.attempt_id].trial
                    for launch in started_launches(launches.get(directory.path.name, ()))
                ),
            )
        ):
            directory = fresh_trial_directory(
                experiment, phase.name, current, attempt_id, elsewhere
            )
            reusing_directory, launches = False, {}
        if reusing_directory:
            history = directory_history(
                launches,
                directory.path,
                trials,
                trials[trial.number],
                attempts,
            )
            earlier_attempts, code = history.earlier, dict(history.code)
    except PhaseSweepError as exc:
        run.record_fatal(exc)
        raise _TrialLeftRunning(exc) from exc
    if earlier_attempts and experiment.mlflow is not None:
        from phasesweep.tracking.session import gone_runs

        with _tracker_preparation(run, trial):
            gone = gone_runs(
                experiment,
                earlier_attempts,
                generation_id=run.generation_id,
                environment=run.environment_identity.values,
                deadline=run.optimize_deadline,
            )
        if gone:
            # A capture in the directory merges every earlier attempt's run, so a run that is
            # gone for good would leave this one unscorable.
            directory = fresh_trial_directory(
                experiment,
                phase.name,
                current,
                attempt_id,
                f"MLflow run {gone[0]} no longer exists",
            )
            reusing_directory, earlier_attempts, launches = False, (), {}
    trial_dir = directory.path
    opened_by = (directory.opener_number, directory.opener_attempt_id)
    attempt_dir = _attempt_dir(_phase_dir(experiment, phase.name), attempt_id)
    try:
        trial_dir.mkdir(parents=True, exist_ok=True)
        attempt_dir.mkdir(parents=True, exist_ok=True)
        write_attempt_lifecycle(attempt_dir, attempt_id=attempt_id, state="allocated")
    except OSError as exc:
        raise _active_attempt_persistence_error(attempt_dir, exc) from exc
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
    trial.set_user_attr(TRIAL_TARGET_ATTR, phase.n_trials)
    trial.set_user_attr(TRIAL_DIR_ATTR, str(trial_dir))
    if directory.restart_reason is not None:
        log.warning(
            PhaseWarning(
                phase.name,
                f"reruns trial {trial.user_attrs.get(RERUN_OF_ATTR)} in a new directory: "
                f"{directory.restart_reason}.",
                trial=trial.number,
            )
        )
    trial.set_user_attr(OVERRIDES_ATTR, json.dumps(overrides, default=str, sort_keys=True))
    try:
        _refuse_launch_after_deadline(run)
        if reusing_directory:
            _keep_earlier_attempt_files(run, trial_dir, launches, attempts)
        prepared_input = prepare_trainer_input(
            experiment=experiment,
            phase_name=phase.name,
            trial_id=opened_by[0],
            attempt_id=opened_by[1],
            trial_dir=trial_dir,
            overrides=overrides,
        )
        trial.set_user_attr(TRAINER_INPUT_ATTR, prepared_input.record)
        if experiment.mlflow is not None:
            from phasesweep.tracking.session import prepare_attempt

            with _tracker_preparation(run, trial):
                prepare_attempt(
                    experiment,
                    phase=phase.name,
                    generation_id=run.generation_id,
                    attempt_id=attempt_id,
                    run_name=prepared_input.run_name,
                    overrides_sha256=prepared_input.record["sha256"],
                    inherited=run.inherited_winners,
                    environment=run.environment_identity.values,
                    deadline=run.optimize_deadline,
                )
        with run.gpu_pool.acquire(deadline=run.optimize_deadline) as gpu_assignment:
            if run.aborted:
                raise _InterruptedTrialError(_UNLAUNCHED_ABORT_CAUSE, report_reason=False)
            _refuse_launch_during_shutdown()

            # The trainer and the study can both change while a worker waits for a GPU.
            record_launch(run.code_state, trial, run.study, phase=phase.name)
            code[attempt_id] = trial_code_identity(trial)
            _refuse_launch_after_deadline(run)
            _log_trial_start(
                experiment,
                phase,
                trial,
                gpu=gpu_assignment.visible_devices,
                opened_by=directory.opener_number if reusing_directory else None,
            )
            # The directory and attempt attributes are set, so the row shows the running trial.
            _refresh_trials_csv(run, run.study)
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
                    code=code,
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
                    f"Trial {trial.number} of phase {phase.name!r}: process group "
                    f"{executed.process.pid} could not be confirmed gone."
                )
                run.record_fatal(cleanup_error)

                with contextlib.suppress(Exception):
                    trial.set_user_attr(
                        FAILURE_REASON_ATTR,
                        executed.process.failure_reason
                        or "its process group could not be confirmed gone",
                    )

                raise cleanup_error
    except GpuLeaseTimeoutError as exc:
        run.stop_for_deadline()
        raise _InterruptedTrialError(str(exc), report_reason=False) from exc
    except GpuLeaseCancelledError as exc:
        _refuse_launch_during_shutdown()
        raise _InterruptedTrialError(_UNLAUNCHED_ABORT_CAUSE, report_reason=False) from exc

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
            settlement = _stale_trial_settlement(trial, None, _experiment_dir(experiment))
        except ProcessCleanupUncertainError as exc:
            raise PhaseSweepShutdown(signum, ShutdownCleanupReport(signum, True, ())) from exc
        if settlement.refused is not None:
            log.warning(PhaseWarning(phase.name, settlement.refused, trial=trial.number))
        if settlement.state == "EVIDENCE_PENDING":
            raise PhaseSweepShutdown(signum, ShutdownCleanupReport(signum, True, ()))
        if settlement.failure is None:
            raise _InterruptedTrialError(interruption_cause(signum))
        raise TrialExecutionError(settlement.failure)

    check_shutdown_after_trainer_exit()
    if not executed.process.timed_out:
        try:
            lifecycle = _trial_lifecycle(trial, _experiment_dir(experiment))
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
    except ProcessCleanupUncertainError as exc:
        run.record_fatal(exc)
        raise _TrialLeftRunning(exc) from exc
    except WorkerPreparationError as exc:
        _warn_deferred_extraction(
            attempt_id, phase.name, trial.number, persistent=experiment.persistent
        )
        left_running = _TrialLeftRunning(exc)
        run.record_fatal(left_running)
        raise left_running from exc
    check_shutdown_after_trainer_exit()
    verdict = result_verdict(result, run.study, can_wait=experiment.persistent)
    if verdict is None:
        left_running = _TrialLeftRunning(
            tracker_unreadable(
                f"Trial {trial.number} of phase {phase.name!r} finished training, but its result "
                f"could not be read: {(result.failure_reason or '').rstrip('.')}. The next run "
                "reads it without retraining."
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
                    f"while reading the result of trial {trial.number}, which finished training",
                    scope=run.timeout_source,
                    experiment=experiment,
                    phase=phase,
                    finished=True,
                )
            )
            run.record_fatal(left_running)
            raise left_running

    with _persist_trial_evidence(run, trial):
        for key, value in record_trial_result(trial.user_attrs, result).items():
            trial.set_user_attr(key, value)

    if verdict.cause is not None:
        if result.deadline_exhausted:
            with _persist_trial_evidence(run, trial):
                trial.set_user_attr(FAILURE_REASON_ATTR, verdict.cause)
            raise _InterruptedTrialError(verdict.cause, report_reason=False)
        if verdict.outcome == "interrupted":
            raise _InterruptedTrialError(verdict.cause)
        raise TrialExecutionError(verdict.cause)

    assert verdict.metric is not None
    _record_outcome(
        run,
        trial,
        "success",
        metric=verdict.metric,
        within_bounds=not bound_violations(verdict.metric, result.constraints, experiment),
    )

    return verdict.metric


def _snapshot_trials_csv(experiment: Experiment, phase: Phase, study: optuna.Study) -> None:
    """Write the phase's trial table, grouped by the repeat axis its study recorded.

    :param Experiment experiment: Experiment whose trial table is written.
    :param Phase phase: Phase supplying the destination and the axis of a study without a record.
    :param optuna.Study study: Study whose trials are captured.
    """
    _write_trials_csv(
        study,
        _trials_csv_path(experiment, phase.name),
        experiment,
        repeats=study_repeat_axis(study, phase),
    )


def _refresh_trials_csv(run: _PhaseExecution, study: optuna.Study) -> None:
    """Rewrite the phase's ``trials.csv`` from the study; a failed write leaves the last file.

    The lock keeps two workers' trial starts and finishes from writing the file at once.

    :param _PhaseExecution run: Phase execution owning the CSV lock.
    :param optuna.Study study: Study whose trials are captured.
    """
    with run.csv_lock, contextlib.suppress(Exception):
        _snapshot_trials_csv(run.experiment, run.phase, study)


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
        except TrialExecutionError as exc:
            interrupted = isinstance(exc, _InterruptedTrialError)
            cause = str(exc)
            _record_outcome(run, trial, "interrupted" if interrupted else "failure", cause=cause)
            if (isinstance(exc, _InterruptedTrialError) and exc.report_reason) or (
                not interrupted and FAILURE_REASON_ATTR not in trial.user_attrs
            ):
                with _persist_trial_evidence(run, trial):
                    trial.set_user_attr(FAILURE_REASON_ATTR, cause)
            raise
        except PhaseSweepShutdown as exc:
            try:
                # Shutdown can arrive after the durable write and before the phase advances.
                stored = run.study._storage.get_trial(trial._trial_id)
                recorded = _parsed_trial_outcome(stored.user_attrs.get(TRIAL_OUTCOME_ATTR))
                settlement = _stale_trial_settlement(
                    stored, recorded, _experiment_dir(run.experiment)
                )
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
                        log.warning(
                            PhaseWarning(run.phase.name, settlement.refused, trial=trial.number)
                        )
                    _record_outcome(run, trial, "interrupted", cause=interruption_cause(exc.signum))
            raise
        except BaseException as exc:
            run.record_fatal(exc)
            cause = str(exc)
            if isinstance(exc, UnsafeProcessCleanupError):
                with contextlib.suppress(Exception):
                    trial.set_user_attr(CLEANUP_CONFIRMED_ATTR, False)
                cause = f"a process group of trial {trial.number} could not be confirmed gone"
                policy = "unsafe_process_cleanup"
            elif isinstance(exc, ActiveAttemptPersistenceError):
                policy = "active_attempt_persistence"
            else:
                cause = f"{type(exc).__name__}: {exc}"
                policy = "unexpected_objective_exception"
            _record_outcome(run, trial, "fatal", cause=cause, fatal_policy=policy)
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
        if run.aborted or (phase.n_jobs > 1 and servicing_shutdown_signal() is not None):
            with contextlib.suppress(Exception):
                study.stop()
        trials = study.get_trials(deepcopy=False)
        finished = len(_finished_trials(trials))
        ordinal = run.finished_ordinals.get(trial.number, finished)
        target = _trial_target(phase, trials)
        log_trial_line(experiment, phase, trial, trials, ordinal, recovered=False, target=target)
        cleaned = not _trial_requires_cleanup_recovery(trial)
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        if isinstance(attempt_id, str) and attempt_id and cleaned:
            _retire_active_attempt(experiment, attempt_id)
        _refresh_trials_csv(run, study)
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
    :raises PhaseSweepShutdown: A shutdown was serviced during the phase.
    :raises NoFeasibleTrialError: The phase aborted or no finished trial is feasible.
    :raises TimeoutError: The deadline left the phase incomplete without partial publication.
    :raises RuntimeError: Optuna returned short of the trial target without a timeout or abort.
    :return Winner: The selected phase winner.
    """
    signum = servicing_shutdown_signal()
    if signum is not None:
        # The handler's own exit was discarded by the frame it interrupted, so later launches were
        # refused while the loop ran on; the phase ends as that shutdown, not as a refusal.
        raise PhaseSweepShutdown(signum, ShutdownCleanupReport(signum, True, ()))
    experiment = run.experiment
    phase = run.phase
    study = run.study
    trials_after = study.get_trials(deepcopy=False)
    finished_after = len(_finished_trials(trials_after))
    measured_after = _measured_trial_count(trials_after)
    ended = run.aborted and retries_ended(study, experiment, phase)
    unspent = finished_after < _trial_target(phase, trials_after)
    incomplete = unspent and not ended
    if incomplete and run.optimize_deadline is not None:
        run.deadline_exhausted |= time.monotonic() >= run.optimize_deadline
    timed_out_incomplete = run.deadline_exhausted and incomplete
    accepted_partial_timeout = phase.allow_incomplete_on_timeout and timed_out_incomplete
    if run.aborted and not timed_out_incomplete and not ended:
        abort = _load_phase_policy_state(study, experiment).abort
        assert abort is not None  # an aborted run recorded its abort with the tripping outcome
        raise (
            PhaseTrialsInfeasibleError
            if _streak_outside_bounds(experiment, study, abort)
            else PhaseTrialsFailedError
        )(
            with_next_launch(
                f"Phase {phase.name!r} stopped after {finished_after} of {phase.n_trials} trials: "
                f"{as_sentence(abort['cause'])}",
                experiment,
                phase,
                study,
                abort,
            )
        )
    if ended and unspent:
        log.warning(
            PhaseWarning(
                phase.name,
                f"max_consecutive_failures={phase.max_consecutive_failures} ended the retries of "
                "the trials that failed.",
            )
        )
    if incomplete and not timed_out_incomplete:
        interrupted = len(_rerun_slots(study.get_trials(deepcopy=False), None))
        if interrupted:
            raise PhaseSweepError(
                f"Phase {phase.name!r} stopped after {finished_after}/{phase.n_trials} "
                f"finished trials with {plural(interrupted, 'interrupted trial')} left to rerun.",
                action=OperatorAction.RETRY,
                remediation="Run the same command again.",
            )
        raise RuntimeError(
            f"Phase {phase.name!r} stopped after {finished_after}/{phase.n_trials} "
            "finished trials without a timeout or abort."
        )
    current_policy_state = _load_phase_policy_state(study, experiment)
    recorded_abort = current_policy_state.abort
    has_partial = timed_out_incomplete and has_partial_result(study, experiment, phase)
    if accepted_partial_timeout and has_partial:
        assert run.timeout_source is not None  # Only a deadline accepts a partial result.
        _record_accepted_partial_decision(
            study,
            phase,
            outcome_sequence=current_policy_state.max_sequence,
            finished_trials=finished_after,
            measured_trials=measured_after,
            timeout_scope=run.timeout_source,
        )
    if recorded_abort is not None and timed_out_incomplete:
        _record_recovery_boundary(study, phase)
    if accepted_partial_timeout and not has_partial:
        # Nothing was recorded as accepted, so the phase stays open for a later run.
        raise no_result_timeout(
            experiment, phase, run.timeout_source, finished=run.finished_within_budget()
        )
    if timed_out_incomplete and not phase.allow_incomplete_on_timeout:
        raise phase_timeout(
            f"after {finished_after} of {phase.n_trials} trials",
            scope=run.timeout_source,
            experiment=experiment,
            phase=phase,
            finished=run.finished_within_budget(),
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
        deadline_scope=run.timeout_source if run.deadline_exhausted else None,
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
    # A run claims its generation when its first trial launches.
    deadline = _phase_deadline(phase, run_deadline, trained=generation.claimed)
    inherited = _inherited_override_payload(phase, inherited_winners)
    study_name = phase_study_name(experiment, phase, inherited)
    siblings = [
        other for other in ledger.studies.get(phase.name, ()) if other.study_name != study_name
    ]
    study = open_phase_study(ledger, phase, study_name)
    _validate_study_direction(study, experiment.metric.goal)
    _validate_study_schema(study)
    if study.user_attrs.get(STUDY_SCHEMA_ATTR) is None:
        study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    others, environment = reusable_studies(experiment, phase, inherited, study, siblings)
    # A stopped first read can leave a stamped identity without rows.
    chosen = None
    if not study.get_trials(deepcopy=False):
        chosen = adoption_identity(experiment, phase, inherited, others)
        if chosen is not None and chosen != _recorded_identity(study):
            _stamp_identity(study, chosen)
    _load_phase_policy_state(study, experiment)
    phase_fingerprint = _verify_fingerprint(study, experiment, phase, inherited_winners)
    # The pool is read from storage, since the claim-time snapshot misses what earlier phases
    # trained in this invocation.
    lending = (
        lend(
            experiment,
            phase,
            inherited,
            training_pool(experiment, experiment_studies_for(study)),
            environment,
            first=winning_attempts(inherited_winners.values()),
        )
        if next_slot(study, experiment, phase) is not None
        else NOTHING_LENT
    )
    plan = None
    if lending.attempts or others:
        # Rows taken or kept before a refused target would count against the one the user restores.
        plan = _validate_recorded_adoption_target(
            experiment, phase, inherited, study, others, lending
        )
    takes = adopt_kept_attempts(
        experiment,
        phase,
        study,
        others,
        deadline,
        generation.generation_id,
        lending=lending,
        launched_under=None,
    ).taken
    resumed = _judge_recorded_phase(
        experiment,
        phase,
        inherited_winners,
        study,
        policy_state=_load_phase_policy_state(study, experiment),
        phase_fingerprint=phase_fingerprint,
        verify_evidence=True,
    )
    # A study that holds only the rows just taken is as new as an empty one, unless it continues
    # the trials of a study that trained the same input, now or between launches.
    adopts = plan is not None and (plan.whole_run.total > 0 or plan.partial)
    if chosen is None and not adopts and len(study.get_trials(deepcopy=False)) == len(takes):
        changed = changed_environment_note(experiment, phase, inherited, siblings)
        note = (
            new_study_note(experiment, phase, inherited, siblings)
            if changed is None
            else f"starts a new study, since {changed}"
        )
        if note is not None:
            report.info(progress_line(experiment, phase, (), note=note, note_label=""))
    # Every phase checks the study it selects from once adoption has added its candidates; the
    # run's preflight checked root studies before that.
    _validate_selection_evidence(experiment, {phase.name: study})
    if siblings or takes:
        with contextlib.suppress(Exception):
            _snapshot_trials_csv(experiment, phase, study)
    if isinstance(resumed, Winner):
        log_takes(experiment, phase, study, takes)
        return resumed
    resume = resumed

    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    remaining = trials_left(study, experiment, phase)
    reruns = _pending_rerun_count(study, phase, _experiment_dir(experiment))
    taken = Counter(source.phase for source in taken_rows(study).values())
    report.info(
        phase_start(
            experiment,
            phase,
            finished=finished - sum(taken.values()),
            # Kept trials the run reads only after its first launch fill slots without training.
            remaining=plan.launches[0] if plan is not None and plan.later else remaining,
            reruns=reruns,
            taken=taken,
        )
    )
    log_takes(experiment, phase, study, takes)

    if remaining == 0:
        return _replay_met_target(
            experiment, phase, inherited_winners, study, resume, verify_evidence=True
        )
    if lending.left_out is not None:
        report.info(progress_line(experiment, phase, (), note=lending.left_out, note_label=""))

    environment_identity = _launch_preflight(
        experiment, phase.name, study, later=() if plan is None else plan.later
    )
    warn_unset_listed(experiment, environment_identity)

    from phasesweep.evidence.models import compile_wandb_query
    from phasesweep.evidence.wandb import require_wandb_sdk
    from phasesweep.tracking.mlflow import require_mlflow_sdk

    if compile_wandb_query(experiment, phase.gates) is not None:
        require_wandb_sdk()
    if experiment.mlflow is not None:
        require_mlflow_sdk()

    gpu_pool = GpuPool.for_phase(
        phase,
        cuda_visible_devices=experiment.env.get("CUDA_VISIBLE_DEVICES"),
    )
    _require_launch_time(experiment, phase, deadline)
    optimize_deadline = None if deadline is None else deadline.at
    if experiment.mlflow is not None:
        from phasesweep.tracking.session import require_tracking_target

        log.info("phase=%s checking MLflow target %s", phase.name, experiment.mlflow.tracking_uri)
        bound, _ = require_tracking_target(
            experiment,
            generation_id=generation.generation_id,
            environment=environment_identity.values,
            deadline=optimize_deadline,
        )
        if bound and tracking is not None:
            from phasesweep.tracking.publication import deliver_ended_generations

            deliver_ended_generations(
                experiment, ledger, generation.generation_id, tracking, deadline=optimize_deadline
            )
            _require_launch_time(experiment, phase, deadline)
    generation_id = generation.claim()
    run = _PhaseExecution(
        experiment=experiment,
        phase=phase,
        study=study,
        inherited_winners=inherited_winners,
        generation_id=generation_id,
        code_state=generation.code_state,
        environment_identity=environment_identity,
        gpu_pool=gpu_pool,
        optimize_deadline=optimize_deadline,
        timeout_source=None if deadline is None else deadline.scope,
        trained_before=deadline is not None and deadline.finished,
        other_studies=siblings,
        finished_trials=finished,
    )
    run.resume_from(resume.policy_state)
    if resume.recovery_abort is not None:
        _record_recovery_boundary(study, phase)
        run.resume_from(_load_phase_policy_state(study, experiment))
    if phase.n_trials != study.user_attrs.get(TRIAL_TARGET_ATTR):
        study.set_user_attr(TRIAL_TARGET_ATTR, phase.n_trials)
    _retire_partial_decision(study)
    try:
        try:
            _record_allocation_context(study, generation_id=generation_id)
            recorded_reruns = _record_reruns(study, phase)
            # A retry settled there holds the next completion sequence.
            run.resume_from(_load_phase_policy_state(study, experiment))
            explain_reruns = True
            timeout = (
                None
                if optimize_deadline is None
                else max(0.0, optimize_deadline - time.monotonic())
            )
            try:
                while True:
                    _log_reruns(
                        experiment,
                        phase,
                        study,
                        recorded_reruns,
                        identity=environment_identity,
                        explain=explain_reruns,
                    )
                    settled_before = _settled_trial_count(study)
                    batch = launch_batch(experiment, phase, study, others, lending)
                    bounded = batch < remaining
                    with defer_parallel_shutdown_exit(phase.n_jobs):
                        study.optimize(
                            functools.partial(_objective, run),
                            n_trials=batch,
                            n_jobs=phase.n_jobs,
                            timeout=timeout,
                            gc_after_trial=True,
                            callbacks=[functools.partial(_after_trial, run)],
                            catch=(TrialExecutionError,),
                        )
                    trials_after = study.get_trials(deepcopy=False)
                    run.finished_trials = len(_finished_trials(trials_after))
                    remaining = _trial_target(phase, trials_after) - run.finished_trials
                    if (
                        remaining <= 0
                        or _settled_trial_count(study) == settled_before
                        or run.aborted
                        or run.deadline_exhausted
                        or run.fatal_error is not None
                    ):
                        break
                    if optimize_deadline is not None:
                        timeout = optimize_deadline - time.monotonic()
                        if timeout <= 0:
                            break
                    if bounded:
                        between = adopt_kept_attempts(
                            experiment,
                            phase,
                            study,
                            others,
                            deadline and deadline._replace(finished=run.finished_within_budget()),
                            generation_id,
                            lending=lending,
                            launched_under=run.environment_identity,
                        )
                        log_takes(experiment, phase, study, between.taken)
                        if between.total or between.taken:
                            _validate_selection_evidence(experiment, {phase.name: study})
                            state = _load_phase_policy_state(study, experiment)
                            run.resume_from(state)
                            adopted_trials = study.get_trials(deepcopy=False)
                            run.finished_trials = len(_finished_trials(adopted_trials))
                            if state.abort is not None:
                                run.abort_recorded = True
                                run.stop_launches()
                                break
                            remaining = _trial_target(phase, adopted_trials) - run.finished_trials
                            if remaining <= 0:
                                break
                        if optimize_deadline is not None:
                            timeout = max(0.0, optimize_deadline - time.monotonic())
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
                _snapshot_trials_csv(experiment, phase, study)

        run.raise_if_fatal()
    except _TrialLeftRunning as exc:
        raise exc.error from exc

    return _finish_phase(run, phase_fingerprint=resume.phase_fingerprint)
