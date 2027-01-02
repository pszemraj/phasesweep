"""Persisted study policy and continuation validation."""

from __future__ import annotations

import itertools
import logging
import typing
from collections.abc import Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import optuna

from phasesweep.config.models import (
    Experiment,
    Phase,
)
from phasesweep.config.search import distinct_trials, draws_whole_groups
from phasesweep.engine.attempts import _cleanup_uncertain_trials, _settle_waiting
from phasesweep.engine.errors import (
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
)
from phasesweep.engine.evidence import _validate_selection_evidence
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    _verify_recorded_identity,
    refuse_changed_training,
)
from phasesweep.engine.launch_environment import (
    _launch_preflight,
    _trainer_finished,
    _validate_environment_cohort,
    can_restart_failed_training,
)
from phasesweep.engine.ledger import refuse_unsupported_schemas
from phasesweep.engine.lineage import StudyLineage
from phasesweep.engine.optuna import (
    DrawHistory,
    _counted_outcome,
    _launch_target,
    _trial_count_state,
    _trial_run_state,
    borrowed_rows,
    left_target,
    study_named,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.repeats import standing_repeat_attempts
from phasesweep.engine.state import (
    LEFT_NOTHING_TO_SCORE_ATTR,
    LOST_RUN_REASON_PREFIX,
    PHASE_DECISION_ATTR,
    PHASE_RECOVERY_ATTR,
    RERUN_OF_ATTR,
    STUDY_SCHEMA_ATTR,
    TRIAL_OUTCOME_ATTR,
    Winner,
    _failure_reason_starts,
    _finished_trials,
    _malformed_record,
    _ParsedTrialOutcome,
    _rerun_source,
    _stopped_before_launch,
    _trial_outcome_payload,
    _unique_trial_outcomes,
    _unreplaced_attempts,
)
from phasesweep.engine.taking import lend
from phasesweep.engine.trainings import _launched_at
from phasesweep.engine.trial import (
    _environment_identity,
)
from phasesweep.errors import STORAGE_NULL_KEEPS_NOTHING
from phasesweep.formats import (
    ABORT_RECORD_SCHEMA_VERSION,
    ALLOCATION_CONTEXT_SCHEMA_VERSION,
    PHASE_DECISION_SCHEMA_VERSION,
    PHASE_RECOVERY_SCHEMA_VERSION,
)
from phasesweep.runtime.json import JsonObject, JsonValue, versioned_object
from phasesweep.runtime.process import TIMEOUT_REASON_PREFIX
from phasesweep.runtime.terminal import plural

if typing.TYPE_CHECKING:
    from phasesweep.engine.adoption_plan import AdoptionPlan
    from phasesweep.engine.taking import Lending
    from phasesweep.engine.trainings import TrainingPool

log = logging.getLogger(__name__)

_ALLOCATION_CONTEXT_ATTR = "phasesweep_allocation_context"


@dataclass(frozen=True)
class _PhasePolicyState:
    """Failure-policy state reconstructed from durable per-trial outcomes."""

    max_sequence: int
    consecutive_failures: int
    abort: JsonObject | None
    """The first standing abort recorded after the recovery boundary, if any."""
    streak: tuple[int, ...] = ()
    """Trial numbers of the failure streak that ended at ``abort``, or of the current one without an abort, in completion order."""


def _next_consecutive_failures(consecutive_failures: int, outcome: str) -> int:
    """Apply a terminal outcome to the consecutive-failure count.

    :param int consecutive_failures: Count observed before ``outcome``.
    :param str outcome: Terminal outcome; ``"failure"``/``"fatal"`` add one, ``"success"`` resets.
    :return int: The count after applying ``outcome``.
    """
    if outcome in {"failure", "fatal"}:
        return consecutive_failures + 1
    if outcome == "success":
        return 0
    return consecutive_failures


def _abort_decision(
    phase: Phase,
    trial_number: int,
    outcome: str,
    *,
    completion_sequence: int,
    consecutive_failures: int,
    abort_recorded: bool,
    cause: str | None = None,
    fatal_policy: str | None = None,
) -> JsonObject | None:
    """Return the abort record that recording ``outcome`` would trip.

    :param Phase phase: Phase whose ``max_consecutive_failures`` and ``n_trials`` apply.
    :param int trial_number: Trial whose outcome is about to be recorded.
    :param str outcome: The terminal outcome about to be recorded.
    :param int completion_sequence: Completion sequence of the last recorded outcome.
    :param int consecutive_failures: Failure streak before ``outcome``.
    :param bool abort_recorded: Whether the phase already recorded an abort.
    :param str | None cause: The outcome's recorded cause, if any.
    :param str | None fatal_policy: The fatal policy of a ``"fatal"`` outcome.
    :return JsonObject | None: The abort record at the next completion sequence, or ``None``
        when the outcome trips nothing, as an interruption never does.
    """
    if abort_recorded or outcome == "interrupted":
        return None
    sequence = completion_sequence + 1
    if outcome == "fatal":
        return _abort_record(
            policy=fatal_policy or "fatal_trial_exception",
            completion_sequence=sequence,
            trial_target=phase.n_trials,
            cause=cause or stopped_on_an_error(trial_number),
        )
    streak = _next_consecutive_failures(consecutive_failures, outcome)
    if streak < phase.max_consecutive_failures:
        return None
    return _failure_policy_abort_record(
        phase,
        consecutive_failures=streak,
        completion_sequence=sequence,
        trial_target=phase.n_trials,
    )


def stopped_on_an_error(trial_number: int) -> str:
    """Name the trial of a fatal abort without the error, whose text can name a host path.

    :param int trial_number: The trial whose error stopped the phase.
    :return str: A clause without a period.
    """
    return f"trial {trial_number} stopped on an error"


def _abort_record(
    *,
    policy: str,
    completion_sequence: int,
    trial_target: int,
    cause: str,
) -> JsonObject:
    """Build the common fields of a durable phase abort record.

    :param str policy: Policy that stopped the phase, such as ``"unsafe_process_cleanup"``.
    :param int completion_sequence: Completion sequence of the tripping outcome.
    :param int trial_target: Accepted ``n_trials`` target to attach.
    :param str cause: Why the phase stopped, as a clause.
    :return JsonObject: The abort record.
    """
    return {
        "schema_version": ABORT_RECORD_SCHEMA_VERSION,
        "policy": policy,
        "completion_sequence": completion_sequence,
        "trial_target": trial_target,
        "cause": cause,
    }


def _failure_policy_abort_record(
    phase: Phase,
    *,
    consecutive_failures: int,
    completion_sequence: int,
    trial_target: int,
) -> JsonObject:
    """Build a durable consecutive-failure abort record.

    :param Phase phase: Phase supplying ``max_consecutive_failures``.
    :param int consecutive_failures: Consecutive failed or infeasible count that tripped it.
    :param int completion_sequence: Completion sequence at which the trip was observed.
    :param int trial_target: Accepted ``n_trials`` target to attach.
    :return JsonObject: The abort record.
    """
    streak = (
        "1 trial failed or was"
        if consecutive_failures == 1
        else f"{consecutive_failures} consecutive trials failed or were"
    )
    return {
        **_abort_record(
            policy="max_consecutive_failures",
            completion_sequence=completion_sequence,
            trial_target=trial_target,
            cause=(
                f"{streak} outside the bounds "
                f"(max_consecutive_failures={phase.max_consecutive_failures})"
            ),
        ),
        "threshold": phase.max_consecutive_failures,
        "consecutive_failures": consecutive_failures,
    }


def _standing_abort(
    phase: Phase, study: optuna.Study, policy_state: _PhasePolicyState
) -> tuple[JsonObject | None, bool]:
    """Return the recorded abort, else one replayed from the streak, and whether work may follow.

    :param Phase phase: The phase whose current ``n_trials`` and limit are judged.
    :param optuna.Study study: The phase's study.
    :param _PhasePolicyState policy_state: The study's replayed failure-policy state.
    :return tuple[JsonObject | None, bool]: The abort, or ``None`` when none stands, and whether
        new work may follow it.
    """
    abort = policy_state.abort
    if abort is None and policy_state.consecutive_failures < phase.max_consecutive_failures:
        return None, True
    draws = DrawHistory(study.get_trials(deepcopy=False))
    finished = len(draws.finished)
    target = draws.target(phase)
    if abort is None:
        if finished >= target:
            return None, True
        abort = _failure_policy_abort_record(
            phase,
            consecutive_failures=policy_state.consecutive_failures,
            completion_sequence=policy_state.max_sequence,
            trial_target=streak_target(phase, study, policy_state),
        )
    if _awaits_cleanup_recovery(study, abort):
        return abort, False
    streak = _tripped_streak(abort)
    # A raised n_trials whose remainder lapsed leaves no slot, so the abort still stands.
    retired = finished < target and (
        _target_raised(phase, abort)
        or (streak is not None and phase.max_consecutive_failures > streak)
    )
    return abort, retired


def streak_target(phase: Phase, study: optuna.Study, policy_state: _PhasePolicyState) -> int:
    """Return the ``n_trials`` past which a raise starts the failure count anew: the one the phase last launched a trainer under.

    A raise can follow a fix of a trainer that crashed, or ask for more measurements when none so far is inside the bounds. It answers no results that the settings do not read, since they read no other one either: the streak stands when it holds nothing else, or enough of them to stop the phase.

    :param Phase phase: The phase.
    :param optuna.Study study: Its study.
    :param _PhasePolicyState policy_state: The study's replayed failure-policy state.
    :return int: The target, the current one without a streak that a raise answers.
    """
    trials = study.get_trials(deepcopy=False)
    streak = [trials[number] for number in policy_state.streak]
    unread = sum(
        trial.state != optuna.trial.TrialState.COMPLETE and _trainer_finished(trial)
        for trial in streak
    )
    if unread == len(streak) or unread >= phase.max_consecutive_failures:
        return phase.n_trials
    launched = [trial for trial in trials if trial.datetime_start is not None]
    return left_target(phase, max(launched, key=_launched_at))


def _target_raised(phase: Phase, abort: Mapping[str, object]) -> bool:
    """Say whether the phase's ``n_trials`` is above the target a recorded abort stopped at.

    :param Phase phase: The phase whose current ``n_trials`` is judged.
    :param Mapping[str, object] abort: The recorded abort.
    :return bool: Whether the configured target retires the abort.
    """
    trial_target = abort["trial_target"]
    return isinstance(trial_target, int) and phase.n_trials > trial_target


@dataclass(frozen=True)
class _AcceptedPartialDecision:
    """Durable decision to select from an incomplete timed-out phase."""

    trial_target: int
    outcome_sequence: int
    finished_trials: int
    measured_trials: int
    """Finished trials that measured their values."""
    timeout_scope: str


def _at_accepted_partial_target(
    decision: _AcceptedPartialDecision | None, phase: Phase
) -> typing.TypeGuard[_AcceptedPartialDecision]:
    """Check whether a partial result was accepted at the phase's current target.

    Whether it still ends the phase also depends on its trials (:func:`phasesweep.engine.selection.accepted_partial`).

    :param _AcceptedPartialDecision | None decision: Recorded decision, if any.
    :param Phase phase: Phase whose current target and opt-in are judged.
    :return bool: Whether it was accepted at this target.
    """
    return (
        decision is not None
        and phase.allow_incomplete_on_timeout
        and phase.n_trials == decision.trial_target
    )


def _retire_partial_decision(study: optuna.Study) -> None:
    """Drop an accepted partial result that no longer ends the phase.

    :param optuna.Study study: The live study, or an in-memory copy.
    """
    if study.user_attrs.get(PHASE_DECISION_ATTR) is not None:
        study.set_user_attr(PHASE_DECISION_ATTR, None)


def _load_accepted_partial_decision(
    study: optuna.Study,
) -> _AcceptedPartialDecision | None:
    """Load a study's accepted timeout boundary.

    :param optuna.Study study: Study whose terminal phase decision is read.
    :raises StudySchemaMismatchError: The decision is malformed.
    :return _AcceptedPartialDecision | None: The decision, or ``None`` when absent.
    """
    raw = study.user_attrs.get(PHASE_DECISION_ATTR)
    if raw is None:
        return None
    try:
        fields = versioned_object(raw, record="the record", version=PHASE_DECISION_SCHEMA_VERSION)
    except ValueError as exc:
        raise _malformed_record(study, PHASE_DECISION_ATTR) from exc
    trial_target = fields.get("trial_target")
    outcome_sequence = fields.get("outcome_sequence")
    finished_trials = fields.get("finished_trials")
    measured_trials = fields.get("measured_trials")
    timeout_scope = fields.get("timeout_scope")
    if (
        fields.get("decision") != "accepted_partial_timeout"
        or type(trial_target) is not int
        or trial_target < 1
        or type(outcome_sequence) is not int
        or outcome_sequence < 0
        or type(finished_trials) is not int
        or finished_trials < 0
        or type(measured_trials) is not int
        or measured_trials < 0
        or measured_trials > finished_trials
        or timeout_scope not in ("phase", "run")
    ):
        raise _malformed_record(study, PHASE_DECISION_ATTR)
    return _AcceptedPartialDecision(
        trial_target=trial_target,
        outcome_sequence=outcome_sequence,
        finished_trials=finished_trials,
        measured_trials=measured_trials,
        timeout_scope=timeout_scope,
    )


def _record_accepted_partial_decision(
    study: optuna.Study,
    phase: Phase,
    *,
    outcome_sequence: int,
    finished_trials: int,
    measured_trials: int,
    timeout_scope: str,
) -> None:
    """Write the accepted timeout boundary.

    :param optuna.Study study: The study accepting the boundary.
    :param Phase phase: The phase, whose ``n_trials`` the boundary was accepted for.
    :param int outcome_sequence: The last completion sequence inside the boundary.
    :param int finished_trials: Finished trials inside the boundary.
    :param int measured_trials: COMPLETE trials inside the boundary.
    :param str timeout_scope: ``"phase"`` or ``"run"``, the deadline that stopped the phase.
    """
    study.set_user_attr(
        PHASE_DECISION_ATTR,
        {
            "schema_version": PHASE_DECISION_SCHEMA_VERSION,
            "decision": "accepted_partial_timeout",
            "trial_target": phase.n_trials,
            "outcome_sequence": outcome_sequence,
            "finished_trials": finished_trials,
            "measured_trials": measured_trials,
            "timeout_scope": timeout_scope,
        },
    )


def _load_recovery_boundary(study: optuna.Study) -> int:
    """Validate the study's recovery record.

    :param optuna.Study study: Study whose ``PHASE_RECOVERY_ATTR`` is read.
    :raises StudySchemaMismatchError: The record is malformed.
    :return int: The last completion sequence that no longer counts toward the failure limit, 0 without a record.
    """
    recovery = study.user_attrs.get(PHASE_RECOVERY_ATTR)
    if recovery is None:
        return 0
    try:
        fields = versioned_object(
            recovery, record="the record", version=PHASE_RECOVERY_SCHEMA_VERSION
        )
    except ValueError as exc:
        raise _malformed_record(study, PHASE_RECOVERY_ATTR) from exc
    boundary = fields.get("start_after_sequence")
    if type(boundary) is not int or boundary < 1:
        raise _malformed_record(study, PHASE_RECOVERY_ATTR)
    return boundary


def _recorded_outcome_events(
    study: optuna.Study,
) -> tuple[list[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]], int]:
    """Validate a study's durable outcomes and return them in completion order.

    :param optuna.Study study: Study whose recovery and outcome attrs are read.
    :return tuple[list[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]], int]: Outcomes
        with their trials by sequence, and the recovery boundary's sequence (0 without one).
    :raises StudySchemaMismatchError: A record is malformed, or sequences collide or run past.
    """
    recovery_boundary = _load_recovery_boundary(study)
    trials = study.get_trials(deepcopy=False)
    outcomes = _unique_trial_outcomes(study.study_name, trials)
    for trial in trials:
        if trial.state.is_finished() and trial.number not in outcomes:
            raise _malformed_record(study, TRIAL_OUTCOME_ATTR)
    by_number = {trial.number: trial for trial in trials}
    events = sorted(
        ((parsed, by_number[number]) for number, parsed in outcomes.items()),
        key=lambda event: event[0].sequence,
    )
    max_sequence = events[-1][0].sequence if events else 0
    if recovery_boundary > max_sequence:
        raise _malformed_record(study, PHASE_RECOVERY_ATTR)
    return events, recovery_boundary


def _recorded_outcome_sequence(study: optuna.Study) -> int:
    """Return the highest completion sequence a study's validated outcomes record.

    :param optuna.Study study: Study whose outcomes are read.
    :return int: The highest sequence, 0 without outcomes.
    :raises StudySchemaMismatchError: The durable outcomes are malformed.
    """
    events, _ = _recorded_outcome_events(study)
    return events[-1][0].sequence if events else 0


def _load_phase_policy_state(study: optuna.Study, experiment: Experiment) -> _PhasePolicyState:
    """Reconstruct the consecutive-failure state from durable outcomes under the current bounds.

    :param optuna.Study study: Study whose recovery and outcome attrs are read.
    :param Experiment experiment: Config supplying the current bounds.
    :return _PhasePolicyState: Highest sequence, failure count since the boundary, standing abort.
    :raises StudySchemaMismatchError: A record is malformed, or sequences collide or run past.
    """
    events, recovery_boundary = _recorded_outcome_events(study)
    return _replay_outcome_events(
        events, recovery_boundary, experiment, measured=_has_measurement(events)
    )


def _has_measurement(
    events: Sequence[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]],
) -> bool:
    """Detect a measurement as soon as its outcome is durable, before Optuna tells it COMPLETE.

    :param Sequence[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]] events: Ordered outcomes.
    :return bool: Whether an outcome measured a value, including one outside the bounds.
    """
    return any(parsed.outcome == "success" for parsed, _ in events)


def _replay_outcome_events(
    events: Sequence[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]],
    recovery_boundary: int,
    experiment: Experiment,
    *,
    measured: bool,
) -> _PhasePolicyState:
    """Replay failure decisions after accounting for released checkpoint reruns.

    :param Sequence[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]] events: Ordered outcomes.
    :param int recovery_boundary: The last sequence excluded by a recovery decision.
    :param Experiment experiment: Config supplying the current bounds.
    :param bool measured: Whether a measurement has released empty reruns.
    :return _PhasePolicyState: Failure count and the first abort whose streak still holds.
    """
    max_sequence = events[-1][0].sequence if events else 0

    consecutive_failures = 0
    streak: list[int] = []
    abort: JsonObject | None = None
    abort_streak: tuple[int, ...] = ()
    for parsed, trial in events:
        if parsed.sequence <= recovery_boundary:
            continue
        previous = consecutive_failures
        consecutive_failures = _next_consecutive_failures(
            previous,
            _counted_outcome(parsed.outcome, parsed.metric, trial, experiment, measured=measured),
        )
        if consecutive_failures > previous:
            streak.append(trial.number)
        elif consecutive_failures == 0:
            streak.clear()
        recorded_abort = parsed.abort
        tripped = None if recorded_abort is None else _tripped_streak(recorded_abort)
        if (
            abort is None
            and recorded_abort is not None
            and (tripped is None or consecutive_failures >= tripped)
        ):
            abort = recorded_abort
            abort_streak = tuple(streak)

    return _PhasePolicyState(
        max_sequence=max_sequence,
        consecutive_failures=consecutive_failures,
        abort=abort,
        streak=tuple(streak) if abort is None else abort_streak,
    )


def _outcome_with_abort(
    phase: Phase,
    experiment: Experiment,
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    outcome: str,
    *,
    metric: float | None = None,
    cause: str | None = None,
    fatal_policy: str | None = None,
) -> JsonObject:
    """Allocate a completion sequence and attach the abort this outcome trips.

    :param Phase phase: Phase whose failure limit applies.
    :param Experiment experiment: Config supplying the bounds under which the outcome was read.
    :param optuna.Study study: Study whose outcomes precede this one.
    :param optuna.trial.FrozenTrial trial: Settling trial, with its evidence attributes.
    :param str outcome: Terminal outcome.
    :param float | None metric: Measured value for a success.
    :param str | None cause: Failure explanation, when present.
    :param str | None fatal_policy: Fatal error policy, when present.
    :return JsonObject: The outcome and any abort to write together.
    """
    events, recovery_boundary = _recorded_outcome_events(study)
    measured = outcome == "success" or _has_measurement(events)
    state = _replay_outcome_events(events, recovery_boundary, experiment, measured=measured)
    if not measured and state.abort is not None:
        # A parallel worker can trip a streak on its own while an empty rerun holds the stop.
        # Record that abort too, so it survives if another worker releases the empty rerun.
        measured = True
        state = _replay_outcome_events(events, recovery_boundary, experiment, measured=True)
    counted = _counted_outcome(outcome, metric, trial, experiment, measured=measured)
    abort = _abort_decision(
        phase,
        trial.number,
        counted,
        completion_sequence=state.max_sequence,
        consecutive_failures=state.consecutive_failures,
        abort_recorded=state.abort is not None,
        cause=cause,
        fatal_policy=fatal_policy,
    )
    return _trial_outcome_payload(
        state.max_sequence + 1,
        outcome,
        metric=metric,
        cause=cause,
        policy=fatal_policy,
        abort=abort,
    )


def _record_recovery_boundary(study: optuna.Study, phase: Phase, upto: int | None = None) -> None:
    """Start the failure count anew: no outcome up to the recorded boundary counts, nor does an abort recorded with one.

    :param optuna.Study study: Study whose recovery boundary is written.
    :param Phase phase: Phase whose ``n_trials`` the recovery runs toward.
    :param int | None upto: The last outcome that stops counting, defaults to the last recorded one.
    :raises StudySchemaMismatchError: The study's durable failure-policy state is malformed.
    """
    max_sequence = _recorded_outcome_sequence(study)
    study.set_user_attr(
        PHASE_RECOVERY_ATTR,
        {
            "schema_version": PHASE_RECOVERY_SCHEMA_VERSION,
            "start_after_sequence": max_sequence if upto is None else upto,
            "trial_target": phase.n_trials,
        },
    )


def _validate_study_schema(study: optuna.Study) -> None:
    """Validate the study's schema stamp and failure-policy state.

    :param optuna.Study study: Study whose durable schema attr and policy state are checked.
    :raises StudySchemaMismatchError: The schema is unsupported or the policy state malformed.
    """
    version = study.user_attrs.get(STUDY_SCHEMA_ATTR)
    refuse_unsupported_schemas(
        [(study.study_name, version, bool(study.get_trials(deepcopy=False)))]
    )
    if version is not None:
        _recorded_outcome_events(study)


def _validate_study_direction(
    study: optuna.Study,
    goal: Literal["minimize", "maximize"],
) -> None:
    """Require the stored objective direction to match the config.

    :param optuna.Study study: Existing or newly created single-objective study.
    :param Literal goal: Direction required by the experiment metric.
    :raises StudySchemaMismatchError: The stored direction does not match ``goal``.
    """
    expected = (
        optuna.study.StudyDirection.MINIMIZE
        if goal == "minimize"
        else optuna.study.StudyDirection.MAXIMIZE
    )
    if study.directions == [expected]:
        return
    # A study's name follows the goal, so a changed goal addresses another study.
    raise StudySchemaMismatchError(
        f"Study {study.study_name!r} holds records this PhaseSweep cannot use."
    )


def _checked_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending,
) -> AdoptionPlan | None:
    """Project what a study adopts, and refuse one that would mix trainer environments.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param optuna.Study study: The addressed study, after recovery or its projection.
    :param Sequence[optuna.Study] others: The phase's eligible siblings from :func:`phasesweep.engine.reread.reusable_studies`, oldest first.
    :param Lending lending: What other phases trained for the phase.
    :raises StudyFingerprintMismatchError: The projected study mixes two trainer environments.
    :return AdoptionPlan | None: The projection, if the study has compatible kept attempts.
    """
    from phasesweep.engine.adoption_plan import plan_adoption

    plan = plan_adoption(
        experiment,
        phase,
        inherited,
        study,
        others,
        study_name=study.study_name,
        lending=lending,
    )
    if plan is not None:
        validate_adopted_environment(experiment, phase, plan, launching=plan.least_launches > 0)
    return plan


def validate_recorded_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    study: optuna.Study,
    siblings: Sequence[optuna.Study],
    pool: TrainingPool,
) -> AdoptionPlan | None:
    """Check a study before its phase starts, with what the phase takes from the others: the one judgement for a run, a dry run and ``status``.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param optuna.Study study: The addressed study, or an empty one.
    :param Sequence[optuna.Study] siblings: Every study of the phase.
    :param TrainingPool pool: What the experiment trained.
    :raises StudyFingerprintMismatchError: The projected study mixes two trainer environments.
    :return AdoptionPlan | None: The projection, if the study has compatible kept attempts.
    """
    from phasesweep.engine.reread import reusable_studies

    others, environment = reusable_studies(experiment, phase, inherited, study, siblings)
    lending = lend(experiment, phase, inherited, pool, environment)
    return _checked_adoption(experiment, phase, inherited, study, others, lending)


def validate_adopted_environment(
    experiment: Experiment, phase: Phase, plan: AdoptionPlan, *, launching: bool = False
) -> None:
    """Refuse to add kept or taken trials to a study whose trials ran under another trainer environment.

    Kept trials can fill the whole target, and then no launch compares environments before the
    study is ranked. A study whose trials all share one environment is only replayed, so it passes
    whatever this invocation composes. A phase that also launches is judged as the launch will be,
    before a row is written for a run that ends in its refusal.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: The phase.
    :param AdoptionPlan plan: The projection of the study with the trials it would add.
    :param bool launching: Whether the run goes on to launch trials, defaults to False.
    :raises StudyFingerprintMismatchError: The trials ran under more than one environment, or a
        launch would.
    """
    if plan.taken or plan.whole_run.total:
        identity = _environment_identity(experiment, phase.name, require_wandb_online=False)
        _validate_environment_cohort(
            plan.complete,
            phase,
            identity,
            plan.later,
            root=_experiment_dir(experiment),
            launching=launching,
        )


def _allocated_generations(study: optuna.Study) -> list[str]:
    """Return the generations whose runs launched trials into a study.

    :param optuna.Study study: Study holding the allocation context.
    :return list[str]: The generation IDs, oldest first.
    """
    try:
        generations = versioned_object(
            study.user_attrs.get(_ALLOCATION_CONTEXT_ATTR),
            record="the allocation context",
            version=ALLOCATION_CONTEXT_SCHEMA_VERSION,
        ).get("generations")
    except ValueError:
        return []
    if not isinstance(generations, list):
        return []
    return [generation for generation in generations if isinstance(generation, str)]


def _record_allocation_context(study: optuna.Study, *, generation_id: str) -> None:
    """Persist the generation before Optuna allocates one of its trials.

    :param optuna.Study study: Study about to allocate work.
    :param str generation_id: Generation that owns the pending allocation.
    """
    study.set_user_attr(
        _ALLOCATION_CONTEXT_ATTR,
        {
            "schema_version": ALLOCATION_CONTEXT_SCHEMA_VERSION,
            "generations": [*_allocated_generations(study), generation_id],
        },
    )


def _scheduled_reruns(
    draws: DrawHistory,
    phase: Phase | None,
    *,
    after_undrawn: bool = False,
) -> list[optuna.trial.FrozenTrial]:
    """Return the trials a run reruns before any new draw and has not yet queued.

    Interrupted trials whose draw nothing measured come first, those of a draw no trial finished
    before a failure's retries, in trial-number order, then retried failures (:func:`_failed_draws`). A failure is retried in its draw position, so under seeded random with
    ``repeats`` the retry takes the failed member's place in its incomplete group.

    :param DrawHistory draws: Every trial of one study.
    :param Phase | None phase: Phase whose target may retry a failed trial, or ``None`` for
        interrupted trials only.
    :param bool after_undrawn: Also count the retries of failures, interrupted ones among them, which wait until a finite search has drawn every cell it will.
    :return list[optuna.trial.FrozenTrial]: The trials to rerun, in scheduling order.
    """
    trials = draws.trials
    sources = _unreplaced_attempts(trials, interrupted=True)
    if sources:
        positions = draws.positions
        sources = sorted(
            (trial for trial in sources if positions[trial.number] not in draws.measured),
            key=lambda trial: (positions[trial.number] in draws.tries, trial.number),
        )
    if phase is None:
        return sources
    undrawn = draws.undrawn(phase)
    cells = draws.cells(phase)
    if undrawn and not after_undrawn and distinct_trials(phase) is not None:
        if not draws_whole_groups(phase):
            # A retry that was interrupted waits as well. A new group starts only behind it.
            sources = [row for row in sources if draws.positions[row.number] not in draws.tries]
        return sources
    if cells is not None and phase.n_trials <= cells:
        return sources
    waiting = sum(trial.state == optuna.trial.TrialState.WAITING for trial in trials)
    finished = len(draws.finished)
    slots = max(0, phase.n_trials - finished - len(sources) - waiting - undrawn)
    if not slots:
        return sources
    failed = _failed_draws(phase, draws)
    if cells is None:
        # Give a timeout one retry under a higher limit. Repeated failures would
        # otherwise consume every raise in a search with new values left to draw.
        reopened = draws.reopened(phase)
        failed = [
            trial
            for trial in failed
            if draws.positions[trial.number] in reopened
            and draws.tries[draws.positions[trial.number]] == 1
            and _failure_reason_starts(trial, TIMEOUT_REASON_PREFIX)
        ]
    return [*sources, *failed[:slots]]


def _rerun_slots(
    trials: Sequence[optuna.trial.FrozenTrial], phase: Phase | None
) -> list[optuna.trial.FrozenTrial]:
    """Return the rows whose reruns a phase's next run launches, in launch order.

    As in :func:`phasesweep.engine.reread.next_slot`, the interrupted draws that no trial finished launch first, then queued reruns in trial-number order, then the others that :func:`_scheduled_reruns` owes. Each spends one trial of the target. A rerun past the remaining target stays queued or owed until a raised target reaches it.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Phase | None phase: Phase whose remaining target bounds the slots and may retry a
        failed trial, or ``None`` for every interrupted trial owed a rerun.
    :return list[optuna.trial.FrozenTrial]: Each queued WAITING rerun, then each source owed one.
    """
    queued = [
        trial
        for trial in trials
        if trial.state == optuna.trial.TrialState.WAITING and RERUN_OF_ATTR in trial.user_attrs
    ]
    draws = DrawHistory(trials)
    owed = _scheduled_reruns(draws, phase, after_undrawn=True)
    first = sum(draws.positions[row.number] not in draws.tries for row in owed)
    slots = [*owed[:first], *queued, *owed[first:]]
    if phase is None:
        return slots
    return slots[: draws.budget(phase).remaining]


def _pending_reruns(
    study: optuna.Study,
    phase: Phase,
    root: Path,
    later: Sequence[optuna.trial.FrozenTrial] = (),
) -> list[optuna.trial.FrozenTrial]:
    """Return the trials a phase's next run launches again and reports as reruns, in launch order.

    The slots of trials stopped before launch run as ordinary trials, so they are left out.

    :param optuna.Study study: Study holding the trials and grid history.
    :param Phase phase: Phase whose slots :func:`_rerun_slots` gives.
    :param Path root: The artifact root where the tree is now.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the study takes after a launch, whose reruns need none.
    :return list[optuna.trial.FrozenTrial]: The launched trial that each of its reruns repeats.
    """
    filled = {row.user_attrs.get(RERUN_OF_ATTR) for row in later}
    trials = study.get_trials(deepcopy=False)
    by_number = {trial.number: trial for trial in trials}
    sources = [
        _rerun_source(by_number, row, root)
        if row.state == optuna.trial.TrialState.WAITING or _stopped_before_launch(row, root)
        else row.number
        for row in _rerun_slots(trials, phase)
        if row.number not in filled
    ]
    return [by_number[number] for number in sources if number is not None]


def _settled_trial_count(study: optuna.Study) -> int:
    """Count the trials a launch pass settled: finished, or owed a rerun in a fresh directory.

    :param optuna.Study study: Study holding the trials.
    :return int: Finished trials and those marked with ``LEFT_NOTHING_TO_SCORE_ATTR``.
    """
    trials = study.get_trials(deepcopy=False)
    marked = {t.number for t in trials if t.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True}
    return len(marked | {trial.number for trial in _finished_trials(trials)})


def _failed_draws(phase: Phase, draws: DrawHistory) -> list[optuna.trial.FrozenTrial]:
    """Return one standing failure per input in retry order.

    A settled draw (:meth:`phasesweep.engine.optuna.DrawHistory.settled`) is owed none.

    The draw tried least goes first, so one that always fails cannot take every slot. Among equals a trainer that finished waits for those that did
    not: its result is on disk, where corrected settings read it.

    :param Phase phase: Phase whose ``n_trials`` pays for the retries.
    :param DrawHistory draws: Every trial of its study.
    :return list[optuna.trial.FrozenTrial]: The failed standing attempts, in retry order.
    """
    positions = draws.positions
    cell = draws.cell if distinct_trials(phase) is not None else int
    settled = {cell(position) for position in draws.settled(phase)}
    # A grid can inherit independent draws at one input from a continuous search.
    failed = {
        cell(positions[trial.number]): trial
        for trial in standing_repeat_attempts(draws.trials)
        if _trial_run_state(trial) == "FAIL"
    }
    return sorted(
        (trial for position, trial in failed.items() if position not in settled),
        key=lambda trial: (
            draws.tries[positions[trial.number]],
            _trainer_finished(trial),
            trial.number,
        ),
    )


def _tripped_streak(abort: Mapping[str, object]) -> int | None:
    """Return the consecutive-failure count a streak abort recorded.

    :param Mapping[str, object] abort: A recorded abort.
    :return int | None: The count when ``max_consecutive_failures`` tripped, else ``None``.
    """
    if abort.get("policy") != "max_consecutive_failures":
        return None
    streak = abort.get("consecutive_failures")
    return streak if type(streak) is int else None


def _streak_outside_bounds(
    experiment: Experiment, study: optuna.Study, abort: Mapping[str, object]
) -> bool:
    """Say whether a failure streak stopped a phase and measured every trial, so only outside the bounds.

    :param Experiment experiment: Config whose bounds the streak is replayed under.
    :param optuna.Study study: The phase's study.
    :param Mapping[str, object] abort: The standing abort, recorded or replayed.
    :return bool: Whether the abort is a streak's and none of its trials failed.
    """
    if _tripped_streak(abort) is None:
        return False
    trials = {trial.number: trial for trial in study.get_trials(deepcopy=False)}
    return all(
        trials[number].state == optuna.trial.TrialState.COMPLETE
        for number in _load_phase_policy_state(study, experiment).streak
    )


def _awaits_cleanup_recovery(study: optuna.Study, abort: Mapping[str, object]) -> bool:
    """Say whether an unsafe-cleanup abort still waits for its cleanup recovery.

    :param optuna.Study study: Study whose cleanup recovery ledger and trials are read.
    :param Mapping[str, object] abort: The recorded abort.
    :return bool: Whether the abort's policy is ``unsafe_process_cleanup`` and a terminal
        trial still lacks confirmed cleanup.
    """
    return abort.get("policy") == "unsafe_process_cleanup" and bool(
        _cleanup_uncertain_trials(study, study.get_trials(deepcopy=False))
    )


class _RaisedTarget(NamedTuple):
    """The raised ``n_trials`` that a text about a stopped or finished phase names."""

    n_trials: int
    #: How many of the results the phase lacks a run at it launches.
    missing: int


def _covering_target(phase: Phase, draws: DrawHistory, done: Collection[int]) -> int | None:
    """Return the ``n_trials`` with a slot for each result a finite search space or fixed configuration lacks.

    It lacks what its target asked for: every cell, or as many of them as its ``n_trials``.

    :param Phase phase: A phase with a finite number of distinct trials.
    :param DrawHistory draws: Draws of the stopped study.
    :param Collection[int] done: The draw positions that have a result.
    :return int | None: The target, or ``None`` when no result is missing.
    """
    distinct = distinct_trials(phase)
    assert distinct is not None  # The caller names a finite phase.
    missing = min(distinct, phase.n_trials) - draws.covered(done)
    return len(draws.finished) + missing if missing > 0 else None


def _retrying_target(
    phase: Phase,
    draws: DrawHistory,
    abort: Mapping[str, object] | None,
    done: AbstractSet[int],
    covering: int,
) -> int:
    """Return the lowest raised ``n_trials`` that launches a trial for each result a phase lacks.

    New draws use up a raise before it opens a failed one again (:meth:`phasesweep.engine.optuna.DrawHistory.settled`), so a slot for each missing result can be too few.

    :param Phase phase: A phase with a finite number of distinct trials.
    :param DrawHistory draws: Draws of the stopped study.
    :param Mapping[str, object] | None abort: The standing abort, if one stopped the phase.
    :param AbstractSet[int] done: The draw positions that have a result, every measured one among them.
    :param int covering: The target with a slot for each missing result (:func:`_covering_target`).
    :return int: The target.
    """
    distinct = distinct_trials(phase)
    assert distinct is not None  # The caller names a finite phase.
    closed = distinct - (covering - len(draws.finished))
    target = max(covering, _lowest_raise(phase, abort))
    while (
        draws.covered(draws.settled(phase.model_copy(update={"n_trials": target})) | done) > closed
    ):
        target += 1
    return target


def _lowest_raise(phase: Phase, abort: Mapping[str, object] | None) -> int:
    """Return the lowest ``n_trials`` above the config's and the one an abort stopped at (:func:`_target_raised`).

    :param Phase phase: The phase.
    :param Mapping[str, object] | None abort: The standing abort, if one stopped the phase.
    :return int: The target.
    """
    stopped_at = 0 if abort is None else abort["trial_target"]
    assert isinstance(stopped_at, int)  # an abort, recorded or replayed, names its target
    return max(phase.n_trials, stopped_at) + 1


def _continuous_result_goal(phase: Phase, draws: DrawHistory, borrowed: AbstractSet[int]) -> int:
    """Recover the requested coverage of a continuous search whose own trials lack scores.

    Raises that only make room for missing results leave the goal alone. A larger raise sets a
    new goal. Each finished attempt spends a slot, and measured borrowed draws count toward the goal.

    :param Phase phase: The phase and its current target.
    :param DrawHistory draws: Finished attempts in trial order, including borrowed ones.
    :param AbstractSet[int] borrowed: Trial numbers supplied by other phases.
    :return int: The requested result count.
    """
    previous: int | None = None
    requested = phase.n_trials
    measured: set[int] = set()
    for spent, trial in enumerate(draws.finished):
        if trial.number in borrowed:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                measured.add(draws.positions[trial.number])
            continue
        target = _launch_target(phase, trial)
        if previous is None:
            requested = target
        elif target != previous:
            recovery = max(previous + 1, spent + requested - len(measured))
            if target > recovery or target < requested:
                requested = target
        previous = target
    return min(phase.n_trials, requested)


def _raised_target(
    phase: Phase,
    study: optuna.Study,
    draws: DrawHistory,
    abort: Mapping[str, object] | None,
) -> _RaisedTarget | None:
    """Return the raised ``n_trials`` that a stopped or finished phase without a winner needs.

    A finite search space or fixed configuration that lacks results needs a slot for each
    (:func:`_covering_target`). A smaller raise launches too, and can then publish a winner chosen
    without the values it left out, which later phases train on. A continuous search whose trainers
    yielded no scores still needs its requested number of results, including any it took.
    Otherwise suggest the next draw or whole repeat group. Every raise passes the target an
    abort stopped at (:func:`_target_raised`).

    :param Phase phase: The phase.
    :param optuna.Study study: Its study, identifying which results another phase supplied.
    :param DrawHistory draws: Draws of the stopped study.
    :param Mapping[str, object] | None abort: The standing abort, if one stopped the phase.
    :return _RaisedTarget | None: The target, or ``None`` when every configuration was measured, so
        no raise launches a trial.
    """
    lowest = _lowest_raise(phase, abort)
    finished = len(draws.finished)
    distinct = distinct_trials(phase)
    measured = draws.measured
    if distinct is not None and draws.covered(measured) >= distinct:
        return None
    if distinct is None and phase.repeats is None:
        borrowed = borrowed_rows(study)
        own = [trial for trial in draws.finished if trial.number not in borrowed]
        if own and all(trial.state != optuna.trial.TrialState.COMPLETE for trial in own):
            requested = _continuous_result_goal(phase, draws, borrowed)
            missing = requested - len(measured)
            if missing > draws.budget(phase).remaining:
                target = max(lowest, finished + missing)
                return _RaisedTarget(target, target - finished)
    if distinct is None or draws_whole_groups(phase):
        raises = (phase.model_copy(update={"n_trials": n}) for n in itertools.count(lowest))
        launching = next(raised for raised in raises if draws.target(raised) > finished)
        return _RaisedTarget(launching.n_trials, 0)
    covering = _covering_target(phase, draws, measured)
    if covering is not None:
        named = _retrying_target(phase, draws, abort, measured, covering)
        raised = phase.model_copy(update={"n_trials": named})
        return _RaisedTarget(named, draws.target(raised) - finished)
    return _RaisedTarget(max(lowest, finished + 1), 0)


def _corrected_bound(trials: str) -> str:
    """Say what a corrected ``metric.min``, ``metric.max`` or constraint bound does with measured trials.

    :param str trials: The trials, as the text refers to them.
    :return str: The end of a sentence that starts with an article.
    """
    return f"corrected bound judges {trials} again without retraining."


def _ending_trials(
    experiment: Experiment,
    study: optuna.Study,
    draws: DrawHistory,
    abort: Mapping[str, object] | None,
) -> list[optuna.trial.FrozenTrial]:
    """Return the trials whose outcomes stopped a phase or left it without a winner.

    :param Experiment experiment: Config whose bounds the streak is replayed under.
    :param optuna.Study study: The phase's study.
    :param DrawHistory draws: Draws of the stopped study.
    :param Mapping[str, object] | None abort: The standing abort, or ``None`` when the phase
        reached its target.
    :return list[optuna.trial.FrozenTrial]: The failure streak and the results refused before it,
        which corrected settings read too, or every finished trial at the target; none for a phase
        stopped on an error, which no trial's outcome explains.
    """
    finished = draws.finished
    if abort is None:
        return finished
    if _tripped_streak(abort) is None:
        return []
    streak = _load_phase_policy_state(study, experiment).streak
    return [
        trial
        for trial in finished
        if trial.number in streak
        or (_trainer_finished(trial) and draws.positions[trial.number] not in draws.measured)
    ]


def _unread_results(ended: Sequence[optuna.trial.FrozenTrial]) -> str:
    """Say that trainers finished whose results the settings may have misread.

    The recorded failure does not say whether the settings are wrong (a mistyped key) or the result
    is (a gate it misses, a NaN). Reading again costs no training in either case, while a raised
    ``n_trials`` trains trials that wrong settings fail too.

    :param Sequence[optuna.trial.FrozenTrial] ended: The trials that ended the phase
        (:func:`_ending_trials`), one of which failed after its trainer finished.
    :return str: The sentence.
    """
    finished = sum(map(_trainer_finished, ended))
    if finished < len(ended):
        trainers = f"{finished} of {len(ended)} trainers"
    else:
        trainers = "The trainer" if finished == 1 else f"All {finished} trainers"
    return (
        f"{trainers} finished; corrected metric, constraint or gate settings read "
        f"{'its result' if finished == 1 else 'their results'} again without retraining."
    )


def with_next_launch(
    text: str,
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    abort: Mapping[str, object] | None,
) -> str:
    """Close a text about an aborted phase or missing results with what lets it continue.

    The live stop, the refusal of a later run, the dry run, ``status`` and MCP all give the same
    text, and add nothing when the reader has to do nothing or the phase has no trial left to launch.

    :param str text: The sentences that say what happened to the phase.
    :param Experiment experiment: Config whose storage and bounds judge the recorded trials.
    :param Phase phase: The phase.
    :param optuna.Study study: Its study.
    :param Mapping[str, object] | None abort: The standing abort, or ``None`` at the target.
    :return str: The text and its closing sentence.
    """
    if not experiment.persistent:
        return f"{text} {STORAGE_NULL_KEEPS_NOTHING}."
    if abort is not None and _awaits_cleanup_recovery(study, abort):
        return text
    if abort is not None and _streak_outside_bounds(experiment, study, abort):
        one = _tripped_streak(abort) == 1
        return (
            f"{text} {'It was' if one else 'All of them were'} outside the bounds; "
            f"a {_corrected_bound('it' if one else 'them')}"
        )
    draws = DrawHistory(study.get_trials(deepcopy=False))
    finished = draws.finished
    stop = abort
    if abort is None:
        # A phase at its target reports no stop, but a raise has to pass the one its streak gives.
        more = phase.model_copy(update={"n_trials": max(phase.n_trials, len(finished)) + 1})
        state = _load_phase_policy_state(study, experiment)
        stop, launches = _standing_abort(more, study, state)
        stop = None if launches else stop
    raised = _raised_target(phase, study, draws, stop)
    if raised is not None:
        ended = _ending_trials(experiment, study, draws, abort)
        failed = [trial for trial in ended if trial.state == optuna.trial.TrialState.FAIL]
        key = f"phases[{phase.name}].n_trials"
        # A higher limit runs what the target has left, to which a raised n_trials adds a trial.
        remaining = draws.budget(phase).remaining
        streak = _tripped_streak(abort or {}) if remaining else None
        limit = f"phases[{phase.name}].max_consecutive_failures above {streak} runs the rest."
        timed_out = sum(_failure_reason_starts(trial, TIMEOUT_REASON_PREFIX) for trial in failed)
        if timed_out and timed_out == len(failed):
            text = f"{text} timeout_seconds_per_trial stopped every failed trial; raise it too."
        elif timed_out:
            text = (
                f"{text} {timed_out} of {len(failed)} failed trials timed out."
                " Raise timeout_seconds_per_trial too."
            )
        if any(_failure_reason_starts(trial, LOST_RUN_REASON_PREFIX) for trial in failed):
            text = (
                f"{text} Some results went with their MLflow runs; a score read earlier still "
                "counts under the settings that read it."
            )
        elif any(map(_trainer_finished, failed)):
            text = f"{text} {_unread_results(ended)}"
            # Prefer a target that only trains configurations a corrected read cannot recover.
            positions = draws.positions
            read = {positions[trial.number] for trial in finished if _trainer_finished(trial)}
            covering = (
                _covering_target(phase, draws, read)
                if raised.missing and distinct_trials(phase) is not None
                else None
            )
            if covering is not None and covering > phase.n_trials:
                named = _retrying_target(phase, draws, abort, read, covering)
                rest = phase.model_copy(update={"n_trials": named})
                again = [positions[each.number] in read for each in _failed_draws(rest, draws)]
                state = _load_phase_policy_state(study, experiment)
                launches = _standing_abort(rest, study, state)[1]
                if launches and again == sorted(again) and draws.target(rest) == covering:
                    return f"{text} {key}={named} runs the rest."
            unread_only = raised.missing > 0 and all(map(_trainer_finished, failed))
            if streak is not None:
                text = f"{text} If you can skip the failed values, {limit}"
                if not unread_only or raised.missing <= remaining:
                    return text
            if all(trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True for trial in ended):
                text = f"{text} If the settings are right, there is no result to read."
            elif unread_only and (abort is None or len(failed) == len(ended)):
                text = f"{text} If you fixed the trainer's output,"
            else:
                return text
        else:
            if can_restart_failed_training(draws.trials, _experiment_dir(experiment)):
                text = (
                    f"{text} If you correct trial_command, env, trainer_config or fixed_overrides, "
                    "use run --dry-run before raising n_trials. A fresh study needs no increase."
                )
            outside = sum(_trial_count_state(trial, experiment) == "INFEASIBLE" for trial in ended)
            if outside:
                judged = "it" if len(ended) == 1 else "them"
                if failed:
                    judged = f"the {outside} outside it"
                text = f"{text} A {_corrected_bound(judged)}"
            if streak is not None and not draws.measured and raised.missing > remaining:
                # The existing budget can still measure untried values after the trainer is fixed.
                after_fix = "Then" if timed_out == len(ended) else "After fixing the trainer,"
                text = (
                    f"{text} {after_fix} phases[{phase.name}].max_consecutive_failures"
                    f"={streak + 1} runs the {plural(remaining, 'remaining trial')}. For full coverage instead,"
                )
        if raised.missing:
            return f"{text} {key}={raised.n_trials} runs the {plural(raised.missing, 'missing result')}."
        if streak is not None:
            return f"{text} {limit}"
        return f"{text} It runs again once {key} is at least {raised.n_trials}."
    # Every configuration was measured, so the bounds alone withhold a winner. Only a streak is
    # judged again under other ones: any other abort stands under them.
    if abort is not None and _tripped_streak(abort) is None:
        return text
    return f"{text} A {_corrected_bound('it' if len(finished) == 1 else 'them')}"


def queue_rerun(study: optuna.Study, source: optuna.trial.FrozenTrial) -> None:
    """Queue one WAITING rerun of a trial.

    :param optuna.Study study: The study that holds the trial.
    :param optuna.trial.FrozenTrial source: The trial.
    """
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.WAITING,
            params=source.params,
            distributions=source.distributions,
            system_attrs=dict(source.system_attrs),
            user_attrs={RERUN_OF_ATTR: source.number},
        )
    )


def _record_reruns(study: optuna.Study, phase: Phase | None) -> list[int]:
    """Queue WAITING reruns for interrupted trials and the retries a raised target permits.

    Optuna launches them in trial-number order, so retries that an earlier run queued are queued again behind a draw that no trial finished.

    :param optuna.Study study: Study about to allocate work.
    :param Phase | None phase: Phase whose target above its draws may retry failed ones.
    :return list[int]: Newly queued trial numbers, interrupted sources first.
    """
    trials = study.get_trials(deepcopy=False)
    draws = DrawHistory(trials)
    sources = _scheduled_reruns(draws, phase)
    if sources and draws.positions[sources[0].number] not in draws.tries:
        for row in trials:
            if row.state == optuna.trial.TrialState.WAITING:
                _settle_waiting(study, row.number, "queued again behind a value no trial finished")
        trials = study.get_trials(deepcopy=False)
        sources = _scheduled_reruns(DrawHistory(trials), phase)
    first = len(trials)
    for source in sources:
        queue_rerun(study, source)
    if not sources:
        return []
    return [trial.number for trial in study.get_trials(deepcopy=False)[first:]]


def _verify_reached_identities(
    experiment: Experiment,
    studies: Mapping[str, Sequence[optuna.Study]],
    *,
    lineage: StudyLineage,
    from_phase: str | None,
    winners: Mapping[str, Winner],
    unresolved: Collection[str] = (),
) -> list[tuple[Phase, optuna.Study | None]]:
    """Check every training identity that does not depend on a result still to come.

    :param Experiment experiment: The requested run.
    :param Mapping[str, Sequence[optuna.Study]] studies: Recorded studies by phase.
    :param StudyLineage lineage: The study owners for this reading of the ledger.
    :param str | None from_phase: First phase the run executes, if specified.
    :param Mapping[str, Winner] winners: The parents' winners known so far, or stand-ins for them.
    :param Collection[str] unresolved: Phases whose study depends on a value one of those stand-ins holds, defaults to none.
    :raises StudyFingerprintMismatchError: A phase cannot continue under its new config.
    :return list[tuple[Phase, optuna.Study | None]]: Reached phases with recorded work and their addressed study, if open.
    """
    reached = []
    for _, phase in experiment.phases_from(from_phase):
        found = lineage.own(phase, studies.get(phase.name, ()))
        if phase.name in unresolved:
            refuse_changed_training(experiment, phase, None, found)
            continue
        if any(parent not in winners for parent in phase.inherits):
            # Only the replay distinguishes an open choice from a known new winner.
            continue
        inherited = _inherited_override_payload(phase, winners)
        study = study_named(found, lineage.phase_study_name(phase, inherited))
        if study is None or not study.get_trials(deepcopy=False):
            # A search edit can give the phase an empty address beside incompatible training.
            refuse_changed_training(experiment, phase, inherited, found)
        if study is not None:
            _verify_recorded_identity(study, experiment, phase)
        if found:
            reached.append((phase, study))
    return reached


def _reached_study_refusals(
    experiment: Experiment,
    checked: Mapping[str, Sequence[optuna.Study]],
    *,
    pool: TrainingPool,
    from_phase: str | None,
    winners: Mapping[str, Winner] | None = None,
    unresolved: Collection[str] = (),
) -> list[Exception]:
    """Check each reached study before any phase runs: identity, launch, then evidence.

    A changed config is returned alone, for the first study in phase order that recorded another.

    :param Experiment experiment: Current experiment config.
    :param Mapping[str, Sequence[optuna.Study]] checked: Every study of each phase that passed the
        direction and schema checks.
    :param TrainingPool pool: What the experiment trained, for adoption.
    :param str | None from_phase: Optional first phase a launch would execute.
    :param Mapping[str, Winner] | None winners: The parents' winners or stand-ins before recovery, if resolved.
    :param Collection[str] unresolved: Phases whose study depends on a value yet to be selected, defaults to none.
    :return list[Exception]: The refusals in phase order; empty when every study passes.
    """
    from phasesweep.engine.ledger import open_preview_study
    from phasesweep.engine.selection import effective_budget

    try:
        lineage = pool.lineage
        reached = _verify_reached_identities(
            experiment,
            checked,
            lineage=lineage,
            from_phase=from_phase,
            winners=winners or {},
            unresolved=unresolved,
        )
    except StudyFingerprintMismatchError as exc:
        return [exc]
    errors: list[Exception] = []
    for phase, study in reached:
        try:
            found = lineage.own(phase, checked[phase.name])
            inherited = _inherited_override_payload(phase, winners or {})
            if study is None:
                if winners is None:
                    continue
                # An edit can open a new address for an existing phase. Before recovery
                # can stop a trainer, project that phase's launches from its kept work.
                name = lineage.phase_study_name(phase, inherited)
                study = open_preview_study(experiment, phase, study_name=name)
            plan = validate_recorded_adoption(experiment, phase, inherited, study, found, pool)
            judged = study if plan is None else plan.failed
            needs_new_trials = effective_budget(
                judged, experiment, phase, for_launch=True
            ).remaining and (plan is None or plan.least_launches)
            if needs_new_trials:
                _launch_preflight(
                    experiment,
                    phase.name,
                    study if plan is None else plan.complete,
                    later=() if plan is None else plan.later,
                )
            _validate_selection_evidence(experiment, {phase.name: study})
        except Exception as exc:
            errors.append(exc)
    return errors
