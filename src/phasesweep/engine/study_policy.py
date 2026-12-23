"""Persisted study policy and continuation validation."""

from __future__ import annotations

import logging
import os
import re
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Literal, NamedTuple

import optuna

from phasesweep.config.models import (
    BASE_INHERITED_ENV,
    Experiment,
    Phase,
    looks_like_credential,
)
from phasesweep.config.search import (
    draws_whole_groups,
    grid_cardinality,
    phase_draws,
)
from phasesweep.engine.attempts import _cleanup_uncertain_trials, _settle_waiting
from phasesweep.engine.errors import (
    ExhaustedTarget,
    LaunchEnvironmentError,
    RetiringRaise,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    TrialTargetRefusedError,
)
from phasesweep.engine.evidence import _validate_selection_evidence
from phasesweep.engine.fingerprints import (
    _render_value,
    _verify_recorded_identity,
    capped_listing,
    phase_study_name,
)
from phasesweep.engine.grid_order import recorded_search_space
from phasesweep.engine.ledger import refuse_unsupported_schemas
from phasesweep.engine.optuna import (
    TargetRaise,
    _counted_outcome,
    _draw_positions,
    _held_retries,
    _measured_draw_positions,
    _target_raise,
    _trial_count_state,
    _trial_run_state,
    _trial_target,
    _undrawn_cells,
    _untried_draws,
    study_named,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import _warn_once
from phasesweep.engine.repeats import standing_repeat_attempts
from phasesweep.engine.state import (
    LEFT_NOTHING_TO_SCORE_ATTR,
    METRIC_EXTRACTOR_LABEL,
    PHASE_DECISION_ATTR,
    PHASE_RECOVERY_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    STUDY_SCHEMA_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
    _failure_reason_starts,
    _finished_trials,
    _malformed_record,
    _ParsedTrialOutcome,
    _recorded_identity,
    _rerun_source,
    _stopped_before_launch,
    _trainer_never_started,
    _trainer_seconds,
    _trial_interrupted,
    _unique_trial_outcomes,
    _unreplaced_attempts,
)
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    _environment_identity,
    _is_search_path,
    _missing_trainer_cwd,
    _shell_reported_signal,
    _unset_listed_names,
    unset_listed_sentence,
)
from phasesweep.errors import (
    REJUDGE_BOUNDS_STEP,
    RERUN_CLEANUP_RECOVERY,
    OperatorAction,
    grown_grid_step,
    new_configuration_step,
    restore_or_new_study,
    short_digest,
    timeout_step,
    unreadable_objective_step,
)
from phasesweep.formats import (
    ABORT_RECORD_SCHEMA_VERSION,
    ALLOCATION_CONTEXT_SCHEMA_VERSION,
    PHASE_DECISION_SCHEMA_VERSION,
    PHASE_RECOVERY_SCHEMA_VERSION,
)
from phasesweep.runtime.json import JsonObject, JsonValue, json_map, versioned_object
from phasesweep.runtime.process import TIMEOUT_REASON_PREFIX
from phasesweep.runtime.terminal import and_list, plural, shell_word

if typing.TYPE_CHECKING:
    from phasesweep.engine.adoption_plan import AdoptionPlan
    from phasesweep.engine.taking import Lending

log = logging.getLogger(__name__)

_ALLOCATION_CONTEXT_ATTR = "phasesweep_allocation_context"


@dataclass(frozen=True)
class _PhasePolicyState:
    """Failure-policy state reconstructed from durable per-trial outcomes."""

    max_sequence: int
    consecutive_failures: int
    abort: JsonObject | None
    """The first standing abort recorded after the recovery boundary, if any."""
    abort_streak: tuple[int, ...] = ()
    """Trial numbers of the failure streak that ended at ``abort``, in completion order."""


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
            cause=cause or f"trial {trial_number} hit a fatal objective error",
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
    :param str cause: Explanation the operator reads.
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
    return {
        **_abort_record(
            policy="max_consecutive_failures",
            completion_sequence=completion_sequence,
            trial_target=trial_target,
            cause=(
                f"{consecutive_failures} consecutive failed/infeasible trials reached "
                f"max_consecutive_failures={phase.max_consecutive_failures}."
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
    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    target = _trial_target(phase, trials)
    abort = policy_state.abort
    if abort is None:
        if finished >= target or (
            policy_state.consecutive_failures < phase.max_consecutive_failures
        ):
            return None, True
        abort = _failure_policy_abort_record(
            phase,
            consecutive_failures=policy_state.consecutive_failures,
            completion_sequence=policy_state.max_sequence,
            trial_target=_accepted_trial_target(study),
        )
    if _awaits_cleanup_recovery(study, abort):
        return abort, False
    streak = _tripped_streak(abort)
    # A raised n_trials whose remainder lapsed leaves no slot, so the abort still stands.
    retired = finished < target and (
        _target_raised(phase, abort)
        or (
            streak is not None
            and (phase.max_consecutive_failures > streak or _grew_once_tried(phase, study))
        )
    )
    return abort, retired


def _grew_once_tried(phase: Phase, study: optuna.Study) -> bool:
    """Say whether a grid gained values after every one it had was drawn, so its next draws are new work.

    :param Phase phase: The phase, whose search space may be larger than the study's.
    :param optuna.Study study: The phase's study.
    :return bool: Whether the draws fill an earlier grid of the study and leave the current one open.
    """
    trials = study.get_trials(deepcopy=False)
    record = _recorded_identity(study)
    if record is None or phase.sampler.type != "grid" or not _undrawn_cells(phase, trials):
        return False
    drawn = len(set(_draw_positions(trials).values()))
    return any(
        drawn
        == grid_cardinality(
            phase.model_copy(update={"search_space": recorded_search_space(entry["search_space"])})
        )
        for entry in record["search_spaces"]
    )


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
    grid_cells: int | None
    """The size of the grid it was accepted for, or ``None`` for another sampler."""


def _at_accepted_partial_target(
    decision: _AcceptedPartialDecision | None, phase: Phase
) -> typing.TypeGuard[_AcceptedPartialDecision]:
    """Check whether a partial result was accepted at the phase's current target.

    Whether it still ends the phase also depends on its trials (:func:`phasesweep.engine.selection.accepted_partial`).

    :param _AcceptedPartialDecision | None decision: Recorded decision, if any.
    :param Phase phase: Phase whose current target and opt-in are judged.
    :return bool: Whether it was accepted at this target, for a grid no value was added to since.
    """
    return (
        decision is not None
        and phase.n_trials == decision.trial_target
        and phase.allow_incomplete_on_timeout
        and (decision.grid_cells is None or grid_cardinality(phase) <= decision.grid_cells)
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
        raise _malformed_record(study, PHASE_DECISION_ATTR, str(exc)) from exc
    trial_target = fields.get("trial_target")
    outcome_sequence = fields.get("outcome_sequence")
    finished_trials = fields.get("finished_trials")
    measured_trials = fields.get("measured_trials")
    timeout_scope = fields.get("timeout_scope")
    grid_cells = fields.get("grid_cells")
    if (
        fields.get("decision") != "accepted_partial_timeout"
        or type(trial_target) is not int
        or trial_target < 1
        or type(outcome_sequence) is not int
        or outcome_sequence < 0
        or type(finished_trials) is not int
        or finished_trials < 0
        or finished_trials >= trial_target
        or type(measured_trials) is not int
        or measured_trials < 0
        or measured_trials > finished_trials
        or timeout_scope not in ("phase", "run")
        or not (grid_cells is None or (type(grid_cells) is int and grid_cells > 0))
    ):
        raise _malformed_record(study, PHASE_DECISION_ATTR, raw)
    return _AcceptedPartialDecision(
        trial_target=trial_target,
        outcome_sequence=outcome_sequence,
        finished_trials=finished_trials,
        measured_trials=measured_trials,
        timeout_scope=timeout_scope,
        grid_cells=grid_cells,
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
    :param Phase phase: The phase, whose ``n_trials`` and grid the boundary was accepted for.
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
            "grid_cells": grid_cardinality(phase) if phase.sampler.type == "grid" else None,
        },
    )


class _RecoveryRecord(NamedTuple):
    """A validated ``PHASE_RECOVERY_ATTR`` record."""

    start_after_sequence: int
    trial_target: int


def _load_recovery_record(study: optuna.Study) -> _RecoveryRecord | None:
    """Validate the study's recovery record.

    :param optuna.Study study: Study whose ``PHASE_RECOVERY_ATTR`` is read.
    :raises StudySchemaMismatchError: The record is malformed.
    :return _RecoveryRecord | None: The boundary and accepted target, or ``None`` if none.
    """
    recovery = study.user_attrs.get(PHASE_RECOVERY_ATTR)
    if recovery is None:
        return None
    try:
        fields = versioned_object(
            recovery, record="the record", version=PHASE_RECOVERY_SCHEMA_VERSION
        )
    except ValueError as exc:
        raise _malformed_record(study, PHASE_RECOVERY_ATTR, str(exc)) from exc
    start_after_sequence = fields.get("start_after_sequence")
    trial_target = fields.get("trial_target")
    if (
        type(start_after_sequence) is not int
        or start_after_sequence < 1
        or type(trial_target) is not int
        or trial_target < 1
    ):
        raise _malformed_record(study, PHASE_RECOVERY_ATTR, recovery)
    return _RecoveryRecord(start_after_sequence, trial_target)


def _recorded_outcome_events(
    study: optuna.Study,
) -> tuple[list[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]], int]:
    """Validate a study's durable outcomes and return them in completion order.

    :param optuna.Study study: Study whose recovery and outcome attrs are read.
    :return tuple[list[tuple[_ParsedTrialOutcome, optuna.trial.FrozenTrial]], int]: Outcomes
        with their trials by sequence, and the recovery boundary's sequence (0 without one).
    :raises StudySchemaMismatchError: A record is malformed, or sequences collide or run past.
    """
    recovery = _load_recovery_record(study)
    recovery_boundary = 0 if recovery is None else recovery.start_after_sequence

    trials = study.get_trials(deepcopy=False)
    outcomes = _unique_trial_outcomes(study.study_name, trials)
    for trial in trials:
        if trial.state.is_finished() and trial.number not in outcomes:
            raw = trial.user_attrs.get(TRIAL_OUTCOME_ATTR)
            raise _malformed_record(
                study, TRIAL_OUTCOME_ATTR, f"terminal trial {trial.number} holds {raw!r}"
            )
    by_number = {trial.number: trial for trial in trials}
    events = sorted(
        ((parsed, by_number[number]) for number, parsed in outcomes.items()),
        key=lambda event: event[0].sequence,
    )
    max_sequence = events[-1][0].sequence if events else 0
    if recovery_boundary > max_sequence:
        raise _malformed_record(
            study,
            PHASE_RECOVERY_ATTR,
            f"it starts after sequence {recovery_boundary}, past the last recorded "
            f"sequence {max_sequence}",
        )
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
            previous, _counted_outcome(parsed.outcome, parsed.metric, trial, experiment)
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
        abort_streak=abort_streak,
    )


def _record_recovery_boundary(study: optuna.Study, phase: Phase) -> None:
    """Record the boundary past a recovered abort and the raised ``phase.n_trials`` in one write.

    :param optuna.Study study: Study whose recovery boundary is written.
    :param Phase phase: Phase whose ``n_trials`` the recovery runs toward.
    :raises StudySchemaMismatchError: The study's durable failure-policy state is malformed.
    """
    max_sequence = _recorded_outcome_sequence(study)
    study.set_user_attr(
        PHASE_RECOVERY_ATTR,
        {
            "schema_version": PHASE_RECOVERY_SCHEMA_VERSION,
            "start_after_sequence": max_sequence,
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
    stored = ", ".join(direction.name.lower() for direction in study.directions)
    restorable = len(study.directions) == 1 and stored in ("minimize", "maximize")
    raise StudySchemaMismatchError(
        f"Study {study.study_name!r} optimizes {stored or 'no direction'}, but the config "
        f"requires {goal}.",
        remediation=restore_or_new_study(f"`metric.goal: {stored}`") if restorable else None,
    )


def _accepted_trial_target(study: optuna.Study) -> int:
    """Return the target a study's last launch ran toward, or more where its records hold more.

    A failure streak that only the current limit or bounds make an abort stopped at this target,
    and a config snapshot that covers it supplies a reading's bounds to prune.

    :param optuna.Study study: Study whose accepted trial target is read.
    :return int: The largest of the stored target attr, the recovery target and the finished count.
    :raises StudySchemaMismatchError: The stored target or the recovery record is malformed.
    """
    finished = len(_finished_trials(study.get_trials(deepcopy=False)))
    stored = study.user_attrs.get(TRIAL_TARGET_ATTR)
    if stored is not None and (type(stored) is not int or stored < 1):
        raise _malformed_record(study, TRIAL_TARGET_ATTR, stored)
    recovery = _load_recovery_record(study)
    return max(stored or 0, finished, 0 if recovery is None else recovery.trial_target)


def _trial_target_floor(
    study: optuna.Study, phase: Phase, experiment: Experiment
) -> tuple[int, str]:
    """Return the lowest ``n_trials`` the study's recorded state allows, and the reason.

    Finished trials stand, and so do the targets a recorded decision was taken at: the
    target that resumed the phase past an abort, and the target a standing abort stopped at,
    which only a higher one retires. A target a launch accepted but never reached records no
    decision, so a run after an interruption may lower it. Nor does an abort that only ended
    the retries, of a phase whose result stands or whose grid has grown since.

    :param optuna.Study study: Study whose recorded state is read.
    :param Phase phase: The phase.
    :param Experiment experiment: Config whose bounds judge whether a recorded streak abort stands.
    :return tuple[int, str]: The floor and what holds it, worded to follow the phase name.
    :raises StudySchemaMismatchError: The recovery record or the recorded outcomes are malformed.
    """
    from phasesweep.engine.selection import retries_ended

    finished = len(_finished_trials(study.get_trials(deepcopy=False)))
    floors = [(finished, f"already has {plural(finished, 'finished trial')}")]
    recovery = _load_recovery_record(study)
    if recovery is not None:
        resumed = recovery.trial_target
        floors.append((resumed, f"continued past an abort at n_trials={resumed}"))
    abort = _load_phase_policy_state(study, experiment).abort
    if (
        abort is not None
        and isinstance(stopped := abort["trial_target"], int)
        and not retries_ended(study, experiment, phase)
        and not _grew_once_tried(phase, study)
    ):
        floors.append((stopped, f"aborted at n_trials={stopped}"))
    # On a tie the finished count is the reason given: it is the one that cannot change.
    return max(floors, key=lambda floor: floor[0])


def _validate_trial_target(study: optuna.Study, phase: Phase, experiment: Experiment) -> None:
    """Reject a target the study's durable state does not allow.

    :param optuna.Study study: Existing study whose recorded target floor is checked.
    :param Phase phase: Phase config supplying the requested ``n_trials`` target.
    :param Experiment experiment: Config whose bounds judge the recorded abort.
    :raises TrialTargetRefusedError: The target is below the recorded floor or too low for the
        grid.
    """
    floor, reason = _trial_target_floor(study, phase, experiment)
    name = phase.name
    # Seeded random repeats draw the groups n_trials has room for, so only a grid can come short.
    grid = phase.sampler.type == "grid" and not phase.allow_partial_grid
    trials = study.get_trials(deepcopy=False)
    undrawn = _undrawn_cells(phase, trials) if grid else 0
    minimum = floor
    if undrawn:
        # A RUNNING attempt takes one slot whether it recovers as finished or owes a rerun.
        running = sum(trial.state == optuna.trial.TrialState.RUNNING for trial in trials)
        minimum = max(floor, _trials_before_undrawn(trials, phase) + running + undrawn)
    if phase.n_trials < floor:
        raise TrialTargetRefusedError(
            f"Phase {name!r} {reason}; the config requests n_trials={phase.n_trials}.",
            remediation=f"Set phases[{name}].n_trials to at least {minimum}.",
            phase=name,
            n_trials_at_least=minimum,
        )
    if phase.n_trials < minimum:
        raise TrialTargetRefusedError(
            f"Phase {name!r}: n_trials={phase.n_trials} leaves too few trials for "
            f"the enlarged grid's {plural(undrawn, 'undrawn cell')}.",
            remediation=f"Set phases[{name}].n_trials to at least {minimum}.",
            phase=name,
            n_trials_at_least=minimum,
        )


def _validate_recorded_adoption_target(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    study: optuna.Study,
    siblings: Sequence[optuna.Study],
    lending: Lending | None = None,
) -> AdoptionPlan | None:
    """Check an addressed study's target after projecting its kept attempts.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: Phase whose requested target is checked.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param optuna.Study study: The addressed study, after recovery or its projection.
    :param Sequence[optuna.Study] siblings: The phase's studies from the same ledger.
    :param Lending | None lending: An inherited parent's winner the phase is about to take,
        defaults to None.
    :raises TrialTargetRefusedError: The target does not fit the projected study.
    :raises StudyFingerprintMismatchError: The projected study mixes two trainer environments.
    :return AdoptionPlan | None: The projection, if the study has compatible kept attempts.
    """
    from phasesweep.engine.adoption_plan import plan_adoption

    plan = plan_adoption(
        experiment,
        phase,
        inherited,
        study,
        siblings,
        study_name=study.study_name,
        lending=lending,
    )
    _validate_trial_target(study if plan is None else plan.failed, phase, experiment)
    if plan is not None:
        validate_adopted_environment(experiment, phase, plan)
    return plan


def validate_adopted_environment(experiment: Experiment, phase: Phase, plan: AdoptionPlan) -> None:
    """Refuse to add kept or taken trials to a study whose trials ran under another trainer environment.

    Kept trials can fill the whole target, and then no launch compares environments before the
    study is ranked. A study whose trials all share one environment is only replayed, so it passes
    whatever this invocation composes.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: The phase.
    :param AdoptionPlan plan: The projection of the study with the trials it would add.
    :raises StudyFingerprintMismatchError: The trials ran under more than one environment.
    """
    if plan.taken or plan.whole_run.total:
        identity = _environment_identity(experiment, phase.name, require_wandb_online=False)
        _validate_environment_cohort(
            plan.complete,
            phase,
            identity,
            plan.later,
            root=_experiment_dir(experiment),
            launching=False,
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


def _retries_failures(phase: Phase) -> bool:
    """Say whether a raised target can rerun a failed trial of a phase in its directory.

    :param Phase phase: The phase.
    :return bool: ``True`` for a fixed configuration, a grid and seeded random with ``repeats``.
    """
    return not phase_draws(phase) or phase.sampler.type == "grid" or draws_whole_groups(phase)


def _scheduled_reruns(
    trials: Sequence[optuna.trial.FrozenTrial],
    phase: Phase | None,
    *,
    after_undrawn: bool = False,
) -> list[optuna.trial.FrozenTrial]:
    """Return the trials a run reruns before any new draw and has not yet queued.

    Interrupted trials whose draw nothing measured come first, those of a draw no trial finished
    before a failure's retries, then retried failures, each in trial-number order. A failure is retried in its draw position, so under seeded random with
    ``repeats`` the retry takes the failed member's place in its incomplete group.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Phase | None phase: Phase whose target may retry a failed fixed trial, grid cell or
        seeded random repeat member, or ``None`` for interrupted trials only.
    :param bool after_undrawn: Also count the grid retries that wait for undrawn cells.
    :return list[optuna.trial.FrozenTrial]: The trials to rerun, in scheduling order.
    """
    interrupted = _unreplaced_attempts(trials, interrupted=True)
    positions = _draw_positions(trials) if interrupted else {}
    measured = _measured_draw_positions(trials) if interrupted else set()
    tried = (
        {positions[trial.number] for trial in _finished_trials(trials)} if interrupted else set()
    )
    sources = sorted(
        (trial for trial in interrupted if positions[trial.number] not in measured),
        key=lambda trial: (positions[trial.number] in tried, trial.number),
    )
    if phase is None:
        return sources
    undrawn = _undrawn_cells(phase, trials)
    if phase.sampler.type == "grid":
        retries = phase.n_trials > grid_cardinality(phase)
        if undrawn and not after_undrawn:
            held = _held_retries(trials, phase)
            return [trial for trial in sources if trial.number not in held]
    else:
        retries = _retries_failures(phase)
    if not retries:
        return sources
    waiting = sum(trial.state == optuna.trial.TrialState.WAITING for trial in trials)
    finished = len(_finished_trials(trials))
    slots = max(0, phase.n_trials - finished - len(sources) - waiting - undrawn)
    return [*sources, *_failed_draws(trials)[:slots]]


def _rerun_slots(
    trials: Sequence[optuna.trial.FrozenTrial], phase: Phase | None
) -> list[optuna.trial.FrozenTrial]:
    """Return the rows whose reruns a phase's next run launches, in launch order.

    As in :func:`phasesweep.engine.reread.next_slot`, queued reruns launch first in trial-number
    order, then the reruns :func:`_scheduled_reruns` owes, and each spends one trial of the
    target. A grid's held retries come last, in what its undrawn cells leave. A rerun past the
    remaining target stays queued or owed until a raised target reaches it.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Phase | None phase: Phase whose remaining target bounds the slots and may retry a
        failed fixed trial or grid cell, or ``None`` for every interrupted trial owed a rerun.
    :return list[optuna.trial.FrozenTrial]: Each queued WAITING rerun, then each source owed one.
    """
    queued = [
        trial
        for trial in trials
        if trial.state == optuna.trial.TrialState.WAITING and RERUN_OF_ATTR in trial.user_attrs
    ]
    slots = [*queued, *_scheduled_reruns(trials, phase, after_undrawn=True)]
    if phase is None:
        return slots
    left = max(0, _trial_target(phase, trials) - len(_finished_trials(trials)))
    held = _held_retries(trials, phase)
    first = [row for row in slots if row.number not in held][:left]
    spare = max(0, left - len(first) - _undrawn_cells(phase, trials))
    return [*first, *[row for row in slots if row.number in held][:spare]]


def _trials_before_undrawn(trials: Sequence[optuna.trial.FrozenTrial], phase: Phase) -> int:
    """Count the trials of a grid's target that are spent or owed before its undrawn cells.

    A retry of a cell already tried waits for those cells (:func:`_held_retries`), so it claims none.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Phase phase: The grid phase.
    :return int: The finished trials and the reruns that launch before a new cell.
    """
    held = _held_retries(trials, phase)
    owed = sum(row.number not in held for row in _rerun_slots(trials, None))
    return len(_finished_trials(trials)) + owed


def _pending_rerun_count(
    study: optuna.Study, phase: Phase | None, *, named_in: Path | None = None
) -> int:
    """Count the reruns a phase's next run launches, from the slots :func:`_rerun_slots` gives.

    :param optuna.Study study: Study holding the trials and grid history.
    :param Phase | None phase: Phase whose remaining target bounds the count and may retry a
        failed fixed trial or grid cell, or ``None`` to count every interrupted trial owed a
        rerun.
    :param Path | None named_in: The artifact root where the tree is now, to count only the
        reruns reports name as reruns, leaving out the slots of trials stopped before launch,
        which run as ordinary trials; defaults to None, every slot the budget holds for a rerun.
    :return int: Reruns the next run that reaches the phase launches.
    """
    trials = study.get_trials(deepcopy=False)
    by_number = {trial.number: trial for trial in trials}
    return sum(
        1
        for row in _rerun_slots(trials, phase)
        if named_in is None
        or _rerun_source(by_number, row, named_in) is not None
        or (
            row.state != optuna.trial.TrialState.WAITING
            and not _stopped_before_launch(row, named_in)
        )
    )


def _settled_trial_count(study: optuna.Study) -> int:
    """Count the trials a launch pass settled: finished, or owed a rerun in a fresh directory.

    :param optuna.Study study: Study holding the trials.
    :return int: Finished trials plus trials marked with ``LEFT_NOTHING_TO_SCORE_ATTR``.
    """
    trials = study.get_trials(deepcopy=False)
    return len(_finished_trials(trials)) + sum(
        trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True for trial in trials
    )


def _failed_draws(
    trials: Sequence[optuna.trial.FrozenTrial],
) -> list[optuna.trial.FrozenTrial]:
    """Return each draw position's standing attempt when it failed, the retries a target owes.

    A grid cell's position is its ``grid_id``; a seeded random repeat member's position fixes
    its configuration slot and repeat value.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :return list[optuna.trial.FrozenTrial]: The failed standing attempts, by trial number.
    """
    return sorted(
        (t for t in standing_repeat_attempts(trials) if _trial_run_state(t) == "FAIL"),
        key=lambda trial: trial.number,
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


def _streak_trials_all_infeasible(study: optuna.Study, policy_state: _PhasePolicyState) -> bool:
    """Say whether a streak abort tripped on trials that all ended outside the bounds.

    Infeasible means a COMPLETE trial outside the metric bounds or constraints, not a FAIL.

    :param optuna.Study study: The phase's study.
    :param _PhasePolicyState policy_state: The study's replayed failure-policy state.
    :return bool: Whether its abort is a streak abort and none of the tripping trials failed.
    """
    if policy_state.abort is None or _tripped_streak(policy_state.abort) is None:
        return False
    trials = {trial.number: trial for trial in study.get_trials(deepcopy=False)}
    return all(
        trials[number].state == optuna.trial.TrialState.COMPLETE
        for number in policy_state.abort_streak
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


def _recovery_action(study: optuna.Study, abort: Mapping[str, object]) -> OperatorAction:
    """Name the operator step the recovery advice for ``abort`` leads with.

    :param optuna.Study study: The phase's study.
    :param Mapping[str, object] abort: The recorded abort.
    :return OperatorAction: Cleanup recovery while one is awaited, else a config change.
    """
    if _awaits_cleanup_recovery(study, abort):
        return OperatorAction.RUN_RECOVER_RUN
    return OperatorAction.FIX_CONFIG


class RaiseAnswer(NamedTuple):
    """What raising a failed phase's targets buys: the facts its failure carries."""

    #: The key whose raise retires the abort; ``None`` without one or when no raise buys a trial.
    retiring_raise: RetiringRaise | None
    #: The kind of target every draw of which was measured, so no raise buys a trial.
    exhausted_target: ExhaustedTarget | None
    #: The ``n_trials`` to raise to; ``None`` when any larger target runs trials or the raise
    #: that does is the failure limit.
    raised_n_trials: int | None


def _raise_answer(
    phase: Phase, trials: Sequence[optuna.trial.FrozenTrial], abort: Mapping[str, object] | None
) -> RaiseAnswer:
    """Say what a raise buys a failed phase: the one answer the advice and the MCP wording read.

    A raised ``n_trials`` retires any abort once it buys a trial. While the current target still
    leaves trials, a streak abort's own limit is the raise that runs exactly those, and any
    other abort is retired by the smallest raised ``n_trials``.

    :param Phase phase: Phase that failed.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :param Mapping[str, object] | None abort: The recorded abort, or ``None`` when none stopped
        the phase.
    :return RaiseAnswer: The retiring key, the exhausted kind and the target to raise to.
    """
    raised = _target_raise(phase, trials)
    if isinstance(raised, TargetRaise):
        return RaiseAnswer(None if abort is None else "n_trials", None, raised.to)
    if raised is not None:
        return RaiseAnswer(None, raised, None)
    if abort is None:
        return RaiseAnswer(None, None, None)
    if _tripped_streak(abort) is not None:
        return RaiseAnswer("max_consecutive_failures", None, None)
    return RaiseAnswer("n_trials", None, phase.n_trials + 1)


def _raised_target_step(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> str | None:
    """Name the raised ``n_trials`` that retries a phase's failed work or draws its next group, or say none does.

    :param Phase phase: Phase whose configured ``n_trials`` the step raises.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :return str | None: The step, lower case and period-ended; ``None`` when no raise buys a
        trial, because the current target still leaves some or every draw was measured.
    """
    raised = _target_raise(phase, trials)
    if not isinstance(raised, TargetRaise):
        return None
    name, target = phase.name, phase.n_trials
    if raised.to is None:
        return f"raise phases[{name}].n_trials above {target} and rerun."
    raise_to = f"raise phases[{name}].n_trials from {target} to {raised.to} and rerun to"
    if raised.group:
        return f"{raise_to} draw a new group of {plural(raised.group, 'member')}."
    if not phase_draws(phase):
        return f"{raise_to} retry its failed attempt."
    finished = len(_finished_trials(trials))
    failed = len(_failed_draws(trials))
    # Seeded random repeats retry fewer than count members per raise, or the raise draws a group.
    retries = min(failed, raised.to - finished - _undrawn_cells(phase, trials))
    remaining = raised.to - finished - retries
    unit = "member" if draws_whole_groups(phase) else "cell"
    actions = []
    if retries:
        of = f"{retries} of its {failed}" if retries < failed else f"its {failed}"
        actions.append(f"retry {of} failed {unit}{'s' if failed != 1 else ''}")
    if remaining:
        actions.append(f"run its {plural(remaining, f'remaining {unit}')}")
    return f"{raise_to} {' and '.join(actions)}."


def _failure_advice(
    trials: Sequence[optuna.trial.FrozenTrial], phase_name: str | None, step: str | None
) -> str:
    """Say how to retry failed trials: correct an unreadable objective first, then fix and retry.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :param str | None phase_name: Phase whose timeout a timed-out trial names, if known.
    :param str | None step: The retry step, lower case and period-ended, or ``None`` when every
        configuration was measured.
    :return str: The advice.
    """
    fix = (
        f"{timeout_step(phase_name)} and fix any other failure"
        if phase_name is not None
        and any(_failure_reason_starts(t, TIMEOUT_REASON_PREFIX) for t in trials)
        else "Fix the failure"
    )
    then = (
        f"{fix}, then {step}"
        if step is not None
        else f"{fix}; every configuration was measured, so no larger n_trials retries one."
    )
    if not any(_failure_reason_starts(t, f"{METRIC_EXTRACTOR_LABEL}: ") for t in trials):
        return then
    return f"{unreadable_objective_step(persistent=True)} Otherwise, {then[0].lower()}{then[1:]}"


def _recovery_advice(
    experiment: Experiment, phase: Phase, study: optuna.Study, abort: Mapping[str, object]
) -> str:
    """Say how to continue a phase whose study recorded ``abort``, or that nothing can.

    :param Experiment experiment: Config whose bounds judge the recorded trials.
    :param Phase phase: Phase that aborted.
    :param optuna.Study study: The phase's study.
    :param Mapping[str, object] abort: The recorded abort.
    :return str: The advice.
    """
    trials = study.get_trials(deepcopy=False)
    states = {_trial_count_state(trial, experiment) for trial in trials}
    infeasible = _streak_trials_all_infeasible(study, _load_phase_policy_state(study, experiment))
    if infeasible:
        lead = (
            "The tripping trials were outside the metric bounds or constraints. "
            f"{REJUDGE_BOUNDS_STEP} "
        )
    elif not _untried_draws(phase, trials) and "INFEASIBLE" in states and "COMPLETE" not in states:
        # Every draw was tried, so a result inside the bounds is all the phase still lacks.
        infeasible = True
        lead = f"Every result is outside the metric bounds or constraints. {REJUDGE_BOUNDS_STEP} "
    elif any(_failure_reason_starts(t, f"{METRIC_EXTRACTOR_LABEL}: ") for t in trials):
        lead = f"{unreadable_objective_step(persistent=True)} "
    else:
        lead = ""
    name, target = phase.name, phase.n_trials
    if _awaits_cleanup_recovery(study, abort):
        then = (
            f"Then n_trials={target} retires the abort."
            if _target_raised(phase, abort)
            else f"Then raise phases[{name}].n_trials above {target}."
        )
        return f"{lead}First confirm the cleanup: {RERUN_CLEANUP_RECOVERY}. {then}"
    answer = _raise_answer(phase, trials, abort)
    raise_to = answer.raised_n_trials
    step = _raised_target_step(phase, trials)
    # The current target still leaves trials, so the raise only has to lift the abort over them.
    finished = len(_finished_trials(trials))
    if step is None and answer.retiring_raise == "max_consecutive_failures":
        left = _trial_target(phase, trials) - finished
        step = (
            f"raise phases[{name}].max_consecutive_failures above {_tripped_streak(abort)} and "
            f"rerun to run the {plural(left, 'trial')} still left."
        )
    elif step is None and raise_to is not None:
        # A raised target runs what the completion rule gives it, not what the current target
        # leaves: one more trial, or under seeded random repeats a whole group past a lapsed retry.
        raised = phase.model_copy(update={"n_trials": raise_to})
        runs = _trial_target(raised, trials) - finished
        step = (
            f"raise phases[{name}].n_trials from {target} to {raise_to} and rerun to run "
            f"{plural(runs, 'more trial')}."
        )
    if step is not None and abort.get("policy") == "unsafe_process_cleanup":
        return f"{lead}Phase {name} was aborted for unconfirmed trial cleanup, which is now confirmed; {step}"
    if step is not None:
        return f"{lead}Otherwise, {step}" if infeasible else _failure_advice(trials, name, step)
    # No raise retires the abort, so every draw was measured.
    exhausted = answer.exhausted_target
    if "COMPLETE" in states:
        return f"{lead}Nothing is left to run or retry."
    # Corrected bounds replay only a streak; a fatal abort stands under any bounds.
    bounds = "correct the bounds, or " if _tripped_streak(abort) is not None else ""
    if exhausted == "grid":
        return (
            f"{lead}Every cell was measured and none is feasible, so {bounds}"
            f"{grown_grid_step(f'phases[{name}].n_trials')}."
        )
    return (
        f"{lead}Its configuration was measured and is not feasible, so {bounds}"
        f"{new_configuration_step('name')}."
    )


def _record_reruns(study: optuna.Study, phase: Phase | None) -> list[int]:
    """Queue WAITING reruns for interrupted trials and the grid retries a raised target permits.

    A queued trial launches before any draw, so a grid's retries still queued when it gained a
    cell are settled as never started, and queued again after that cell.

    :param optuna.Study study: Study about to allocate work.
    :param Phase | None phase: Phase whose target above grid cardinality may retry failed cells.
    :return list[int]: Newly queued trial numbers, interrupted sources first.
    """
    trials = study.get_trials(deepcopy=False)
    for number in () if phase is None else sorted(_held_retries(trials, phase)):
        if trials[number].state == optuna.trial.TrialState.WAITING:
            _settle_waiting(study, number, "the grid gained a value to draw before this retry")
    trials = study.get_trials(deepcopy=False)
    sources = _scheduled_reruns(trials, phase)
    first = len(trials)
    for source in sources:
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState.WAITING,
                params=source.params,
                distributions=source.distributions,
                system_attrs=dict(source.system_attrs),
                user_attrs={RERUN_OF_ATTR: source.number},
            )
        )
    if not sources:
        return []
    return [trial.number for trial in study.get_trials(deepcopy=False)[first:]]


_NO_RECORDED_ENVIRONMENT = (
    "No trial from the other cohort recorded its environment, so the difference cannot be named."
)


def _environment_entries(old: Mapping[str, str], new: Mapping[str, str]) -> dict[str, str]:
    """Describe each tracked environment change by variable name.

    Search paths show only the entries that differ. A name that looks like a credential is named
    without either value, since the text reaches terminals, logs and agent transcripts.

    :param Mapping[str, str] old: Mapping a trial of the other cohort recorded.
    :param Mapping[str, str] new: Mapping this invocation composes.
    :return dict[str, str]: Changed variables, then added ones, then removed ones.
    """
    changes = {}
    for name in sorted(old.keys() & new.keys()):
        before, after = old[name], new[name]
        if before == after:
            continue
        if looks_like_credential(name):
            changes[name] = f"{name} changed"
        elif _is_search_path(name):
            changes[name] = f"{name}: {_path_list_difference(before, after)}"
        else:
            changes[name] = f"{name} {_render_value(before)} -> {_render_value(after)}"
    for name in sorted(new.keys() - old.keys()):
        changes[name] = (
            f"added {name}"
            if looks_like_credential(name)
            else f"added {name}={_render_value(new[name])}"
        )
    for name in sorted(old.keys() - new.keys()):
        changes[name] = (
            f"removed {name}"
            if looks_like_credential(name)
            else f"removed {name} (was {_render_value(old[name])})"
        )
    return changes


def _path_list_difference(before: str, after: str) -> str:
    """Name the entries two search-path lists do not share, and the recorded order if it moved.

    :param str before: Recorded value.
    :param str after: Current value.
    :return str: ``only recorded: a, b; only current: c``, then the recorded value if reordered.
    """
    recorded, current = before.split(os.pathsep), after.split(os.pathsep)
    parts = [
        f"only {side}: {', '.join(entries)}"
        for side, entries in (
            ("recorded", [entry for entry in recorded if entry not in current]),
            ("current", [entry for entry in current if entry not in recorded]),
        )
        if entries
    ]
    if [entry for entry in recorded if entry in current] != [
        entry for entry in current if entry in recorded
    ]:
        shared = "shared entries" if parts else "the same entries"
        parts.append(f"{shared} in another order (recorded {_render_value(before)})")
    return "; ".join(parts)


@dataclass(frozen=True)
class _EnvironmentChange:
    """What differs between a recorded trainer environment and this invocation's, and what gets the recorded one back.

    A credential-looking name's value is never carried, so no step can print it.
    """

    #: The differences, as one sentence.
    description: str
    #: Recorded values a run needs again, by name; never a credential-looking name's.
    restore: dict[str, str]
    #: Names the recorded environment lacks, to unset; never a credential-looking or base name.
    unset: tuple[str, ...]
    #: Recorded names the current config no longer compares, which it must list again.
    list_again: tuple[str, ...]
    #: Base names the recorded environment lacks: the trainer received them uncompared, so
    #: unsetting one would change what it runs with, and listing it is what to undo.
    stop_listing: tuple[str, ...]
    #: Credential-looking names that differ, which pass-through ends the comparison of.
    credentials: tuple[str, ...]

    @property
    def named(self) -> bool:
        """Say whether a recorded mapping named any difference a step can act on.

        :return bool: Whether any name differs.
        """
        return bool(
            self.restore or self.unset or self.list_again or self.stop_listing or self.credentials
        )


_NO_ENVIRONMENT_CHANGE = _EnvironmentChange(_NO_RECORDED_ENVIRONMENT, {}, (), (), (), ())


def _environment_difference(
    current: EnvironmentIdentity, trials: Sequence[optuna.trial.FrozenTrial]
) -> _EnvironmentChange:
    """Show what differs between this invocation's environment and another cohort's trial.

    Compares the tracked mapping against the last of ``trials`` that recorded one, leaving out
    the names the current config passes through and, for a trainer that failed, the names it
    did not record (:func:`_validate_environment_cohort`).

    :param EnvironmentIdentity current: Environment this invocation composes.
    :param Sequence[optuna.trial.FrozenTrial] trials: Trials from other cohorts.
    :return _EnvironmentChange: The differences and the steps' names; no name without a
        recorded mapping.
    """
    for trial in reversed(trials):
        mapping = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str)
        if mapping is None:
            continue
        recorded = current.comparable(mapping)
        composed = current.tracked
        if _trainer_failed(trial):
            composed = {name: value for name, value in composed.items() if name in recorded}
        changes = _environment_entries(recorded, composed)
        if changes:
            credentials = tuple(name for name in changes if looks_like_credential(name))
            plain = [name for name in changes if name not in credentials]
            added = [name for name in plain if name not in recorded]
            return _EnvironmentChange(
                description=f"Compared with trial {trial.number}: "
                f"{capped_listing(list(changes.values()))}.",
                restore={name: recorded[name] for name in plain if name in recorded},
                unset=tuple(name for name in added if name not in BASE_INHERITED_ENV),
                list_again=tuple(
                    name for name in plain if name in recorded and name not in current.compared
                ),
                stop_listing=tuple(name for name in added if name in BASE_INHERITED_ENV),
                credentials=credentials,
            )
    return _NO_ENVIRONMENT_CHANGE


def _listed_names(names: Sequence[str]) -> str:
    """Join variable names, each in backticks.

    :param Sequence[str] names: The names.
    :return str: Such as ```PATH`, `HOME```.
    """
    return ", ".join(f"`{name}`" for name in names)


def _recorded_environment_step(change: _EnvironmentChange, purpose: str) -> str:
    """Name the config edit and run that get a recorded trainer environment back.

    The difference names only the entries of a search path that differ, so the command prefix
    carries each recorded value whole and uses ``env -u`` to remove newly added variables. A
    credential-looking name is moved to pass-through instead, which needs no value, and a name
    the config listed or unlisted is listed again or no longer.

    :param _EnvironmentChange change: The difference, with at least one name.
    :param str purpose: What that run achieves, such as ``to continue this study``.
    :return str: Such as ``Run with the recorded `PATH` to continue this study (prefix the
        command with `env PATH=/opt/venv/bin:/usr/bin`)``.
    """
    actions = []
    if change.credentials:
        actions.append(f"move {_listed_names(change.credentials)} to execution.passthrough_env")
    if change.list_again:
        actions.append(f"list {_listed_names(change.list_again)} in execution.inherit_env again")
    if change.stop_listing:
        actions.append(
            f"stop listing {_listed_names(change.stop_listing)} in execution.inherit_env"
        )
    parts = []
    if change.restore:
        parts.append(f"with the recorded {_listed_names(list(change.restore))}")
    if change.unset:
        parts.append(f"without {_listed_names(change.unset)}")
    if parts:
        actions.append(f"run {' and '.join(parts)}")
    joined = and_list(actions)
    step = f"{joined[:1].upper()}{joined[1:]} {purpose}"
    if not parts:
        return step
    # The process environment permits names such as TRAIN.MODE that a shell cannot assign.
    prefix = ["env"]
    for name in change.unset:
        prefix.extend(("-u", shell_word(name)))
    if any(name.startswith("-") for name in change.restore):
        prefix.append("--")
    prefix.extend(shell_word(f"{name}={value}") for name, value in change.restore.items())
    return f"{step} (prefix the command with `{' '.join(prefix)}`)"


def _hand_over_step(names: Sequence[str]) -> str:
    """Say what to do about variables whose recorded values the study cannot get back to.

    :param Sequence[str] names: The variables.
    :return str: The choice between passing them through and training the phase again.
    """
    one = len(names) == 1
    return (
        f"If {'its value' if one else 'their values'} cannot change results, move "
        f"{_listed_names(names)} to execution.passthrough_env; otherwise give the phase a new "
        "`name`."
    )


def _environment_cohort_remediation(change: _EnvironmentChange) -> str:
    """Name the way back to a study's recorded environment, or the way out of it.

    :param _EnvironmentChange change: The difference from the recorded environment.
    :return str: The step that continues the study and the one that starts the phase over.
    """
    way_back = (
        _recorded_environment_step(change, "to continue this study")
        if change.named
        else "Run in the environment that created this study to continue it"
    )
    names = [*change.restore, *change.unset]
    if not names:
        return f"{way_back}, or give the phase a new `name`."
    return f"{way_back}. {_hand_over_step(names)}"


def _environment_mappings(
    trials: Sequence[optuna.trial.FrozenTrial],
) -> dict[str, dict[str, str]]:
    """Index the tracked mappings trials recorded by their digest.

    A trial that recorded only a digest takes the mapping of another trial with that digest.

    :param Sequence[optuna.trial.FrozenTrial] trials: Trials of one study, with any it takes.
    :return dict[str, dict[str, str]]: Mapping by recorded digest.
    """
    mappings: dict[str, dict[str, str]] = {}
    for trial in trials:
        digest = trial.user_attrs.get(TRAINER_ENV_DIGEST_ATTR)
        mapping = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str)
        if isinstance(digest, str) and mapping is not None:
            mappings[digest] = mapping
    return mappings


def _trial_cohort(
    current: EnvironmentIdentity,
    trial: optuna.trial.FrozenTrial,
    mappings: Mapping[str, Mapping[str, str]],
) -> str | None:
    """Return the environment digest a trial has as the current config compares it.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.trial.FrozenTrial trial: The trial.
    :param Mapping[str, Mapping[str, str]] mappings: :func:`_environment_mappings` of the trials
        it is judged among.
    :return str | None: The digest to set beside ``current.digest``, or ``None`` when the trial
        has no environment identity.
    """
    environment = trial.user_attrs.get(TRAINER_ENV_DIGEST_ATTR)
    if not isinstance(environment, str) or not environment:
        return None
    return current.cohort_digest(environment, mappings.get(environment))


def same_cohort(
    current: EnvironmentIdentity, study: optuna.Study, trial: optuna.trial.FrozenTrial
) -> bool:
    """Say whether a trial of a study belongs to the environment cohort this invocation launches.

    This is the per-trial rule :func:`_validate_environment_cohort` refuses a study by, so a trial
    that passes it never makes a study that takes it refuse itself.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.Study study: Study holding the trial.
    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether its environment, as the current config compares it, is this one.
    """
    mappings = _environment_mappings([*study.get_trials(deepcopy=False), trial])
    return _trial_cohort(current, trial, mappings) == current.digest


def _trainer_finished(trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial has a result: one a reading ranks, or can rank once corrected.

    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether its trainer finished.
    """
    return trial.state == optuna.trial.TrialState.COMPLETE or _trainer_seconds(trial) is not None


def _trainer_failed(trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial's trainer failed by itself, as one does on a variable it misses.

    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether it ended without a result and neither PhaseSweep nor a signal, such as
        the kernel's out-of-memory kill, stopped it.
    """
    code = trial.user_attrs.get(RETURN_CODE_ATTR)
    return (
        trial.state == optuna.trial.TrialState.FAIL
        and not _trainer_finished(trial)
        and not _trial_interrupted(trial)
        and not _failure_reason_starts(trial, TIMEOUT_REASON_PREFIX)
        and not (type(code) is int and (code < 0 or _shell_reported_signal(code) is not None))
    )


def _validate_environment_cohort(
    study: optuna.Study,
    phase: Phase,
    current: EnvironmentIdentity,
    later: Sequence[optuna.trial.FrozenTrial] = (),
    *,
    root: Path,
    launching: bool = True,
) -> None:
    """Refuse to allocate into a different or unknown environment cohort.

    Each trial is compared as the current config would compare it, without the names it passes
    through. A trial whose trainer finished has a result a reading ranks, or can rank once
    corrected, and holds the study to its exact environment. One that was stopped, or failed,
    holds a launch, since its retry continues its checkpoint: a stopped trainer to the exact
    environment it was training under, a failed one only to the values it recorded, because a
    variable it missed may be why it failed. A trial whose trainer never started, or whose retry
    launched, holds nothing, nor does a failed one no retry can continue.

    :param optuna.Study study: Existing study whose trials define the cohort.
    :param Phase phase: The phase, whose sampler says whether failures are retried.
    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the study takes after a launch.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :param bool launching: Whether trials are about to launch under ``current``, defaults to True.
        Otherwise the trials only have to share one cohort, whichever it is.
    :raises StudySchemaMismatchError: A populated study has a trial with no environment identity.
    :raises StudyFingerprintMismatchError: Recorded trials belong to another environment cohort,
        or to more than one.
    """
    own = study.get_trials(deepcopy=False)
    exact = [trial for trial in (*own, *later) if _trainer_finished(trial)]
    failed: list[optuna.trial.FrozenTrial] = []
    if launching:
        launched = [trial for trial in own if not _trainer_never_started(trial, root)]
        retried = {trial.user_attrs.get(RERUN_OF_ATTR) for trial in launched}
        for trial in (*(trial for trial in launched if trial.number not in retried), *later):
            if _trainer_failed(trial):
                if _retries_failures(phase):
                    failed.append(trial)
            elif not _trainer_finished(trial) and not _trainer_never_started(trial, root):
                exact.append(trial)
    mappings = _environment_mappings(exact)
    missing: list[int] = []
    recorded: set[str] = set()
    elsewhere: list[optuna.trial.FrozenTrial] = []
    for trial in exact:
        environment = _trial_cohort(current, trial, mappings)
        if environment is None:
            missing.append(trial.number)
            continue
        recorded.add(environment)
        if environment != current.digest:
            elsewhere.append(trial)
    if missing:
        raise StudySchemaMismatchError(
            f"Study {study.study_name!r} contains populated trial(s) without a "
            f"semantic trainer-environment identity: {missing}.",
        )
    if not elsewhere:
        elsewhere = [
            trial
            for trial in failed
            if not current.extends(json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str) or {})
        ]
    if len(recorded) > 1 or (launching and elsewhere):
        # A name tracked for only some trials cannot be restored by listing or unlisting it.
        # Either choice would still disagree with one of the recorded environments.
        if len(recorded) > 1 and mappings:
            first, *others = (current.comparable(values) for values in mappings.values())
            mixed = sorted(
                {name for other in others for name in _environment_entries(first, other)}
            )
            if mixed:
                names = _listed_names(mixed)
                raise StudyFingerprintMismatchError(
                    f"Study {study.study_name!r} has trials with different recorded trainer "
                    f"environments for {names}.",
                    action=OperatorAction.FIX_CONFIG,
                    remediation=_hand_over_step(mixed),
                )
        change = _environment_difference(current, elsewhere)
        cohorts = (
            ""
            if change.named
            else f" ({', '.join(sorted(short_digest(digest) for digest in recorded))}; this run "
            f"composes {short_digest(current.digest)})"
        )
        raise StudyFingerprintMismatchError(
            f"Study {study.study_name!r} ran its trials under a different trainer "
            f"environment{cohorts}. {change.description}",
            action=OperatorAction.FIX_CONFIG,
            remediation=_environment_cohort_remediation(change),
        )


#: Reserved words and builtins of dash and bash, either of which may be ``/bin/sh``.
_SHELL_OWN_WORDS = frozenset(
    [
        "case",
        "coproc",
        "do",
        "done",
        "elif",
        "else",
        "esac",
        "fi",
        "for",
        "function",
        "if",
        "in",
        "select",
        "then",
        "time",
        "until",
        "while",
        ".",
        "alias",
        "bg",
        "bind",
        "break",
        "builtin",
        "caller",
        "cd",
        "chdir",
        "command",
        "compgen",
        "complete",
        "compopt",
        "continue",
        "declare",
        "dirs",
        "disown",
        "echo",
        "enable",
        "eval",
        "exec",
        "exit",
        "export",
        "false",
        "fc",
        "fg",
        "getopts",
        "hash",
        "help",
        "history",
        "jobs",
        "kill",
        "let",
        "local",
        "logout",
        "mapfile",
        "popd",
        "printf",
        "pushd",
        "pwd",
        "read",
        "readarray",
        "readonly",
        "return",
        "set",
        "shift",
        "shopt",
        "source",
        "suspend",
        "test",
        "times",
        "trap",
        "true",
        "type",
        "typeset",
        "ulimit",
        "umask",
        "unalias",
        "unset",
        "wait",
    ]
)
_PLAIN_PROGRAM = re.compile(r"[A-Za-z0-9_./+-]+")


def _require_launch_target(
    experiment: Experiment,
    *,
    current: EnvironmentIdentity | None = None,
    recorded: Sequence[optuna.Study] = (),
) -> None:
    """Refuse a trainer directory that does not exist or a trial program the shell cannot run.

    :param Experiment experiment: Experiment whose ``execution.cwd`` and trial command are checked.
    :param EnvironmentIdentity | None current: The trainer environment, whose ``PATH`` a plain
        program is looked up on, or ``None`` to judge only a program written with a ``/``.
    :param Sequence[optuna.Study] recorded: This experiment's existing studies, whose trials'
        recorded environment can remedy a missing program when ``inherit_env`` lists PATH.
    :raises LaunchEnvironmentError: The trainer directory or plain program is known unavailable.
    """
    try:
        trainer_cwd = experiment.execution.resolved_cwd()
        missing = _missing_trainer_cwd(experiment)
        if missing is not None:
            raise LaunchEnvironmentError(
                missing,
                remediation=(
                    f"Create {trainer_cwd}, or set execution.cwd to an existing directory."
                ),
            )
        cwd = trainer_cwd or Path.cwd()
    except PermissionError as exc:
        where = exc.filename or "the trainer directory"
        raise LaunchEnvironmentError(
            f"Cannot access the trainer directory: {exc}.",
            remediation=f"Restore access to {where}.",
        ) from exc
    except OSError:
        return
    refusal = _trial_program_refusal(
        experiment.trial_command,
        path=None if current is None else current.values.get("PATH"),
        cwd=cwd,
        path_from_config="PATH" in experiment.env,
        recorded=(
            None if current is None or not recorded else _recorded_environment(current, recorded)
        ),
    )
    if refusal is not None:
        message, remediation = refusal
        raise LaunchEnvironmentError(message, remediation=remediation)


def _is_executable_file(path: Path) -> bool | None:
    """Check for a regular executable when its path can be inspected.

    :param Path path: Program candidate as resolved from the trainer's directory.
    :return bool | None: Whether the candidate is executable, or ``None`` if unknown.
    """
    try:
        return S_ISREG(path.stat().st_mode) and os.access(path, os.X_OK)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return None


def _recorded_environment(
    current: EnvironmentIdentity, studies: Sequence[optuna.Study]
) -> _EnvironmentChange:
    """Return what gets the latest differing environment the studies' trials recorded back.

    :param EnvironmentIdentity current: The environment this invocation composes.
    :param Sequence[optuna.Study] studies: Existing studies of the experiment, in phase order.
    :return _EnvironmentChange: The difference; it names nothing when every recorded
        environment matches.
    """
    trials = [trial for study in studies for trial in study.get_trials(deepcopy=False)]
    return _environment_difference(current, trials)


def _on_path(program: str, path: str, cwd: Path) -> bool:
    """Say whether a plain program may be found on a search path.

    :param str program: Program name without a ``/``.
    :param str path: The search path, entries joined by :data:`os.pathsep`.
    :param Path cwd: Directory relative entries resolve against.
    :return bool: ``False`` only when every entry lacks an executable of that name.
    """
    return any(
        _is_executable_file(cwd / entry / program) is not False for entry in path.split(os.pathsep)
    )


def _trial_program_refusal(
    command: str,
    *,
    path: str | None,
    cwd: Path,
    path_from_config: bool = False,
    recorded: _EnvironmentChange | None = None,
) -> tuple[str, str] | None:
    """Judge whether the shell that runs a trial command can find its program.

    Commands with substitution, assignments or other control flow are left to the shell. When
    PATH comes from the launching shell and the trials recorded a PATH, which they do only when
    ``execution.inherit_env`` lists it, and that PATH has the missing program, offer the
    recorded environment as the first remedy.

    :param str command: The trial command template.
    :param str | None path: ``PATH`` the trainer receives, or ``None`` to judge only a program
        written with a ``/``.
    :param Path cwd: Directory the trainer starts in, which relative paths resolve against.
    :param bool path_from_config: Whether the config's ``env`` sets ``PATH``.
    :param _EnvironmentChange | None recorded: The difference from the latest recorded
        environment (:func:`_recorded_environment`), or ``None`` without a study.
    :return tuple[str, str] | None: Diagnosis and remedy, or ``None`` when found or unjudgeable.
    """
    text = command
    if "#" not in text:
        text = re.sub(r"(?<!\\)\\\n", "", text)
    text = text.strip(" \t\n")
    # Only an unescaped `&&` or descriptor duplication can account for a bare ampersand.
    control_text = re.sub(r"(?<!\\)(?:&&|[<>]&(?:[0-9]+|-)(?=$|[ \t<>]))", "", text)
    if any(char in control_text for char in "\n\r();|&`") or "${" in text:
        return None
    program = re.split(r"[ \t]", text, maxsplit=1)[0]
    if program in _SHELL_OWN_WORDS or _PLAIN_PROGRAM.fullmatch(program) is None:
        return None
    if "/" in program:
        resolved = cwd / program
        if _is_executable_file(resolved) is not False:
            return None
        where = (
            f"is {program!r}" if str(resolved) == program else f"{program!r} resolves to {resolved}"
        )
        return (
            f"The trial command's program {where}, which is not an executable file.",
            f"Correct {program!r} in trial_command, or make {resolved} an executable file.",
        )
    if path is None or _on_path(program, path, cwd):
        return None
    source = (
        "the PATH the config's `env` sets"
        if path_from_config
        else "the PATH PhaseSweep is launched with"
    )
    missing = f"The trial command's program {program!r} is not on the trainer's PATH"
    if not path_from_config and recorded is not None:
        earlier = recorded.restore.get("PATH")
        if earlier is not None and _on_path(program, earlier, cwd):
            step = _recorded_environment_step(recorded, "to continue this experiment")
            return (
                f"{missing}, but is on the `PATH` this experiment's trials ran under.",
                f"{step}, or put {program!r} on {source}.",
            )
    return f"{missing}.", f"Put {program!r} on {source}."


def _launch_preflight(
    experiment: Experiment,
    phase_name: str,
    study: optuna.Study | None,
    *,
    later: Sequence[optuna.trial.FrozenTrial],
    recorded: Sequence[optuna.Study] = (),
) -> EnvironmentIdentity:
    """Refuse a phase launch whose trials could not start, before any trial is allocated.

    :param Experiment experiment: Experiment supplying the trainer environment and command.
    :param str phase_name: Phase about to allocate trials.
    :param optuna.Study | None study: The phase's existing study, or ``None`` when it has none.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the phase would add after its
        first launch (``AdoptionPlan.later``), which that launch must share an environment with.
    :param Sequence[optuna.Study] recorded: The experiment's other existing studies, whose
        recorded environment can remedy a missing program when ``inherit_env`` lists PATH.
    :return EnvironmentIdentity: The trainer environment the phase launches with.
    :raises StudySchemaMismatchError: A populated study has a trial with no environment identity.
    :raises StudyFingerprintMismatchError: The study's trials ran under another environment.
    :raises LaunchEnvironmentError: The environment, working directory or program is unusable.
    """
    identity = _environment_identity(experiment, phase_name)
    if study is not None:
        phase = experiment.phase(phase_name)
        _validate_environment_cohort(
            study, phase, identity, later, root=_experiment_dir(experiment)
        )
    _require_launch_target(experiment, current=identity, recorded=recorded)
    return identity


def warn_unset_listed(experiment: Experiment, identity: EnvironmentIdentity) -> None:
    """Warn that a variable the config lists is unset where a phase is about to launch trials.

    A warning, never a refusal: the trainer may read the value from a file it loads itself. It is called where a run's phase launches, with ``run.log`` open, and where a dry run counts a phase's launches; never from ``validate``, which reads no environment, nor for a phase with nothing to launch. Every phase judges the same environment, so one key keeps it to one report per run.

    :param Experiment experiment: Experiment whose ``execution`` lists the variables.
    :param EnvironmentIdentity identity: The trainer environment the phase launches with.
    """
    unset = _unset_listed_names(experiment.execution, identity.values)
    if (sentence := unset_listed_sentence(unset, where="launch")) is not None:
        _warn_once(log, ("unset-listed-env", experiment.experiment, unset), sentence)


def _reached_study_refusals(
    experiment: Experiment,
    checked: Mapping[str, Sequence[optuna.Study]],
    *,
    siblings: Mapping[str, Sequence[optuna.Study]] | None = None,
    from_phase: str | None,
    preview_plans: dict[str, AdoptionPlan] | None = None,
) -> list[Exception]:
    """Check each reached study before any phase runs: identity, target, launch, then evidence.

    A changed config is returned alone, for the first study in phase order that recorded another.

    :param Experiment experiment: Current experiment config.
    :param Mapping[str, Sequence[optuna.Study]] checked: Every study of each phase that passed the
        direction and schema checks; only phases that inherit nothing have a study known up front.
    :param Mapping[str, Sequence[optuna.Study]] | None siblings: Every study each phase holds, for
        adoption, defaults to ``checked``.
    :param str | None from_phase: Optional first phase a launch would execute.
    :param dict[str, AdoptionPlan] | None preview_plans: If given, receives plans by study name.
    :return list[Exception]: The refusals in phase order; empty when every study passes.
    """
    from phasesweep.engine.selection import trials_left

    siblings = checked if siblings is None else siblings
    reached: list[tuple[Phase, optuna.Study]] = []
    for _, phase in experiment.phases_from(from_phase):
        if phase.inherits:
            continue
        name = phase_study_name(experiment, phase, {})
        if (study := study_named(checked.get(phase.name, ()), name)) is not None:
            reached.append((phase, study))
    for phase, study in reached:
        try:
            _verify_recorded_identity(study, experiment, phase)
        except StudyFingerprintMismatchError as exc:
            return [exc]
    errors: list[Exception] = []
    for phase, study in reached:
        try:
            plan = _validate_recorded_adoption_target(
                experiment, phase, {}, study, siblings[phase.name]
            )
            judged = study if plan is None else plan.failed
            needs_new_trials = trials_left(judged, experiment, phase) > 0 and (
                plan is None or min(plan.launches) > 0
            )
            if needs_new_trials:
                _launch_preflight(
                    experiment,
                    phase.name,
                    study if plan is None else plan.complete,
                    later=() if plan is None else plan.later,
                )
            # The phase's own check notes pruned trials, from the study it selects from.
            _validate_selection_evidence(experiment, {phase.name: study}, note_pruned=False)
            if preview_plans is not None and plan is not None:
                preview_plans[study.study_name] = plan
        except Exception as exc:
            errors.append(exc)
    return errors
