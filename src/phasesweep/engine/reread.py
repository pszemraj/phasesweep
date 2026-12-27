"""Re-read a phase's kept attempts into the study its current reading settings address.

:func:`walk` gives each of the study's next slots, in the order a run fills them, the best
compatible attempt that trained it (:mod:`phasesweep.engine.candidates`); an interrupted attempt is copied as interrupted so the
ordinary rerun continues it. Each adopted row is one storage write, so an interruption keeps
every row written.
"""

from __future__ import annotations

import contextlib
import copy
import heapq
import logging
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    distinct_trials,
    draws_adaptively,
    draws_whole_groups,
    retries_failures,
    sampler_search_space,
)
from phasesweep.engine.attempts import (
    GateMeasurement,
    _pending_evidence_refusal,
    _settle_waiting,
    _trial_attempt,
    artifact_gate_verdicts,
    lost_mlflow_run,
    read_finished_attempt,
    uncopied_value_files,
)
from phasesweep.engine.bounds import recorded_constraints
from phasesweep.engine.candidates import (
    Reader,
    _by_fit,
    _Candidate,
    _charge_score,
    _charged,
    _drop_continued,
    _hold_spent,
    _leave_out,
    _next_kept,
    _owed_retries,
    _read_one,
    _retries_ahead,
    _spent_only,
    _still_fitting,
)
from phasesweep.engine.errors import (
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    WinnerIntegrityError,
    phase_timeout,
)
from phasesweep.engine.fingerprints import (
    _changed_payload_keys,
    _extracted_reading,
    _identity_payload,
    _inherited_values,
    _recorded_inheritance,
    _same_value,
    _stamp_identity,
    format_changed_keys,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
)
from phasesweep.engine.launch_environment import (
    _environment_difference,
    _validate_environment_cohort,
    phase_environment,
)
from phasesweep.engine.optuna import (
    DrawHistory,
    TakenFrom,
    _DistinctSampler,
    _distribution,
    _draw_positions,
    _launch_target,
    _measured_trial_count,
    _sampler_seed,
    _sampling_trial_for_reread,
    _suggest_all,
    _trial_count_state,
    _trial_run_state,
    taken_from,
    tpe_feasibility,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.repeats import standing_repeat_attempts
from phasesweep.engine.selection import accepted_partial, has_partial_result
from phasesweep.engine.state import (
    ASSUMED_ATTR,
    ATTEMPT_ID_ATTR,
    CONSTRAINT_PREFIX,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    OVERRIDES_ATTR,
    PASSED_OVER_ATTR,
    PHASE_RECOVERY_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
    TRIED_UNDER_ATTR,
    PhaseIdentityRecord,
    _finished_trials,
    _parsed_trial_outcome,
    _ParsedTrialOutcome,
    _recorded_identity,
    _released_trials,
    _trainer_ended,
    _trainer_seconds,
    _trial_interrupted,
    _trial_outcome_payload,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _accepted_trial_target,
    _AcceptedPartialDecision,
    _allocated_generations,
    _at_accepted_partial_target,
    _failure_policy_abort_record,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _record_accepted_partial_decision,
    _record_recovery_boundary,
    _recorded_outcome_events,
    _recorded_outcome_sequence,
    _retire_partial_decision,
    _scheduled_reruns,
    _standing_abort,
    queue_rerun,
    raised_after_crashes,
)
from phasesweep.engine.taking import Lending, draws_whole_space
from phasesweep.engine.trainings import _launched_at, redrawn_params
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    ResultVerdict,
    TrialResult,
    _environment_identity,
    record_trial_result,
    result_verdict,
)
from phasesweep.engine.trial_dirs import (
    ProducingAttempt,
    _rerun_chain,
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.evidence.baseline import artifact_path, read_evidence_baseline
from phasesweep.run_report import progress_line, report
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    canonical_json_sha256,
    json_object,
)
from phasesweep.runtime.terminal import plural

log = logging.getLogger(__name__)

#: Outcomes of attempts another study can take: a fatal outcome is no training result.
_ADOPTED_OUTCOMES = frozenset({"success", "failure", "interrupted"})
#: The identity payload's sources of the trainer's input beside the phase's own ``fixed_overrides``.
_TRAINER_INPUT_KEYS = ("trainer_config", "inherited_effective_overrides")
_COMPLETE = optuna.trial.TrialState.COMPLETE


class Deadline(NamedTuple):
    """A ``time.monotonic()`` deadline and the budget that set it."""

    at: float
    #: ``"run"`` or ``"phase"``.
    scope: str | None
    #: Whether this run already finished a trial or saved a re-read one within that budget.
    finished: bool = False


def _require_reread_time(
    experiment: Experiment, phase: Phase, deadline: Deadline | None, *, exhausted: bool = False
) -> None:
    """Refuse to start another read or accept incomplete evidence after the deadline.

    :param Experiment experiment: Current configuration, which holds the budgets.
    :param Phase phase: Phase re-reading evidence.
    :param Deadline | None deadline: The deadline the re-read stops at.
    :param bool exhausted: Whether a read already stopped at the deadline, defaults to False.
    :raises PhaseTimeoutError: The deadline has passed.
    """
    if deadline is not None and (exhausted or time.monotonic() >= deadline.at):
        raise phase_timeout(
            "while re-reading finished trials",
            scope=deadline.scope,
            experiment=experiment,
            phase=phase,
            finished=deadline.finished,
        )


def _same_search(study: optuna.Study, other: optuna.Study) -> bool:
    """Say whether two studies of a phase draw the same params at the same positions.

    :param optuna.Study study: A study with a recorded identity.
    :param optuna.Study other: Another study.
    :return bool: Whether their sampler, search space and repeats are equal.
    """
    phases = [
        json_object(record["payload"]["phase"])
        for each in (study, other)
        if (record := _recorded_identity(each)) is not None
    ]
    return len(phases) == 2 and all(
        _same_value(phases[0][key], phases[1][key])
        for key in ("sampler", "search_space", "repeats")
    )


class Reusable(NamedTuple):
    """The other studies a phase can continue or adopt from, and the environment that settled it."""

    studies: list[optuna.Study]
    #: What every trial the phase joins to its own ran under, or ``None`` when only the shell of a
    #: later launch decides it (:func:`phasesweep.engine.launch_environment.phase_environment`).
    environment: EnvironmentIdentity | None


def reusable_studies(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, object],
    study: optuna.Study | None,
    studies: Sequence[optuna.Study],
    *,
    any_shell: bool = False,
) -> Reusable:
    """Return a phase's other studies, without those under other inherited values whose trials ran under another trainer environment.

    Such a study only saves training, so it is left alone and its configurations train again,
    instead of stopping the sweep. A study under the same inherited values is the phase's own
    work, and a run that does not match it is refused (:func:`_validate_environment_cohort`).

    The phase's own trials decide the environment: those of the study it addresses, else those
    of its studies under the same inherited values, newest first. Each other study is held to it
    as to a launch, its stopped and failed trials included, so one that is left out now stays
    out when a run is interrupted and repeated.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: The phase.
    :param Mapping[str, object] inherited: The parent layer the phase inherits now.
    :param optuna.Study | None study: The study the phase addresses, or ``None`` if absent.
    :param Sequence[optuna.Study] studies: The phase's studies, oldest first.
    :param bool any_shell: Whether the run that reuses them may start from another shell than this
        one, as the run after a prune may, so a study only this shell rules out stays in.
    :return Reusable: The other studies a launch can continue or adopt from.
    """
    values = _inherited_values(phase, inherited)
    others = [other for other in studies if study is None or other.study_name != study.study_name]
    beside = [
        other
        for other in reversed(others)
        if (record := _recorded_identity(other)) is None
        or _same_value(_recorded_inheritance(record), values)
    ]
    root = _experiment_dir(experiment)
    environment = phase_environment(
        _environment_identity(experiment, phase.name, require_wandb_online=False),
        [*([] if study is None else [study]), *beside],
        root,
        any_shell=any_shell,
    )
    if environment is None:
        return Reusable(others, None)
    reusable = []
    own = {other.study_name for other in beside}
    for other in others:
        with contextlib.suppress(StudyFingerprintMismatchError, StudySchemaMismatchError):
            if other.study_name not in own:
                _validate_environment_cohort(other, phase, environment, root=root)
            reusable.append(other)
    return Reusable(reusable, environment)


def study_start_note(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    others: Sequence[optuna.Study],
) -> str | None:
    """Explain a fresh study, naming a changed environment before changes to the search.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase, whose addressed study holds no trials yet.
    :param Mapping[str, JsonValue] inherited: The parent layer it inherits now.
    :param Sequence[optuna.Study] others: The phase's other studies, oldest first.
    :return str | None: The note, or ``None`` when no other study holds trials.
    """
    payload = _identity_payload(experiment, phase, inherited)
    for study in reversed(others):
        drawn = redrawn_params(experiment, study, payload, phase)
        reusable = [
            trial
            for trial in study.get_trials(deepcopy=False)
            if _trainer_seconds(trial) is not None
            and taken_from(trial) is None
            and trial.number in drawn
        ]
        if not reusable:
            continue
        change = _environment_difference(
            _environment_identity(experiment, phase.name, require_wandb_online=False), reusable
        )
        if change is None:
            break
        return (
            f"starts a new study, since its {plural(len(reusable), 'finished trial')} ran under "
            f"another trainer environment. {change}"
        )
    populated = [
        (record, len(trials))
        for study in others
        if (record := _recorded_identity(study)) is not None
        and (trials := study.get_trials(deepcopy=False))
    ]
    if not populated:
        return None
    latest, count = populated[-1]
    changes = _changed_payload_keys(
        _recorded_inheritance(latest), _inherited_values(phase, inherited)
    )
    why = f"inherits {format_changed_keys(changes)}" if changes else "has other settings"
    kept = (
        f"the earlier study keeps its {plural(count, 'trial')}"
        if len(populated) == 1
        else "the earlier studies keep their trials"
    )
    return f"{why}, so it starts a new study; {kept}."


def _allocation_order(pool: Sequence[_Candidate]) -> list[_Candidate]:
    """Order kept attempts oldest first: each study's by row number, the studies by start time.

    A start time only interleaves studies and never reorders one study's rows.

    :param Sequence[_Candidate] pool: Kept attempts in any order.
    :return list[_Candidate]: The attempts in allocation order.
    """
    by_study: dict[str, list[_Candidate]] = {}
    for candidate in pool:
        by_study.setdefault(candidate.owner.study.study_name, []).append(candidate)
    rows = [
        sorted(candidates, key=lambda candidate: candidate.owner.trial.number)
        for _, candidates in sorted(by_study.items())
    ]
    return list(
        heapq.merge(
            *rows,
            key=lambda candidate: _launched_at(candidate.owner.trial),
        )
    )


def _as_drawn(
    trial: optuna.trial.FrozenTrial, params: JsonObject, *, same_search: bool
) -> optuna.trial.FrozenTrial:
    """Return a row of a kept attempt as this study draws its input.

    :param optuna.trial.FrozenTrial trial: The row.
    :param JsonObject params: The params with which this study draws its input.
    :param bool same_search: Whether its study draws as this one, so that what its sampler recorded still applies.
    :return optuna.trial.FrozenTrial: A copy.
    """
    row = copy.copy(trial)
    row.params = dict(params)
    if not same_search:
        row.system_attrs = {}
    return row


def kept_attempts(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending,
) -> list[_Candidate]:
    """Collect the finished work this study does not hold and would train again: what other phases lend, then what the phase's other studies keep, oldest first.

    An attempt comes from the study that launched it, else from the oldest study holding a copy,
    so deleting a study never retrains its work. A row taken from another phase stays in the
    study that took it: this study takes the attempt from the phase that trained it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: The addressed study, or its copy.
    :param Sequence[optuna.Study] others: The phase's studies.
    :param Lending lending: What other phases trained for the phase.
    :return list[_Candidate]: The terminal and interrupted attempts whose input a draw of this study trains.
    """
    present: set[object] = set()
    given_back: set[object] = set()
    for trial in study.get_trials(deepcopy=False):
        present.add(trial.user_attrs.get(ATTEMPT_ID_ATTR))
        # A finished trainer's row settles those it names. A crash names those whose trials are gone.
        named = given_back if _trainer_seconds(trial) is None else present
        named.update(trial.user_attrs.get(PASSED_OVER_ATTR, ()))
    lent = [
        _Candidate(
            owner=owner,
            terminal=True,
            draw=configuration_id(phase.search_space, owner.trial.params),
            tried_under=_launch_target(phase, owner.trial),
            recorded=recorded,
            measurements=measurements,
            lent=True,
            # A renamed phase goes on with the trials its search spent under the other name.
            counted=_same_search(study, owner.study),
            unasked=unasked,
        )
        for owner, recorded, unasked, measurements in lending.attempts
        if owner.trial.user_attrs[ATTEMPT_ID_ATTR] not in present
    ]
    record = _recorded_identity(study)
    others = [other for other in others if other.study_name != study.study_name]
    if record is None or not others:
        return lent
    payload = _identity_payload(experiment, phase, _recorded_inheritance(record))
    repeats_draws = distinct_trials(phase) is None and not draws_adaptively(phase)
    current = reading_settings(experiment, phase)
    # A row's values were read under its own study's reading (its address), so a study whose
    # extraction matches holds the attempt's current result whether it launched, re-read or
    # carried it. Two such studies hold the same measurement, so taking the newest is right.
    recorded: dict[str, tuple[optuna.Study, optuna.trial.FrozenTrial]] = {}
    measurements: dict[str, list[GateMeasurement]] = {}
    readings: dict[str, list[JsonObject]] = {}
    has_artifacts = any(artifact_path(gate) is not None for gate in phase.gates)
    pool = []
    owners = producing_attempts((study, *others), root=_experiment_dir(experiment))
    for other in (*others, study):
        rows = {trial.number: trial for trial in other.get_trials(deepcopy=False)}
        reading = recorded_reading(other)
        matches = same_extraction(reading, current)
        gates = recorded_gates(reading) if has_artifacts else []
        for trial in rows.values():
            attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
            if not isinstance(attempt_id, str) or taken_from(trial) is not None:
                continue
            if attempt_id not in owners:
                owners[attempt_id] = ProducingAttempt(other, trial, rows)
            if attempt_id in present:
                continue
            if matches and _trainer_ended(trial):
                recorded[attempt_id] = other, trial
            if reading is not None and trial.state.is_finished():
                readings.setdefault(attempt_id, []).append(reading)
            if gates and trial.state.is_finished():
                original = owners[attempt_id].study.study_name == other.study_name
                measurements.setdefault(attempt_id, []).append(
                    GateMeasurement(trial, gates, original)
                )
    drawn = {
        other.study_name: redrawn_params(experiment, other, payload, phase) for other in others
    }
    same_search = {other.study_name: _same_search(study, other) for other in others}
    positions: dict[str, dict[int, int]] = {}
    for attempt_id, owner in owners.items():
        name = owner.study.study_name
        outcome = _parsed_trial_outcome(owner.trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        if (
            attempt_id in present
            or not owner.trial.state.is_finished()
            or outcome is None
            or outcome.outcome not in _ADOPTED_OUTCOMES
            or (params := drawn[name].get(owner.trial.number)) is None
        ):
            continue
        kept = recorded.get(attempt_id)
        if kept is not None and kept[1].state != _COMPLETE and kept[0].study_name != name:
            # A failure another study's re-read recorded is no measurement: the evidence is
            # read again, so a directory restored since then is scored.
            kept = None
        same = same_search[name]
        if same and repeats_draws and name not in positions:
            positions[name] = _draw_positions(owner.rows.values())
        read = readings.get(attempt_id, [])
        pool.append(
            _Candidate(
                owner=owner._replace(trial=_as_drawn(owner.trial, params, same_search=same)),
                terminal=_trainer_ended(owner.trial),
                draw=configuration_id(phase.search_space, params),
                recorded=kept and (kept[0], _as_drawn(kept[1], params, same_search=same)),
                measurements=measurements.get(attempt_id, ()),
                position=positions[name][owner.trial.number] if name in positions else None,
                readings=[each for each in read if same_extraction(each, current)] or read,
            )
        )
    # Lent ones first, so that they never break off a failure streak the phase's own trials end on.
    pool = [*lent, *_allocation_order(pool)]
    ended = []
    for other in others:
        trials = other.get_trials(deepcopy=False)
        finished = _finished_trials(trials)
        rerun = {row.user_attrs.get(RERUN_OF_ATTR) for row in trials if row.state.is_finished()}
        # An interrupted study leaves the failures it had not reached to the next one.
        reached = all(row.state.is_finished() for row in trials)
        if finished and reached and _released_trials(trials) <= rerun:
            # A taken trial has another number here than in the study that launched it.
            ended.append((max(map(_launched_at, finished))[0], _accepted_trial_target(other)))
    narrowed = {
        other.study_name
        for other in others
        if any(
            drawn[other.study_name].get(row.number) is None
            for row in _finished_trials(other.get_trials(deepcopy=False))
        )
    }
    pool = _charged(pool, others, given_back=given_back, narrowed=narrowed, same_search=same_search)
    tried_under = {}
    for each in pool:
        if each.terminal:
            since = [target for at, target in ended if at >= _launched_at(each.owner.trial)[0]]
            tried_under[each.draw] = max([_launch_target(phase, each.owner.trial), *since])
    return [
        each._replace(
            tried_under=tried_under.get(each.draw, 0),
            queued=each.queued and draws_whole_groups(phase),
        )
        for each in pool
    ]


class Slot(NamedTuple):
    """The next trial a study's run would allocate."""

    #: The row this slot reruns, or ``None`` for a new draw.
    rerun: optuna.trial.FrozenTrial | None
    #: The queued WAITING rerun that holds the slot, if one does.
    waiting: optuna.trial.FrozenTrial | None = None


class _PartialReplay(NamedTuple):
    """The accepted boundary and the missing attempts in the order the sibling allocated them."""

    decision: _AcceptedPartialDecision
    attempts: list[_Candidate]
    retry_sources: dict[str, str]


def _replay_slot(
    candidate: _Candidate,
    trials: Sequence[optuna.trial.FrozenTrial],
    replay: _PartialReplay,
) -> Slot | None:
    """Map a sibling's retry to the local row of its physical predecessor.

    :param _Candidate candidate: An attempt the adopted boundary holds.
    :param Sequence[optuna.trial.FrozenTrial] trials: Local rows, including earlier replayed ones.
    :param _PartialReplay replay: Donor retry sources keyed by physical attempt ID.
    :return Slot | None: A new draw or a verified rerun slot, or none if it cannot be placed.
    """
    attempt_id = candidate.owner.trial.user_attrs[ATTEMPT_ID_ATTR]
    source_id = replay.retry_sources.get(attempt_id)
    if source_id is None:
        return Slot(None)
    source = next((row for row in trials if row.user_attrs.get(ATTEMPT_ID_ATTR) == source_id), None)
    if source is None:
        return None
    for row in trials:
        if row.user_attrs.get(RERUN_OF_ATTR) != source.number:
            continue
        if row.state == optuna.trial.TrialState.WAITING:
            return Slot(source, row)
        if _trial_interrupted(row) and row.user_attrs.get(ATTEMPT_ID_ATTR) is None:
            # A restart can have settled the queued slot before committing its kept attempt.
            source = row
    return Slot(source)


#: Why a queued rerun that a kept attempt fills never launches.
_FILLED = "a kept attempt of the phase finished this rerun"


def next_slot(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase,
    launching: Collection[int] = (),
    *,
    draws: DrawHistory | None = None,
) -> Slot | None:
    """Return the trial a run of the study allocates next: the one budget rule.

    A queued rerun runs first, then the reruns :func:`_scheduled_reruns` owes, then a new draw,
    and every slot spends one trial of the target. A study an accepted partial result ends
    (:func:`phasesweep.engine.selection.accepted_partial`) allocates nothing.

    :param optuna.Study study: A live study or an in-memory copy of one.
    :param Experiment experiment: Current config, whose bounds decide what ranks.
    :param Phase phase: The phase whose target applies.
    :param Collection[int] launching: Rows whose rerun the run launches, each holding one trial
        of the target, defaults to none.
    :param DrawHistory | None draws: History of the current study snapshot, read from the study if omitted.
    :return Slot | None: The slot, or ``None`` when the target is met or an accepted partial
        result holds it.
    """
    if draws is None:
        draws = DrawHistory(study.get_trials(deepcopy=False))
    trials = draws.trials
    if (
        len(draws.finished) + len(launching) >= draws.target(phase)
        or accepted_partial(study, experiment, phase) is not None
    ):
        return None
    by_number = {trial.number: trial for trial in trials}
    for trial in trials:
        if trial.state == optuna.trial.TrialState.WAITING and RERUN_OF_ATTR in trial.user_attrs:
            source = trial.user_attrs[RERUN_OF_ATTR]
            assert type(source) is int  # _draw_positions validated the link.
            if source not in launching:
                return Slot(by_number[source], trial)
    scheduled = [
        trial for trial in _scheduled_reruns(draws, phase) if trial.number not in launching
    ]
    return Slot(scheduled[0]) if scheduled else Slot(None)


class Adopt(NamedTuple):
    """A slot a kept attempt fills."""

    candidate: _Candidate
    #: The row to append, after the WAITING rerun it settles, if any.
    row: optuna.trial.FrozenTrial
    waiting: optuna.trial.FrozenTrial | None
    #: The abort the target's failure policy records with the row if a launch follows it.
    abort: JsonObject | None
    #: Whether that launch stops, at this abort or at one that an earlier row kept.
    stops: bool
    #: The recovery record the study has from this row on.
    recovery: object
    #: Whether the row only holds the trial its attempt spent, since another attempt counts.
    spent: bool
    #: Whether its own study had queued a retry of it that never started, which this one queues too.
    queued: bool


class Launch(NamedTuple):
    """A slot no kept attempt fills, so the run launches a trainer for it."""

    slot: Slot
    #: The in-memory trial the slot's proposal was asked on, which no run holds.
    asked: int | None
    #: Whether the run fills the slots after it before it launches the trainer.
    waits: bool = False


def mirror_study(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study | None,
    *,
    study_name: str,
    record: PhaseIdentityRecord | None = None,
    upto: int | None = None,
) -> optuna.Study:
    """Copy a study into memory, so a walk can project its next slots without writing it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study | None study: The study to copy, or ``None`` for one that does not exist.
    :param str study_name: The study's address.
    :param PhaseIdentityRecord | None record: Identity to bind the copy to, defaults to the study's.
    :param int | None upto: Copy only the trials numbered below this, defaults to all.
    :return optuna.Study: The in-memory copy.
    """
    from phasesweep.engine.ledger import open_preview_study

    if (
        study is not None
        and phase.sampler.seed is None
        and (seed := _sampler_seed(study.sampler)) is not None
    ):
        sampler = phase.sampler.model_copy(update={"seed": seed})
        phase = phase.model_copy(update={"sampler": sampler})
    mirror = open_preview_study(experiment, phase, study_name=study_name)
    if study is not None:
        mirror.add_trials(study.get_trials(deepcopy=False)[:upto])
        for key, value in json_object(study.user_attrs).items():
            mirror.set_user_attr(key, value)
    if record is not None:
        _stamp_identity(mirror, record)
    return mirror


def _finish_asked(
    study: optuna.Study,
    trial_id: int,
    state: optuna.trial.TrialState,
    value: float | None,
    attrs: Mapping[str, object],
) -> None:
    """Finish the in-memory trial a slot's proposal was asked on, keeping its parameters.

    :param optuna.Study study: An in-memory copy.
    :param int trial_id: The asked trial's storage ID.
    :param optuna.trial.TrialState state: The state it finishes in.
    :param float | None value: Its objective value, if any.
    :param Mapping[str, object] attrs: User attributes to set on it.
    """
    for key, attr in attrs.items():
        study._storage.set_trial_user_attr(trial_id, key, attr)
    study._storage.set_trial_state_values(trial_id, state, None if value is None else [value])


def ask_draw(mirror: optuna.Study, phase: Phase) -> optuna.trial.FrozenTrial:
    """Ask an in-memory study for a new draw, never a queued rerun, which ``Study.ask()`` could return.

    :param optuna.Study mirror: An in-memory copy, which keeps the asked trial.
    :param Phase phase: The phase whose search space is drawn.
    :return optuna.trial.FrozenTrial: The trial with its parameters and sampling state.
    """
    # As ``Study.ask()`` does, or an adaptive sampler proposes from the rows it saw at the draw before.
    mirror._thread_local.cached_all_trials = None
    trial_id = mirror._storage.create_new_trial(mirror._study_id)
    _suggest_all(optuna.Trial(mirror, trial_id), phase)
    return mirror._storage.get_trial(trial_id)


def _adopted_row(
    phase: Phase,
    study: optuna.Study,
    slot: Slot,
    content: optuna.trial.FrozenTrial,
    proposal: optuna.trial.FrozenTrial | None,
    measured: _ParsedTrialOutcome,
    sequence: int,
    abort: JsonObject | None,
) -> optuna.trial.FrozenTrial:
    """Build the row a slot takes from an attempt's content as read under this study.

    A rerun keeps the sampling state of the row it reruns. A new draw keeps the proposal's
    exact parameters even when an inherited value matches by roundoff. An
    adaptive sampler keeps the attempt's own state.

    :param Phase phase: The phase, whose search space an adaptive new draw takes.
    :param optuna.Study study: The study, or its in-memory copy.
    :param Slot slot: The slot being filled.
    :param optuna.trial.FrozenTrial content: The attempt's row as read under this study.
    :param optuna.trial.FrozenTrial | None proposal: The study's own draw for a seeded new slot.
    :param _ParsedTrialOutcome measured: The content's recorded outcome.
    :param int sequence: The outcome's completion sequence in this study.
    :param JsonObject | None abort: The abort it recorded in the study it comes from, at the same sequence.
    :return optuna.trial.FrozenTrial: The row.
    """
    outcome = _trial_outcome_payload(
        sequence,
        measured.outcome,
        metric=measured.metric,
        cause=measured.cause,
        policy=measured.policy,
        abort=abort,
    )
    attrs = {**content.user_attrs, TRIAL_OUTCOME_ATTR: outcome}
    attrs.pop(PASSED_OVER_ATTR, None)
    if slot.rerun is not None:
        source = slot.waiting or slot.rerun
        attrs[RERUN_OF_ATTR] = source.number
        distributions, system_attrs = source.distributions, dict(source.system_attrs)
    else:
        attrs.pop(RERUN_OF_ATTR, None)
        if proposal is not None:
            distributions, system_attrs = proposal.distributions, dict(proposal.system_attrs)
        else:
            sampled = _sampling_trial_for_reread(content, study.sampler)
            space = sampler_search_space(phase.search_space, phase.repeats)
            distributions = {name: _distribution(param) for name, param in space.items()}
            system_attrs = dict(sampled.system_attrs)
    return optuna.trial.FrozenTrial(
        number=len(study.get_trials(deepcopy=False)) if proposal is None else proposal.number,
        state=content.state,
        value=content.value,
        datetime_start=content.datetime_start,
        datetime_complete=content.datetime_complete,
        params=dict(content.params if proposal is None else proposal.params),
        distributions=distributions,
        user_attrs=attrs,
        system_attrs=system_attrs,
        intermediate_values=dict(content.intermediate_values),
        trial_id=-1,
    )


def _inside(low: float | None, high: float | None) -> float:
    """Return a value no bound excludes.

    :param float | None low: Inclusive lower bound, or ``None``.
    :param float | None high: Inclusive upper bound, or ``None``.
    :return float: The midpoint of two bounds, the one bound given, or zero.
    """
    if low is not None and high is not None:
        return (low + high) / 2
    return next((bound for bound in (low, high) if bound is not None), 0.0)


def _assumed_verdict(
    experiment: Experiment, study: optuna.Study, assumed: optuna.trial.TrialState
) -> tuple[float | None, dict[str, object]]:
    """Return the value and attributes a projection records for a verdict it cannot know.

    An assumed measurement satisfies every bound, so it never counts toward a failure streak.

    :param Experiment experiment: Config whose bounds the measurement satisfies.
    :param optuna.Study study: The study whose next completion sequence the outcome takes.
    :param optuna.trial.TrialState assumed: COMPLETE or FAIL.
    :return tuple[float | None, dict[str, object]]: The value, and the outcome and constraint
        attributes.
    """
    sequence = _recorded_outcome_sequence(study) + 1
    if assumed != optuna.trial.TrialState.COMPLETE:
        outcome = _trial_outcome_payload(sequence, "failure", cause="assumed by the projection")
        return None, {TRIAL_OUTCOME_ATTR: outcome, ASSUMED_ATTR: True}
    value = _inside(experiment.metric.min, experiment.metric.max)
    attrs: dict[str, object] = {
        constraint_attr(constraint.name): _inside(constraint.min, constraint.max)
        for constraint in experiment.constraints
    }
    attrs[TRIAL_OUTCOME_ATTR] = _trial_outcome_payload(sequence, "success", metric=value)
    attrs[ASSUMED_ATTR] = True
    return value, attrs


def finish_assumed(
    experiment: Experiment, study: optuna.Study, trial: optuna.trial.FrozenTrial
) -> None:
    """Finish a RUNNING trial of an in-memory copy as if its trainer had measured.

    :param Experiment experiment: Config whose bounds the measurement satisfies.
    :param optuna.Study study: The copy.
    :param optuna.trial.FrozenTrial trial: The trial.
    """
    value, attrs = _assumed_verdict(experiment, study, _COMPLETE)
    attrs |= {RETURN_CODE_ATTR: 0, DURATION_ATTR: 0.0}
    _finish_asked(study, trial._trial_id, _COMPLETE, value, attrs)


def failure_origin(
    study: optuna.Study, others: Sequence[optuna.Study], pool: Sequence[_Candidate]
) -> optuna.Study | None:
    """Return the study whose failure record the adopted rows keep: of those with this search, the one that holds the most of the kept attempts, the newest of several.

    :param optuna.Study study: The study that adopts, or its copy.
    :param Sequence[optuna.Study] others: The phase's other studies, oldest first.
    :param Sequence[_Candidate] pool: Every kept attempt.
    :return optuna.Study | None: The study, or ``None`` after a changed search, which starts the count anew.
    """
    kept = {each.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for each in pool}
    most, origin = 1, None
    # A renamed phase goes on from its study under the other name.
    for other in (*(each.owner.study for each in pool if each.lent), *others):
        rows = other.get_trials(deepcopy=False)
        held = len(kept & {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in rows})
        if held >= most and other.study_name != study.study_name and _same_search(study, other):
            most, origin = held, other
    return origin


def walk(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: list[_Candidate],
    read: Reader,
    *,
    through_launches: bool = False,
    through_target: bool = False,
    replay: _PartialReplay | None = None,
    origin: optuna.Study | None = None,
) -> Iterator[Adopt | Launch]:
    """Walk a study's next slots, filling each with the best kept attempt that trained it (:func:`_next_kept`, :func:`_by_fit`, :func:`_read_one`).

    An interrupted attempt fills a new draw, or a retry that no finished one fills, so the ordinary rerun continues its checkpoint.
    The unfilled rerun of an interrupted trial, and a retry that a kept attempt's own study had queued, hold their trials of the target and the walk goes on; every other unfilled slot ends it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase whose target and failure policy apply.
    :param optuna.Study mirror: In-memory copy of the study, advanced as slots fill.
    :param list[_Candidate] pool: Kept attempts, consumed as slots take them.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param bool through_launches: Keep projecting past unfilled slots, assuming each launch
        measures, until no kept attempt can fill a later slot; otherwise stop at the first.
    :param bool through_target: When projecting through launches, keep drawing until the
        target is met even if no attempt can fill a later slot.
    :param _PartialReplay | None replay: Replay already allocated slots at a sibling's accepted
        boundary in its recorded order, without scheduling slots beyond that boundary.
    :param optuna.Study | None origin: The study whose failure record the rows keep (:func:`failure_origin`).
    :return Iterator[Adopt | Launch]: The slots in allocation order.
    """
    cells = distinct_trials(phase)
    rows = mirror.get_trials(deepcopy=False)
    told: dict[object, _ParsedTrialOutcome] = {}
    recovered, stopped = 0, False
    if origin is not None:
        origin_abort, retired = _standing_abort(
            phase, origin, _load_phase_policy_state(origin, experiment)
        )
        stopped = origin_abort is not None and not retired
        # Parallel trials end in another order than the rows have. Once this study has launched
        # trials, a row that joins them comes after them.
        if not _allocated_generations(mirror):
            events, recovered = _recorded_outcome_events(origin)
            told = {row.user_attrs.get(ATTEMPT_ID_ATTR): outcome for outcome, row in events}
    reserved = max((outcome.sequence for outcome in told.values()), default=0)
    if replay is None:
        _drop_continued(phase, rows, pool)
    # While the target holds all that the phase spent and owes, the study goes on where the phase
    # was: every counted attempt spends its trial again, in the order they ran, and an interrupted
    # retry keeps its own, so a changed reading launches nothing.
    replayed = replay is None and _hold_spent(phase, DrawHistory(rows), pool)
    if replay is None and not replayed:
        _leave_out(experiment, phase, rows, pool, read)
    held = {configuration_id(phase.search_space, row.params) for row in rows}
    retrying = _owed_retries(phase, rows, pool)
    by_result = retries_failures(phase)
    whole_groups = draws_whole_groups(phase)
    launching: set[int] = set()
    while pool or through_target:
        trials = mirror.get_trials(deepcopy=False)
        draws = DrawHistory(trials)
        if replay is not None:
            candidates = pool[:1]
        else:
            candidates = _still_fitting(
                phase, pool, draws, retrying, new=not rows, replayed=replayed
            )
        ahead = _retries_ahead(phase, draws, candidates, retrying) if replayed else 0
        # Whole repeat groups are sized by the trials that their retries leave.
        draws.retried += ahead
        at = max(draws.positions.values(), default=-1) + 1
        left = phase.n_trials - len(draws.finished) - len(launching)
        undrawn = draws.undrawn(phase)
        fresh = _next_kept(phase, candidates, draws, held, at)
        retry = None
        if replay is None and left > 0 and (replayed or whole_groups):
            standing = {
                configuration_id(phase.search_space, row.params): row
                for row in standing_repeat_attempts(trials)
            }
            for kept in candidates:
                source = standing.get(kept.draw)
                if source is None or _trial_run_state(source) != "FAIL":
                    continue
                # An interrupted retry is in the study before any launch, so its trial counts. A
                # result that spent no trial of the phase takes only one that nothing else needs.
                if (replayed and (kept.counted or kept is retrying.get(kept.draw))) or (
                    kept.terminal and (kept.counted or left > undrawn + ahead)
                ):
                    retry = Slot(source)
                    # A failure streak stands only in the order the trials ran.
                    if kept.counted and any(
                        each.counted
                        and _launched_at(kept.owner.trial) < _launched_at(each.owner.trial)
                        for each in fresh[:1]
                    ):
                        fresh = []
                    break
            # Other kept draws come before kept retries, and both before a launch, which would end
            # the walk or give a kept retry's slot to a new group.
            if undrawn and fresh:
                retry = Slot(None)
        if replay is None:
            slot = next_slot(mirror, experiment, phase, launching, draws=draws)
            # Settled draws let the target lapse, but their kept retries still fill it.
            if slot is None and accepted_partial(mirror, experiment, phase) is None:
                slot = retry
        else:
            slot = _replay_slot(pool[0], trials, replay)
        if slot is None:
            return
        # A slot is allocated only past an accepted partial result, which the row that fills it
        # could make rank again.
        _retire_partial_decision(mirror)
        owed = slot.rerun is not None and slot.rerun.number in _released_trials(trials)
        if retry is not None and slot.waiting is None and not owed:
            slot = retry
        asked: optuna.trial.FrozenTrial | None = None
        if slot.rerun is not None:
            draw = configuration_id(phase.search_space, slot.rerun.params)
            fits = [kept for kept in candidates if kept.terminal and kept.draw == draw]
            if not fits and replay is None:
                fits = [kept for kept in pool if kept is retrying.get(draw)]
        else:
            if cells is not None and at >= cells:
                return
            fits = fresh
            if not fits and (cells is not None or not draws_adaptively(phase)):
                # A queued retry can already be counted in launching or be deferred until after
                # a partial replay.
                asked = ask_draw(mirror, phase)
                draw = configuration_id(phase.search_space, asked.params)
                fits = [kept for kept in candidates if kept.draw == draw]
        if not fits:
            if replay is not None:
                return
            yield Launch(slot, None if asked is None else asked.number, waits=owed)
            if slot.rerun is not None and owed:
                launching.add(slot.rerun.number)
                continue
            if (
                not through_launches
                # The next draw depends on the result this launch will have, unless every value is drawn.
                or (slot.rerun is None and draws_adaptively(phase) and not draws_whole_space(phase))
                or (
                    not through_target and cells is None and all(kept.draw in held for kept in pool)
                )
            ):
                return
            if slot.waiting is not None:
                _settle_waiting(mirror, slot.waiting.number, _FILLED)
            value, attrs = _assumed_verdict(experiment, mirror, _COMPLETE)
            source = slot.waiting or slot.rerun
            if asked is not None:
                _finish_asked(mirror, asked._trial_id, _COMPLETE, value, attrs)
            else:
                assert source is not None  # An endless adaptive draw ended the walk above.
                mirror.add_trial(
                    optuna.trial.create_trial(
                        state=_COMPLETE,
                        value=value,
                        params=dict(source.params),
                        distributions=source.distributions,
                        system_attrs=dict(source.system_attrs),
                        user_attrs={RERUN_OF_ATTR: source.number, **attrs},
                    )
                )
            continue
        match, content = _read_one(_by_fit(fits, by_result=by_result), read)
        finished, spends = match.measured, False
        scorer = match if content.state == _COMPLETE else None
        if replayed:
            # The input keeps as many trials as the phase spent on it, whichever attempt counts. They
            # go in the order they ran, since the next retry follows the last. A score goes last.
            if scorer is not None and not scorer.counted and any(kept.counted for kept in fits):
                place = fits.index(scorer)
                spare = left - undrawn - ahead
                fits = _charge_score(pool, fits, scorer, retrying, spare=spare)
                match = scorer = fits[place]
            before = sorted(
                (kept for kept in fits if kept.counted and kept is not scorer),
                key=lambda kept: _launched_at(kept.owner.trial),
            )
            if before:
                match = before[0]
                spends = scorer is not None and match.measured
                content = _spent_only(match) if spends else read(match)
        elif finished and replay is not None:
            # The boundary keeps its order, so a later attempt at this input takes the score there.
            spends = any(
                kept.draw == match.draw and kept.measured and read(kept).state == _COMPLETE
                for kept in pool[1:]
            )
            if spends:
                content = _spent_only(match)
        if slot.waiting is not None:
            _settle_waiting(mirror, slot.waiting.number, _FILLED)
        measured = _parsed_trial_outcome(content.user_attrs.get(TRIAL_OUTCOME_ATTR))
        assert measured is not None  # kept_attempts takes only attempts with an outcome.
        events, boundary = _recorded_outcome_events(mirror)
        numbers = {outcome.sequence for outcome, _ in events}
        ended = told.get(match.owner.trial.user_attrs[ATTEMPT_ID_ATTR])
        if ended is None or ended.sequence in numbers:
            sequence, tripped = max({reserved, *numbers}) + 1, None
        else:
            sequence, tripped = ended.sequence, ended.abort
        row = _adopted_row(phase, mirror, slot, content, asked, measured, sequence, tripped)
        row.user_attrs[TRIED_UNDER_ATTR] = min(phase.n_trials, match.tried_under)
        # While the target holds them all, the attempts that spent a trial fill their slots before
        # the score does. A score settles what is left, and without one an owed retry stays for the
        # slot that continues it.
        others = [
            kept
            for kept in (fits if finished else pool)
            if kept.draw == match.draw
            and kept is not match
            and kept is not scorer
            and (
                row.state == _COMPLETE
                or not ((replayed and kept.counted) or kept is retrying.get(match.draw))
            )
        ]
        settled = others if finished else []
        # A score settles them for good. Without one, a trial that the target only has no room for
        # counts again once it has.
        passed = [kept for kept in others if kept.forfeits or row.state == _COMPLETE]
        if passed:
            row.user_attrs[PASSED_OVER_ATTR] = [
                kept.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for kept in passed
            ]
        if row.state == optuna.trial.TrialState.COMPLETE:
            row.system_attrs.update(tpe_feasibility(phase, experiment, row))
        if asked is not None:
            # Completing the proposal directly skips TPE's after_trial hook. Keep the
            # feasibility information the live study receives with the adopted row.
            for key, attr in row.system_attrs.items():
                mirror._storage.set_trial_system_attr(asked._trial_id, key, attr)
            _finish_asked(mirror, asked._trial_id, row.state, row.value, row.user_attrs)
        else:
            mirror.add_trial(row)
        for taken in (match, *settled):
            pool.remove(taken)
        held.add(match.draw)
        if origin is not None and boundary < recovered <= max({sequence, *numbers}):
            mirror.set_user_attr(PHASE_RECOVERY_ATTR, origin.user_attrs[PHASE_RECOVERY_ATTR])
        state = _load_phase_policy_state(mirror, experiment)
        stops = state.abort is not None and not _standing_abort(phase, mirror, state)[1]
        streak, abort = state.consecutive_failures, None
        if (
            state.abort is None
            and streak >= phase.max_consecutive_failures
            and row.number in state.streak
        ):
            # As before a launch, a raise since a crash in the streak starts the count anew. A streak
            # of outcomes that nothing reads again stops this study only while it stops the origin.
            stops = not raised_after_crashes(phase, mirror, state) if match.rereads else stopped
            if stops:
                # Another of the failures can have ended last. The abort counts them all.
                if sequence < state.max_sequence:
                    sequence = reserved = state.max_sequence + 1
                abort = _failure_policy_abort_record(
                    phase,
                    consecutive_failures=streak,
                    completion_sequence=sequence,
                    trial_target=phase.n_trials,
                )
            elif not match.rereads:
                _record_recovery_boundary(mirror, phase)
        queued = replayed and match.queued and scorer is None
        if queued:
            queue_rerun(mirror, row)
        recovery = mirror.user_attrs.get(PHASE_RECOVERY_ATTR)
        yield Adopt(match, row, slot.waiting, abort, stops, recovery, spends, queued)
        if queued:
            yield Launch(Slot(row), None, waits=True)
            launching.add(row.number)


def assumed_reader(experiment: Experiment, assumed: optuna.trial.TrialState) -> Reader:
    """Read every attempt as a projection must: re-reads end in ``assumed``, the rest as recorded.

    :param Experiment experiment: Config whose bounds a stand-in measurement satisfies.
    :param optuna.trial.TrialState assumed: COMPLETE or FAIL.
    :return Reader: The reader.
    """

    def read(candidate: _Candidate) -> optuna.trial.FrozenTrial:
        """Project a kept attempt without opening its evidence.

        :param _Candidate candidate: The kept attempt filling a projected slot.
        :return optuna.trial.FrozenTrial: The kept row with any assumed verdict applied.
        """
        if not candidate.rereads:
            return candidate.content
        trial = copy.copy(candidate.content)
        value, attrs = _assumed_verdict(experiment, candidate.owner.study, assumed)
        trial.state, trial.value = assumed, value
        trial.user_attrs = {**trial.user_attrs, **attrs}
        return trial

    return read


def _evidence_reader(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    deadline: Deadline | None,
    reader_generation_id: str,
) -> Reader:
    """Read each taken attempt from its kept evidence when it needs a new verdict.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: The adopting study.
    :param Sequence[optuna.Study] others: Every other study whose attempts can share a directory with the ones to read.
    :param Deadline | None deadline: The deadline a re-read stops at.
    :param str reader_generation_id: Generation that owns any supervised tracker work.
    :return Reader: The reader.
    """
    root = _experiment_dir(experiment)
    attempts = producing_attempts(
        (study, *(other for other in others if other.study_name != study.study_name)), root=root
    )
    launches = directory_launches(attempts, root)
    producing: dict[str, Experiment | WinnerIntegrityError] = {}
    # The walk ranks attempts by their results before it takes one.
    done: dict[str, optuna.trial.FrozenTrial] = {}
    before = len(study.get_trials(deepcopy=False))

    def read(candidate: _Candidate) -> optuna.trial.FrozenTrial:
        """Read a kept attempt under the current settings when it needs a new verdict.

        :param _Candidate candidate: The kept attempt filling the next slot.
        :raises PhaseTimeoutError: The invocation deadline expires before or during the re-read.
        :raises TrackingTargetUnavailableError: The tracker cannot supply a verdict yet.
        :return optuna.trial.FrozenTrial: Carried content or the result of re-reading.
        """
        nonlocal deadline
        trial = candidate.owner.trial
        # A rerun goes on from the rows this run wrote and makes every other read again.
        if deadline is not None and len(study.get_trials(deepcopy=False)) > before:
            deadline = deadline._replace(finished=True)
        _require_reread_time(experiment, phase, deadline)
        if not candidate.rereads:
            return candidate.content
        attempt_id = trial.user_attrs[ATTEMPT_ID_ATTR]
        if attempt_id in done:
            return done[attempt_id]
        log.info(
            "Phase %s re-reading trial %d of study %s.",
            phase.name,
            trial.number,
            candidate.owner.study.study_name,
        )
        owner = attempts.get(attempt_id)
        physical = trial if owner is None else owner.trial
        seconds = _trainer_seconds(physical)
        outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        # A trainer that failed or timed out holds no result for any reading.
        if (
            seconds is None
            or outcome is None
            or not isinstance(physical.user_attrs.get(OVERRIDES_ATTR), str)
        ):
            _require_reread_time(experiment, phase, deadline)
            return trial
        record = None
        with contextlib.suppress(ProcessCleanupUncertainError):
            record = _trial_attempt(physical, candidate.owner.phase, root)
        if record is None or record.generation_id is None or record.trial_dir is None:
            _require_reread_time(experiment, phase, deadline)
            return trial
        result: TrialResult
        try:
            baseline = read_evidence_baseline(record.attempt_dir)
            if record.generation_id not in producing:
                try:
                    producing[record.generation_id] = _load_generation_experiment(
                        _experiment_dir(experiment), record.generation_id
                    )
                except WinnerIntegrityError as exc:
                    producing[record.generation_id] = exc
            launched = producing[record.generation_id]
            if isinstance(launched, WinnerIntegrityError):
                raise ValueError(str(launched))
            earlier_attempts = directory_history(
                launches,
                record.trial_dir,
                candidate.owner.rows,
                trial,
                attempts,
                attempt_id=record.attempt_id,
            )
            result = read_finished_attempt(
                earlier_attempts,
                physical,
                record,
                producing=launched,
                reading=experiment,
                gates=phase.gates,
                current=experiment,
                trainer_duration=seconds,
                baseline=baseline,
                measurements=candidate.measurements,
                deadline=None if deadline is None else deadline.at,
                reader_generation_id=reader_generation_id,
            )
        except ValueError as exc:
            result = TrialResult(
                metric=None,
                constraints={},
                return_code=0,
                duration_seconds=seconds,
                failure_reason=str(exc),
            )
        # Successful extraction checks the deadline after reading required evidence and before
        # optional position and observation reads. Their cleanup can finish after the deadline.
        if result.metric is None:
            _require_reread_time(experiment, phase, deadline, exhausted=result.deadline_exhausted)
        verdict = result_verdict(result, study)
        if verdict is None:
            assert result.failure_reason is not None
            lost = lost_mlflow_run(
                earlier_attempts,
                record,
                record.generation_id,
                reading=experiment,
                gates=phase.gates,
                current=experiment,
            )
            if lost is None:
                raise _pending_evidence_refusal({record.attempt_id: result.failure_reason})
            result = replace(result, evidence_unreadable=False, failure_reason=lost)
            verdict = ResultVerdict("failure", None, lost)
        attrs = dict(trial.user_attrs)
        attrs.update(record_trial_result(attrs, result))
        if verdict.cause is None:
            attrs.pop(FAILURE_REASON_ATTR, None)
        else:
            attrs[FAILURE_REASON_ATTR] = verdict.cause
        attrs[TRIAL_OUTCOME_ATTR] = _trial_outcome_payload(
            outcome.sequence, verdict.outcome, metric=verdict.metric, cause=verdict.cause
        )
        row = copy.copy(trial)
        row.state = (
            optuna.trial.TrialState.COMPLETE
            if verdict.metric is not None
            else optuna.trial.TrialState.FAIL
        )
        row.value = verdict.metric
        row.user_attrs = attrs
        done[attempt_id] = row
        return row

    return read


class ReadingChanges(NamedTuple):
    """The reading settings that changed since finished trials were read; both texts are empty for none."""

    #: The changed keys.
    keys: str
    #: Each changed key with its old and new value, or :attr:`keys` when the trials were read
    #: under several earlier settings, which have no one old value.
    text: str


@dataclass
class Adoption:
    """What adoption appended to a study: rows by kind, and outcomes a re-read changed."""

    #: The rows taken from other phases, which no other count includes, by number, with the trial
    #: that trained each.
    taken: dict[int, TakenFrom] = field(default_factory=dict)
    #: Those of them whose evidence is read again.
    taken_rereads: int = 0
    rereads: int = 0
    #: Re-read trials whose outcome changed since the study that launched them read it, or ``None``
    #: when :attr:`readings` leaves out that reading, or it had a constraint the config no longer
    #: has: no study records its bound, so whether it rejected the trial is unknown.
    changed: int | None = 0
    #: Finished trainers whose recorded results stand (:attr:`_Candidate.recorded`).
    carried: int = 0
    failures: int = 0
    interrupted: int = 0
    #: Every earlier reading of the re-read trials, or, while none is re-read, the readings that
    #: recorded the carried scores.
    readings: list[JsonObject] = field(default_factory=list)
    #: Re-reads with an artifact gate their measurement never judged and a trial directory gone.
    untested: int = 0
    #: Those gates, as ``<type> <path>``.
    untested_gates: list[str] = field(default_factory=list)
    #: Re-reads of a value file that has no retained copy and whose trial directory is gone.
    unread: int = 0
    #: Those files, by configured path.
    unread_files: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Return the number of the phase's own kept rows appended."""
        return self.rereads + self.carried + self.failures + self.interrupted

    def count(self, step: Adopt, experiment: Experiment, phase: Phase) -> None:
        """Count one adopted row.

        :param Adopt step: The row and the attempt it came from.
        :param Experiment experiment: The config whose metric, constraints and observations
            apply to this reading.
        :param Phase phase: The phase whose gates apply to this reading.
        """
        candidate = step.candidate
        if (source := taken_from(step.row)) is not None:
            self.taken[step.row.number] = source
            self.taken_rereads += candidate.rereads
            return
        if step.spent:
            self.failures += 1
        elif candidate.rereads:
            if not self.rereads:
                self.readings.clear()
            self.readings.extend(candidate.readings)
            self.rereads += 1
            self._count_missing(candidate, experiment, phase)
            producer = candidate.owner.trial
            # A constraint the earlier reading never read rejected nothing under it.
            read = recorded_constraints(producer, experiment)
            earlier = experiment.model_copy(
                update={
                    "constraints": [each for each in experiment.constraints if each.name in read]
                }
            )
            if recorded_reading(candidate.owner.study) not in candidate.readings or any(
                key.startswith(CONSTRAINT_PREFIX) and value is not None
                for key, value in producer.user_attrs.items()
                if key.removeprefix(CONSTRAINT_PREFIX) not in read
            ):
                self.changed = None
            if self.changed is not None:
                self.changed += (_trial_count_state(step.row, experiment), step.row.value) != (
                    _trial_count_state(producer, earlier),
                    producer.value,
                )
        elif candidate.measured:
            self.carried += 1
            reading = candidate.recorded and recorded_reading(candidate.recorded[0])
            if reading and not self.rereads:
                self.readings.append(reading)
        elif candidate.terminal:
            self.failures += 1
        else:
            self.interrupted += 1

    def _count_missing(self, candidate: _Candidate, experiment: Experiment, phase: Phase) -> None:
        """Count a re-read that needs an artifact or value file gone with the trial directory.

        :param _Candidate candidate: The kept attempt being re-read.
        :param Experiment experiment: The config whose reading applies.
        :param Phase phase: The phase whose gates apply to this reading.
        """
        try:
            record = _trial_attempt(
                candidate.owner.trial, candidate.owner.phase, _experiment_dir(experiment)
            )
        except ProcessCleanupUncertainError:
            return
        verdicts = artifact_gate_verdicts(
            record, gates=phase.gates, measurements=candidate.measurements
        )
        if verdicts is not None and verdicts.untested:
            self.untested += 1
            for gate in verdicts.untested:
                label = f"{gate.type} {artifact_path(gate)}"
                if label not in self.untested_gates:
                    self.untested_gates.append(label)
        unread = uncopied_value_files(record, experiment)
        if unread:
            self.unread += 1
            self.unread_files.extend(path for path in unread if path not in self.unread_files)

    def reading_changes(self, reading: JsonObject) -> ReadingChanges:
        """Compare with every earlier reading of the re-read trials, else with those that recorded the carried scores.

        A goal change alone carries scores, so it is reported only when no trial was read under
        another extraction.

        :param JsonObject reading: The current reading settings.
        :return ReadingChanges: The changed keys, with their values when one earlier reading
            holds every old value. Pairing the values of several would show a config change
            nobody made.
        """
        moved = [
            _extracted_reading(each) for each in self.readings if not same_extraction(each, reading)
        ]
        current = _extracted_reading(reading) if moved else reading
        earlier: list[JsonObject] = []
        for previous in moved or self.readings:
            if previous not in earlier:
                earlier.append(previous)
        changes = [
            each for previous in earlier for each in _changed_payload_keys(previous, current)
        ]
        keys = ", ".join(sorted({path for path, _, _ in changes}))
        return ReadingChanges(keys, format_changed_keys(changes) if len(earlier) == 1 else keys)

    def changed_reading(self, reading: JsonObject) -> str:
        """Name the reading settings that changed for the adopted scores.

        :param JsonObject reading: The phase's current reading settings.
        :return str: ``reading settings changed (<keys>): ``, or empty for no changes.
        """
        changes = self.reading_changes(reading).text
        return f"reading settings changed ({changes}): " if changes else ""

    def describe(self, *, planned: bool) -> str:
        """Name the finished trials the phase reuses, which a dry run and a run both report.

        :param bool planned: Whether the rows are a dry run's plan rather than rows a run wrote.
        :return str: One clause; empty when only failed and interrupted trials were adopted,
            which the phase may train again.
        """
        parts = []
        if self.rereads:
            # The count compares with the launching study's outcomes, which a later reading replaced.
            counted = (
                not planned
                and self.changed is not None
                and all(same_extraction(each, self.readings[0]) for each in self.readings)
            )
            notes = [f"{self.changed} changed outcome"] if counted else []
            could = "cannot" if planned else "could not"
            for count, verb, names, tail in (
                (self.untested, "pass", self.untested_gates, "gone"),
                (self.unread, "read", self.unread_files, "gone and prune kept no copy"),
            ):
                if count:
                    whose = (
                        "its trial directory is" if count == 1 else "their trial directories are"
                    )
                    notes.append(f"{count} {could} {verb} {', '.join(names)}: {whose} {tail}")
            parts.append(
                f"re-read {plural(self.rereads, 'finished trial')}"
                + (f" ({'; '.join(notes)})" if notes else "")
            )
        if self.carried:
            keep = "keep" if planned else "kept"
            parts.append(f"{keep} {plural(self.carried, 'finished trial')} as recorded")
        return ", ".join(parts)


def _write_adopted(study: optuna.Study, step: Adopt, *, launch_follows: bool) -> None:
    """Append one adopted row to the live study, after settling the queued rerun it fills.

    Taking a kept attempt launches nothing, so a row records the abort its streak trips only
    when the next slot needs a launch.

    :param optuna.Study study: The live study.
    :param Adopt step: The row.
    :param bool launch_follows: Whether the slot after this row needs a launch.
    """
    _retire_partial_decision(study)
    if step.waiting is not None:
        _settle_waiting(study, step.waiting.number, _FILLED)
    study.add_trial(_with_abort(step) if launch_follows else step.row)
    if step.recovery != study.user_attrs.get(PHASE_RECOVERY_ATTR):
        study.set_user_attr(PHASE_RECOVERY_ATTR, step.recovery)
    if step.queued:
        queue_rerun(study, step.row)


def _with_abort(step: Adopt) -> optuna.trial.FrozenTrial:
    """Return an adopted row carrying the abort its streak trips, for a launch to stop at.

    :param Adopt step: The row and the abort its outcome trips, if any.
    :return optuna.trial.FrozenTrial: The row, with the abort in its outcome when there is one.
    """
    if step.abort is None:
        return step.row
    row = copy.copy(step.row)
    outcome: object = row.user_attrs[TRIAL_OUTCOME_ATTR]
    assert isinstance(outcome, dict)
    row.user_attrs = {
        **row.user_attrs,
        TRIAL_OUTCOME_ATTR: {
            **outcome,
            "sequence": step.abort["completion_sequence"],
            TRIAL_OUTCOME_ABORT_KEY: step.abort,
        },
    }
    return row


def _partial_replay(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    pool: Sequence[_Candidate],
) -> _PartialReplay | None:
    """Find the study's own accepted boundary, or the newest one of the same search it can replay without allocating work.

    Trials re-read under the new settings are assumed to measure. A boundary whose recorded trials then leave nothing to rank is none to replay.

    :param Experiment experiment: Current config.
    :param Phase phase: Phase whose requested target governs the boundary.
    :param optuna.Study study: The addressed study before adoption.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Sequence[_Candidate] pool: Kept attempts missing from the addressed study.
    :return _PartialReplay | None: Proof the accepted cohort fits the study, or none.
    """
    trials = study.get_trials(deepcopy=False)
    draws = DrawHistory(trials)
    finished = len(draws.finished)
    if finished >= draws.target(phase):
        return None
    own = accepted_partial(study, experiment, phase)
    if own is not None:
        # The study holds its accepted cohort, and trials another reading trained since fill on.
        return _PartialReplay(own, [], {}) if pool else None
    current = _load_accepted_partial_decision(study)
    if current is not None and current.trial_target >= phase.n_trials:
        return None
    present = {trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in trials}
    available = {
        item.owner.trial.user_attrs[ATTEMPT_ID_ATTR]: item for item in pool if not item.lent
    }
    # The first of several for one configuration goes first in the walk too.
    lent = {
        canonical_json_sha256(item.content.params): item for item in reversed(pool) if item.lent
    }
    for other in reversed(others):
        decision = _load_accepted_partial_decision(other)
        if (
            other.study_name == study.study_name
            or not _at_accepted_partial_target(decision, phase)
            or not _same_search(study, other)
        ):
            continue
        donor_trials = {trial.number: trial for trial in other.get_trials(deepcopy=False)}
        admitted = {
            attempt_id: trial
            for trial in donor_trials.values()
            if isinstance(attempt_id := trial.user_attrs.get(ATTEMPT_ID_ATTR), str)
            and (outcome := _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR)))
            is not None
            and outcome.sequence <= decision.outcome_sequence
        }
        counted = {
            str(trial.user_attrs[ATTEMPT_ID_ATTR]) for trial in _finished_trials(admitted.values())
        }
        roots = {
            attempt_id
            for attempt_id, trial in admitted.items()
            if RERUN_OF_ATTR not in trial.user_attrs
        }
        # The sibling's take stays with it, and so does its failure at a configuration another
        # phase trained (:func:`_by_fit`): this study takes what that phase holds now.
        cells = {key: canonical_json_sha256(trial.params) for key, trial in admitted.items()}
        trained = {
            cells[key]
            for key, trial in admitted.items()
            if trial.state == _COMPLETE and taken_from(trial) is None
        }
        lendable = dict(lent)
        taken = {
            key: lendable.pop(cells[key], None)
            for key, trial in admitted.items()
            if taken_from(trial) is not None
            or (key in counted and cells[key] in lent and cells[key] not in trained)
        }
        required = counted - present - taken.keys()
        lends = sum(candidate is not None for candidate in taken.values())
        if (
            len(counted) != decision.finished_trials
            or finished + len(required) + lends > phase.n_trials
            or not required <= available.keys()
        ):
            continue
        missing = required | ((roots - present) & available.keys())
        represented = present | missing
        retry_sources: dict[str, str] = {}
        for attempt_id in missing:
            ancestors = _rerun_chain(donor_trials, admitted[attempt_id])
            next(ancestors)
            # An uncounted retry stays in directory history. Only a represented ancestor
            # can hold the local retry link.
            for parent in ancestors:
                predecessor = parent.user_attrs.get(ATTEMPT_ID_ATTR)
                if isinstance(predecessor, str) and predecessor in represented:
                    retry_sources[attempt_id] = predecessor
                    break
        fills = {**{attempt_id: available[attempt_id] for attempt_id in missing}, **taken}
        attempts = [fill for attempt_id in admitted if (fill := fills.get(attempt_id)) is not None]
        replay = _PartialReplay(decision, attempts, retry_sources)
        probe = mirror_study(experiment, phase, study, study_name=study.study_name)
        placed = [
            step.candidate
            for step in walk(
                experiment,
                phase,
                probe,
                list(attempts),
                assumed_reader(experiment, _COMPLETE),
                replay=replay,
            )
            if isinstance(step, Adopt)
        ]
        if required <= {
            item.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for item in placed
        } and has_partial_result(probe, experiment, phase):
            return replay._replace(attempts=placed)
    return None


def carry_partial_decision(
    study: optuna.Study, experiment: Experiment, phase: Phase, replay: _PartialReplay
) -> bool:
    """Accept the replayed timeout boundary with this study's durable counts.

    Nothing is accepted without a result of the phase's own (:func:`phasesweep.engine.selection.has_partial_result`), as when a deadline ends a live phase, so the run trains the rest of the target.

    :param optuna.Study study: The study holding the whole accepted cohort.
    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param _PartialReplay replay: The decision whose timeout scope carries.
    :return bool: Whether the combined cohort is partial and has such a result, so its boundary was written.
    """
    trials = study.get_trials(deepcopy=False)
    draws = DrawHistory(trials)
    finished = len(draws.finished)
    if finished >= draws.target(phase) or not has_partial_result(study, experiment, phase):
        return False
    _record_accepted_partial_decision(
        study,
        phase,
        outcome_sequence=_recorded_outcome_sequence(study),
        finished_trials=finished,
        measured_trials=_measured_trial_count(trials),
        timeout_scope=replay.decision.timeout_scope,
    )
    return True


def _replay_walk(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: Sequence[_Candidate],
    read: Reader,
    *,
    replay: _PartialReplay,
    origin: optuna.Study | None,
) -> Iterator[Adopt | Launch]:
    """Place an accepted cohort, then fill the slots after it with other kept attempts.

    Kept attempts the cohort does not hold fill the slots after it through the ordinary walk.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: In-memory copy of the study, advanced as slots fill.
    :param Sequence[_Candidate] pool: Every kept attempt the study is missing.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param _PartialReplay replay: The accepted cohort and its retry links.
    :param optuna.Study | None origin: The study whose failure record the rows keep.
    :return Iterator[Adopt | Launch]: The slots in allocation order.
    """
    rest = list(pool)
    for step in walk(
        experiment, phase, mirror, list(replay.attempts), read, replay=replay, origin=origin
    ):
        assert isinstance(step, Adopt)  # A replay ends at a slot it cannot fill.
        rest.remove(step.candidate)
        yield step
    # The study's own accepted result, which places nothing above, would allocate no slot below.
    _retire_partial_decision(mirror)
    yield from walk(experiment, phase, mirror, rest, read, origin=origin)


def adopt_kept_attempts(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    deadline: Deadline | None,
    reader_generation_id: str,
    *,
    lending: Lending,
    launched_under: EnvironmentIdentity | None,
) -> Adoption:
    """Append the kept attempts and lent results that fill the study's next slots, re-reading finished ones.

    Rows are written one at a time, each once the slot after it is known, so a stop keeps every
    row written. Before the first launch, a compatible study's accepted partial cohort is placed
    first (:func:`_replay_walk`).

    :param Experiment experiment: Current reading and budget settings.
    :param Phase phase: Phase whose target and failure policy apply.
    :param optuna.Study study: The live study, with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Deadline | None deadline: The deadline a re-read stops at.
    :param str reader_generation_id: Generation that owns any tracker reader.
    :param Lending lending: What other phases trained for the phase.
    :param EnvironmentIdentity | None launched_under: The phase's launch environment, or
        ``None`` before the first launch, when a replay needs no environment check.
    :raises StudyFingerprintMismatchError: A kept trial would mix trainer environments after launch.
    :raises PhaseTimeoutError: The deadline stopped a read before its row was committed.
    :raises StudySchemaMismatchError: A kept success lacks its training record.
    :raises TrackingTargetUnavailableError: A tracker gave no answer for a finished attempt.
    :return Adoption: What was appended.
    """
    adoption = Adoption()
    if _recorded_identity(study) is None:
        return adoption
    pool = kept_attempts(experiment, phase, study, others, lending)
    # Rows past a standing abort are new work, so adoption adds them, through the ordinary walk
    # or a sibling's partial cohort alike, only once the abort is retired, as before a launch.
    abort, retired = _standing_abort(phase, study, _load_phase_policy_state(study, experiment))
    if not _allocated_generations(study):
        # An interruption may have cut the adoption short. The walk judges the rows once all are in.
        abort, retired = None, True
    replay = (
        _partial_replay(experiment, phase, study, others, pool)
        if launched_under is None and others and retired
        else None
    )
    # The recovery boundary comes before the first row past a retired abort.
    if abort is not None and replay is not None:
        _record_recovery_boundary(study, phase)
    elif pool and abort is not None:
        probe = mirror_study(experiment, phase, study, study_name=study.study_name)
        first = next(
            walk(experiment, phase, probe, list(pool), assumed_reader(experiment, _COMPLETE)), None
        )
        if not retired or not isinstance(first, Adopt):
            pool = []
        else:
            _record_recovery_boundary(study, phase)
    if pool:
        mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
        readable = lending.studies or others
        read = _evidence_reader(experiment, phase, study, readable, deadline, reader_generation_id)
        origin = failure_origin(study, others, pool)
        held: list[Adopt] = []

        def flush(launch_follows: bool) -> None:
            """Write and count the held adoptions once the following slot is known.

            :param bool launch_follows: Whether a new trial follows these rows.
            """
            for row in held:
                _write_adopted(study, row, launch_follows=launch_follows)
                adoption.count(row, experiment, phase)
            held.clear()

        def read_after_flush(candidate: _Candidate) -> optuna.trial.FrozenTrial:
            """Read the next kept attempt after committing any held adoption.

            :param _Candidate candidate: The attempt filling the next slot.
            :raises PhaseTimeoutError: The invocation deadline stops the next read.
            :raises TrackingTargetUnavailableError: The tracker cannot supply a verdict yet.
            :return optuna.trial.FrozenTrial: The row under the current reading settings.
            """
            # The walk reads only for a slot a kept attempt fills, so the held row is followed by
            # no launch, and writing it first keeps it across a stop during this read. An
            # interrupted attempt needs no read and trips no abort, so the finished row before it
            # stays held for a launch that follows them both.
            if candidate.terminal:
                flush(False)
            return read(candidate)

        def continues() -> bool:
            """Say whether the phase trains on past these rows rather than carry a boundary.

            :return bool: Whether no replayed boundary will be accepted.
            """
            return replay is None or not has_partial_result(mirror, experiment, phase)

        steps = (
            walk(experiment, phase, mirror, pool, read_after_flush, origin=origin)
            if replay is None
            else _replay_walk(
                experiment, phase, mirror, pool, read_after_flush, replay=replay, origin=origin
            )
        )
        launches = False
        for step in steps:
            if isinstance(step, Launch):
                # Kept attempts that follow go in before it starts, and one of them can score.
                launches = True
            else:
                if launched_under is not None:
                    _validate_environment_cohort(
                        study,
                        phase,
                        launched_under,
                        (step.row,),
                        root=_experiment_dir(experiment),
                    )
                held.append(step)
        # The kept attempts ran out, so any slot left launches.
        launches = launches or next_slot(mirror, experiment, phase) is not None
        flush(launches and continues())
    if replay is not None:
        carry_partial_decision(study, experiment, phase, replay)
    if rows := adoption.describe(planned=False):
        changed = adoption.changed_reading(reading_settings(experiment, phase))
        report.info(progress_line(experiment, phase, (), note=changed + rows, note_label=""))
    return adoption


def launch_batch(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending,
) -> int:
    """Bound launches before the next slot a kept attempt or another phase's result could fill.

    Launches stop at that slot so adoption runs again; with none, the whole remaining target
    launches. A phase with undrawn cells also stops after its queued reruns and those cells, since
    retries are queued only after the last cell is drawn.

    :param Experiment experiment: Current config.
    :param Phase phase: Phase whose target applies.
    :param optuna.Study study: The study about to launch trials.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Lending lending: What other phases trained for the phase.
    :return int: Maximum launches before checking kept attempts again.
    """
    trials = study.get_trials(deepcopy=False)
    draws = DrawHistory(trials)
    remaining = max(0, draws.target(phase) - len(draws.finished))
    if undrawn := draws.undrawn(phase):
        waiting = sum(trial.state == optuna.trial.TrialState.WAITING for trial in trials)
        remaining = min(remaining, waiting + undrawn)
    pool = kept_attempts(experiment, phase, study, others, lending)
    if not pool:
        return remaining
    mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
    launches = 0
    for step in walk(
        experiment,
        phase,
        mirror,
        pool,
        assumed_reader(experiment, optuna.trial.TrialState.COMPLETE),
        through_launches=True,
    ):
        if isinstance(step, Launch):
            launches += 1
        else:
            return min(max(1, launches), remaining)
    # Only a finite search has attempts that wait for its sampler (:func:`phasesweep.engine.taking.lend`).
    if not draws_adaptively(phase) or all(kept.unasked for kept in pool):
        return remaining
    sampler = study.sampler
    assert isinstance(sampler, _DistinctSampler)  # The sampler of every phase that draws.
    # The draws that start together see each other running, and which ones follow depends on their
    # results. One that a kept attempt or another phase's result fills waits for the next batch.
    mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
    held = {kept.draw for kept in pool}
    for launches in range(min(phase.n_jobs, remaining)):
        trial = mirror.ask()
        _suggest_all(trial, phase)
        if configuration_id(phase.search_space, trial.params) in held:
            return max(1, launches)
        if phase.sampler.type == "tpe":
            position = _draw_positions(mirror.get_trials(deepcopy=False))[trial.number]
            sampler.settle(position, trial.params)
    return min(phase.n_jobs, remaining)
