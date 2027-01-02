"""Re-read a phase's kept attempts into the study its current reading settings address.

:func:`walk` gives the study a row for each trial the phase spent (:func:`phasesweep.engine.candidates.phase_history`), then fills its open slots with results of other phases. An interrupted attempt is copied as interrupted, so the ordinary rerun continues it. Each row is one storage write, so an interruption keeps every row written.
"""

from __future__ import annotations

import contextlib
import copy
import heapq
import logging
import time
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    distinct_trials,
    draws_whole_groups,
    sampler_search_space,
)
from phasesweep.engine.attempts import (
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
    _Candidate,
    _next_kept,
    _read_one,
    _spent_only,
    phase_history,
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
    addressed_by,
    draw_settings,
    format_changed_keys,
    reading_settings,
    recorded_reading,
    same_extraction,
)
from phasesweep.engine.launch_environment import (
    _environment_difference,
    _validate_environment_cohort,
    phase_environment,
    replay_environment,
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
    left_target,
    taken_from,
    tpe_feasibility,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.selection import accepted_partial, has_partial_result
from phasesweep.engine.state import (
    ASSUMED_ATTR,
    ATTEMPT_ID_ATTR,
    CONSTRAINT_PREFIX,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    LEFT_UNDER_ATTR,
    OVERRIDES_ATTR,
    PASSED_OVER_ATTR,
    PHASE_RECOVERY_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
    PhaseIdentityRecord,
    _parsed_trial_outcome,
    _ParsedTrialOutcome,
    _recorded_identity,
    _released_trials,
    _trainer_ended,
    _trainer_seconds,
    _trial_outcome_payload,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _AcceptedPartialDecision,
    _allocated_generations,
    _at_accepted_partial_target,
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
)
from phasesweep.engine.taking import Lending, attempt_readings, draws_by_result, gate_measurements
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
    directory_history,
    directory_launches,
    numbered_trials,
    producing_attempts,
)
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.evidence.baseline import artifact_path, read_evidence_baseline
from phasesweep.run_report import progress_line, report
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    json_object,
)
from phasesweep.runtime.terminal import plural

log = logging.getLogger(__name__)

#: Outcomes of attempts another study can take: a fatal outcome is no training result.
_ADOPTED_OUTCOMES = frozenset({"success", "failure", "interrupted"})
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
        replay_environment(experiment, phase, study),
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


def _reached_target(study: optuna.Study, draws: DrawHistory) -> int:
    """Return the target the study spent or let lapse, zero if it stopped short.

    :param optuna.Study study: Study whose search and target applied before the edit.
    :param DrawHistory draws: Its draws, including any retries still owed.
    :return int: The target that can close a retry on a later edit.
    """
    target = study.user_attrs.get(TRIAL_TARGET_ATTR)
    if not isinstance(target, int) or draws.pending or not draws.finished:
        return 0
    if len(draws.finished) >= target:
        return target
    # A streak stop can leave every allocated row terminal with draws still to make.
    # Only the original search tells whether those slots lapsed.
    record = _recorded_identity(study)
    assert record is not None
    prior = json_object(record["payload"]["phase"])
    phase = Phase.model_validate(
        {"name": prior["name"], "n_trials": target, **draw_settings(prior)}
    )
    return 0 if draws.budget(phase).remaining else target


def _retry_thresholds(
    phase: Phase, histories: Mapping[optuna.Study, DrawHistory], retained: set[object]
) -> Counter[object]:
    """Find the target each retained attempt must pass before another retry.

    Each study carries the threshold of each attempt it kept. Read newest first
    so an earlier, wider search cannot charge an already discounted attempt again
    when a raise adds other values. A later expansion still spends its own raise.

    :param Phase phase: Phase whose target is being applied.
    :param Mapping[optuna.Study, DrawHistory] histories: Earlier studies and their draws.
    :param set[object] retained: Attempts that still fit the search.
    :return Counter[object]: Retry threshold by attempt ID.
    """
    finite = distinct_trials(phase) is not None
    left_under: Counter[object] = Counter()
    for other in sorted(histories, key=lambda study: study._study_id, reverse=True):
        draws = histories[other]
        target = _reached_target(other, draws)
        removed = (
            sum(row.user_attrs.get(ATTEMPT_ID_ATTR) not in retained for row in draws.finished)
            if finite
            else 0
        )
        for row in draws.finished:
            attrs = row.user_attrs
            threshold = max(target, left_target(phase, row))
            if threshold > phase.n_trials:
                threshold = max(phase.n_trials, threshold - removed)
            for attempt in (attrs.get(ATTEMPT_ID_ATTR), *attrs.get(PASSED_OVER_ATTR, ())):
                if removed and attempt in left_under:
                    continue
                left_under[attempt] = max(left_under[attempt], threshold)
    return left_under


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
    current_trials = study.get_trials(deepcopy=False)
    present: set[object] = set()
    for trial in current_trials:
        present.add(trial.user_attrs.get(ATTEMPT_ID_ATTR))
        present.update(trial.user_attrs.get(PASSED_OVER_ATTR, ()))
    taken = [
        _Candidate(
            owner=each.owner,
            draw=configuration_id(each.owner.trial.params),
            recorded=each.recorded,
            measurements=each.measurements,
            lent=not each.continued,
            unasked=each.unasked,
            retest=each.retest,
        )
        for each in lending.attempts
        if each.owner.trial.user_attrs[ATTEMPT_ID_ATTR] not in present
    ]
    lent = [kept for kept in taken if kept.lent]
    record = _recorded_identity(study)
    others = [other for other in others if other.study_name != study.study_name]
    if record is None or not (others or lending.former):
        return taken
    payload = _identity_payload(experiment, phase, _recorded_inheritance(record))
    current = reading_settings(experiment, phase)
    # A row's values were read under its own study's reading (its address), so a study whose
    # extraction matches holds the attempt's current result whether it launched, re-read or
    # carried it. Two such studies hold the same measurement, so taking the newest is right.
    recorded: dict[str, tuple[optuna.Study, optuna.trial.FrozenTrial]] = {}
    readings: dict[str, list[JsonObject]] = {}
    has_artifacts = any(artifact_path(gate) is not None for gate in phase.gates)
    pool = [kept for kept in taken if not kept.lent]
    study_rows = {other: numbered_trials(other.get_trials(deepcopy=False)) for other in others}
    study_rows[study] = numbered_trials(current_trials)
    owners = producing_attempts(
        (study, *others), root=_experiment_dir(experiment), study_rows=study_rows
    )
    for other in (*others, study):
        rows = study_rows[other]
        reading = recorded_reading(other)
        matches = same_extraction(reading, current)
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
    # The producer owns the row, but a borrower may have been the only phase that
    # checked an artifact before prune removed it.
    judged = (
        attempt_readings(lending.studies or (*others, study), set(owners)) if has_artifacts else {}
    )
    drawn = {
        other.study_name: redrawn_params(
            experiment, other, payload, phase, trials=study_rows[other].values()
        )
        for other in others
    }
    history = (*lending.former, *others)
    same_search = {other.study_name: _same_search(study, other) for other in history}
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
        if (
            kept is not None
            and kept[1].state != _COMPLETE
            and kept[0].study_name != name
            and not addressed_by(kept[0].study_name, study.study_name)
        ):
            # A failure that a study under other settings re-read is no measurement: the evidence
            # is read again, so a directory restored since then is scored.
            kept = None
        same = same_search[name]
        read = readings.get(attempt_id, [])
        pool.append(
            _Candidate(
                owner=owner._replace(trial=_as_drawn(owner.trial, params, same_search=same)),
                draw=configuration_id(params),
                recorded=kept and (kept[0], _as_drawn(kept[1], params, same_search=same)),
                measurements=gate_measurements(owner, judged.get(attempt_id, ())),
                readings=[each for each in read if same_extraction(each, current)] or read,
            )
        )
    # Lent ones first, so that they never break off a failure streak the phase's own trials end on.
    pool = [*lent, *_allocation_order(pool)]
    retained = present | {each.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for each in pool}
    histories: dict[optuna.Study, DrawHistory] = {}
    allocations: dict[object, int] = {}
    independent: dict[object, str] = {}
    spent: set[object] = set()
    queued: set[object] = set()
    # A search can defer a group until its target grows. Keep the order it established
    # before filling gaps from earlier searches that admitted the groups differently.
    for other in sorted(history, key=lambda s: (not same_search[s.study_name], s._study_id)):
        if other not in study_rows:
            study_rows[other] = numbered_trials(other.get_trials(deepcopy=False))
        rows = study_rows[other]
        trials = list(rows.values())
        draws = DrawHistory(trials)
        for draw_number, key in draws.draw_keys(repeated_only=True).items():
            independent.setdefault(rows[draw_number].user_attrs.get(ATTEMPT_ID_ATTR), key)
        histories[other] = draws
        # A loan's launch time belongs to its producer. Only the borrower's row
        # says which draw came first, and a later replay must not move it.
        for row in trials:
            if (attempt := row.user_attrs.get(ATTEMPT_ID_ATTR)) is not None:
                allocations.setdefault(attempt, len(allocations))
        spent.update(row.user_attrs.get(ATTEMPT_ID_ATTR) for row in draws.finished)
        queued.update(
            rows[number].user_attrs.get(ATTEMPT_ID_ATTR)
            for row in trials
            if row.state == optuna.trial.TrialState.WAITING
            and isinstance(number := row.user_attrs.get(RERUN_OF_ATTR), int)
        )
    left_under = _retry_thresholds(phase, histories, retained)
    whole_groups = draws_whole_groups(phase)
    return [
        each._replace(
            draw=independent.get(each.owner.trial.user_attrs[ATTEMPT_ID_ATTR], each.draw),
            left_under=left_under[each.owner.trial.user_attrs[ATTEMPT_ID_ATTR]],
            allocation=allocations.get(each.owner.trial.user_attrs[ATTEMPT_ID_ATTR]),
            counted=each.owner.trial.user_attrs[ATTEMPT_ID_ATTR] in spent,
            queued=whole_groups and each.owner.trial.user_attrs[ATTEMPT_ID_ATTR] in queued,
        )
        for each in pool
    ]


class Slot(NamedTuple):
    """The next trial a study's run would allocate."""

    #: The row this slot reruns, or ``None`` for a new draw.
    rerun: optuna.trial.FrozenTrial | None
    #: The queued WAITING rerun that holds the slot, if one does.
    waiting: optuna.trial.FrozenTrial | None = None


#: Why a queued rerun that a kept attempt fills never launches.
_FILLED = "a kept attempt of the phase finished this rerun"


def needs_results(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase,
    draws: DrawHistory | None = None,
) -> bool:
    """Say whether the phase can take a result for a new draw or a draw still without a score.

    :param optuna.Study study: The addressed study.
    :param Experiment experiment: Config whose bounds decide whether an accepted result stands.
    :param Phase phase: Phase whose target applies.
    :param DrawHistory | None draws: Current study snapshot, read from the study if omitted.
    :return bool: Whether to consult other phases' training.
    """
    if draws is None:
        draws = DrawHistory(study.get_trials(deepcopy=False))
    return (
        len(draws.finished) < draws.target(phase) or not draws.tries.keys() <= draws.measured
    ) and accepted_partial(study, experiment, phase) is None


def next_slot(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase,
    launching: Collection[int] = (),
    *,
    draws: DrawHistory | None = None,
) -> Slot | None:
    """Return the trial a run of the study allocates next: the one budget rule.

    An interrupted draw that no trial finished runs first, then a queued rerun, then the other reruns :func:`_scheduled_reruns` owes, then a new draw, and every slot spends one trial of the target. A study an accepted partial result ends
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
    scheduled = [
        trial for trial in _scheduled_reruns(draws, phase) if trial.number not in launching
    ]
    if scheduled and draws.positions[scheduled[0].number] not in draws.tries:
        return Slot(scheduled[0])
    by_number = {trial.number: trial for trial in trials}
    for trial in trials:
        if trial.state == optuna.trial.TrialState.WAITING and RERUN_OF_ATTR in trial.user_attrs:
            source = trial.user_attrs[RERUN_OF_ATTR]
            assert type(source) is int  # _draw_positions validated the link.
            if source not in launching:
                return Slot(by_number[source], trial)
    return Slot(scheduled[0]) if scheduled else Slot(None)


class Adopt(NamedTuple):
    """A slot a kept attempt fills."""

    candidate: _Candidate
    #: The row to append, after the WAITING rerun it settles, if any.
    row: optuna.trial.FrozenTrial
    waiting: optuna.trial.FrozenTrial | None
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
    study: optuna.Study, asked: optuna.trial.FrozenTrial, row: optuna.trial.FrozenTrial
) -> None:
    """Finish the in-memory trial a slot's proposal was asked on, keeping its parameters.

    :param optuna.Study study: An in-memory copy.
    :param optuna.trial.FrozenTrial asked: The trial.
    :param optuna.trial.FrozenTrial row: The state, value and attributes it finishes with.
    """
    for key, attr in row.system_attrs.items():
        study._storage.set_trial_system_attr(asked._trial_id, key, attr)
    for key, attr in row.user_attrs.items():
        study._storage.set_trial_user_attr(asked._trial_id, key, attr)
    study._storage.set_trial_state_values(asked._trial_id, row.state, row.values)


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
        # An attempt that left nothing to score ends no streak under the settings that say so.
        abort=None if measured.outcome == "interrupted" else abort,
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


def _assumed_row(
    experiment: Experiment,
    phase: Phase | None,
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    attrs: Mapping[str, object],
) -> optuna.trial.FrozenTrial:
    """Build the row of a trial that is assumed to measure, as the live sampler would keep it.

    :param Experiment experiment: Config whose bounds the measurement satisfies.
    :param Phase | None phase: The phase, or ``None`` for one that left the config.
    :param optuna.Study study: The copy that gets it.
    :param optuna.trial.FrozenTrial trial: The trial, or the one it reruns.
    :param Mapping[str, object] attrs: Further user attributes.
    :return optuna.trial.FrozenTrial: The row.
    """
    value, assumed = _assumed_verdict(experiment, study, _COMPLETE)
    row = optuna.trial.create_trial(
        state=_COMPLETE,
        value=value,
        params=dict(trial.params),
        distributions=trial.distributions,
        system_attrs=dict(trial.system_attrs),
        user_attrs={**attrs, **assumed},
    )
    if phase is not None:
        row.system_attrs.update(tpe_feasibility(phase, experiment, row))
    return row


def finish_assumed(
    experiment: Experiment,
    phase: Phase | None,
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
) -> None:
    """Finish a RUNNING trial of an in-memory copy as if its trainer had measured.

    :param Experiment experiment: Config whose bounds the measurement satisfies.
    :param Phase | None phase: The phase, or ``None`` for one that left the config.
    :param optuna.Study study: The copy.
    :param optuna.trial.FrozenTrial trial: The trial.
    """
    attrs = {RETURN_CODE_ATTR: 0, DURATION_ATTR: 0.0}
    _finish_asked(study, trial, _assumed_row(experiment, phase, study, trial, attrs))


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
    for other in (*(each.owner.study for each in pool if not each.lent), *others):
        rows = other.get_trials(deepcopy=False)
        held = len(kept & {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in rows})
        if held >= most and other.study_name != study.study_name and _same_search(study, other):
            most, origin = held, other
    return origin


def _place_history(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: list[_Candidate],
    read: Reader,
    origin: optuna.Study | None,
) -> Iterator[Adopt | Launch]:
    """Give the study the trials that the phase spent elsewhere (:func:`phasesweep.engine.candidates.phase_history`), with the order in which they ended.

    Nothing is judged before all of them are in. The study takes the recovery boundary of the one it goes on from as well, and the aborts after it. A changed search starts the failure count anew. Neither reaches a failure that is read under these settings for the first time, so a mistyped metric key stops the phase, whatever else was edited and when.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: In-memory copy of the study, advanced with each row.
    :param list[_Candidate] pool: The kept attempts, in allocation order.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param optuna.Study | None origin: The study that the phase goes on from (:func:`failure_origin`).
    :return Iterator[Adopt | Launch]: The rows, and the retries queued with them.
    """
    founding = not _allocated_generations(mirror)
    told: dict[object, _ParsedTrialOutcome] = {}
    boundary = 0
    if origin is not None:
        events, boundary = _recorded_outcome_events(origin)
        told = {row.user_attrs.get(ATTEMPT_ID_ATTR): outcome for outcome, row in events}
    # The rows this study already launched ended before the ones that join them.
    after = 0 if founding else _recorded_outcome_sequence(mirror)
    reserved = after + max((outcome.sequence for outcome in told.values()), default=0)
    current = reading_settings(experiment, phase)
    first_read: set[object] = set()
    placed = False
    history = DrawHistory(mirror.get_trials(deepcopy=False))
    keys = history.draw_keys()
    slots: dict[str, Slot] = {}
    for each in history.trials:
        key = keys[each.number]
        if each.state == optuna.trial.TrialState.WAITING:
            slots[key] = Slot(slots.get(key, Slot(None)).rerun, each)
        else:
            slots[key] = Slot(each)
    for place in phase_history(experiment, phase, history, keys, pool, read):
        kept = place.kept
        content = _spent_only(kept) if place.spent else read(kept)
        ended = told.get(kept.owner.trial.user_attrs[ATTEMPT_ID_ATTR])
        numbers = {outcome.sequence for outcome, _ in _recorded_outcome_events(mirror)[0]}
        sequence, abort = max({reserved, *numbers}) + 1, None
        if ended is not None and after + ended.sequence not in numbers:
            sequence = after + ended.sequence
            if ended.abort is not None and ended.sequence > boundary:
                abort = {**ended.abort, "completion_sequence": sequence}
        # It retries or continues the last row of its draw, whose queued rerun it stands for.
        slot = slots.get(kept.draw, Slot(None))
        row = _add_adopted(
            experiment, phase, mirror, slot, kept, content, None, sequence, abort, place.passed
        )
        placed = True
        if (
            row.state != _COMPLETE
            and kept.rereads
            and not place.spent
            and not any(same_extraction(each, current) for each in kept.readings)
        ):
            first_read.add(kept.owner.trial.user_attrs[ATTEMPT_ID_ATTR])
        queued = kept.queued and row.state != _COMPLETE
        if queued:
            queue_rerun(mirror, row)
        slots[kept.draw] = Slot(row, mirror.get_trials(deepcopy=False)[-1] if queued else None)
        yield Adopt(kept, row, slot.waiting, place.spent, queued)
        if queued:
            yield Launch(Slot(row), None, waits=True)
    if placed and (founding if origin is None else boundary):
        upto = 0
        for outcome, row in _recorded_outcome_events(mirror)[0]:
            if row.user_attrs.get(ATTEMPT_ID_ATTR) in first_read:
                break
            if origin is None or outcome.sequence <= after + boundary:
                upto = outcome.sequence
        if upto:
            _record_recovery_boundary(mirror, phase, upto=upto)


def _add_adopted(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    slot: Slot,
    match: _Candidate,
    content: optuna.trial.FrozenTrial,
    asked: optuna.trial.FrozenTrial | None,
    sequence: int,
    abort: JsonObject | None,
    passed: Sequence[_Candidate],
) -> optuna.trial.FrozenTrial:
    """Add a kept attempt's row to an in-memory study.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: The study.
    :param Slot slot: The slot it fills.
    :param _Candidate match: The attempt.
    :param optuna.trial.FrozenTrial content: Its row as read under the current settings.
    :param optuna.trial.FrozenTrial | None asked: The study's own draw for the slot, if its sampler was asked.
    :param int sequence: Its completion sequence in the study.
    :param JsonObject | None abort: The abort recorded with it.
    :param Sequence[_Candidate] passed: The attempts of its draw that get no row of their own.
    :return optuna.trial.FrozenTrial: The row.
    """
    if slot.waiting is not None:
        _settle_waiting(mirror, slot.waiting.number, _FILLED)
        sequence = max(sequence, _recorded_outcome_sequence(mirror) + 1)
    measured = _parsed_trial_outcome(content.user_attrs.get(TRIAL_OUTCOME_ATTR))
    assert measured is not None  # kept_attempts takes only attempts with an outcome.
    row = _adopted_row(phase, mirror, slot, content, asked, measured, sequence, abort)
    launched_under = _launch_target(phase, row)
    row.user_attrs[TRIAL_TARGET_ATTR] = min(launched_under, match.left_under or launched_under)
    row.user_attrs.pop(LEFT_UNDER_ATTR, None)
    if match.left_under > launched_under:
        row.user_attrs[LEFT_UNDER_ATTR] = match.left_under
    if match.measured and row.state != _COMPLETE:
        # A rejected score settles the reading, but a later raise can still
        # continue unfinished work another phase offered for this draw.
        passed = [kept for kept in passed if kept.measured or not kept.lent or kept.counted]
    if passed:
        row.user_attrs[PASSED_OVER_ATTR] = [
            kept.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for kept in passed
        ]
    if row.state == _COMPLETE:
        row.system_attrs.update(tpe_feasibility(phase, experiment, row))
    if asked is not None:
        _finish_asked(mirror, asked, row)
    else:
        mirror.add_trial(row)
    return row


def walk(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: list[_Candidate],
    read: Reader,
    *,
    through_launches: bool = False,
    through_target: bool = False,
    origin: optuna.Study | None = None,
) -> Iterator[Adopt | Launch]:
    """Give a study the phase's history (:func:`_place_history`), judge its failure limit, then fill its open slots with what other phases trained.

    Whatever the history leaves open is what the study launches. A failure limit that stops the phase ends the walk.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase whose target and failure policy apply.
    :param optuna.Study mirror: In-memory copy of the study, advanced as slots fill.
    :param list[_Candidate] pool: Kept attempts.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param bool through_launches: Keep projecting past unfilled slots, assuming each launch
        measures, until no kept attempt can fill a later slot; otherwise stop at the first.
    :param bool through_target: When projecting through launches, keep drawing until the
        target is met even if no attempt can fill a later slot.
    :param optuna.Study | None origin: The study that the phase goes on from (:func:`failure_origin`).
    :return Iterator[Adopt | Launch]: The slots in allocation order.
    """
    launching: set[int] = set()
    for step in _place_history(experiment, phase, mirror, pool, read, origin):
        yield step
        if isinstance(step, Launch) and step.slot.rerun is not None:
            launching.add(step.slot.rerun.number)
    offers = [kept for kept in pool if kept.lent and not kept.counted]
    adaptive = draws_by_result(phase, offers)
    abort, retired = _standing_abort(phase, mirror, _load_phase_policy_state(mirror, experiment))
    if not retired:
        return
    if abort is not None and offers:
        # What another phase trained is new work here, as a launch is.
        _record_recovery_boundary(mirror, phase)
    cells = distinct_trials(phase)
    held = {configuration_id(row.params) for row in mirror.get_trials(deepcopy=False)}
    while offers or through_target:
        trials = mirror.get_trials(deepcopy=False)
        draws = DrawHistory(trials)
        slot = next_slot(mirror, experiment, phase, launching, draws=draws)
        if slot is None:
            return
        owed = slot.rerun is not None and slot.rerun.number in _released_trials(trials)
        asked: optuna.trial.FrozenTrial | None = None
        if slot.rerun is not None:
            draw = configuration_id(slot.rerun.params)
            fits = [kept for kept in offers if kept.draw == draw]
        else:
            if cells is not None and not draws.undrawn(phase):
                return
            fits = _next_kept(phase, offers, draws, held)
            if not fits:
                asked = ask_draw(mirror, phase)
                draw = configuration_id(asked.params)
                fits = [kept for kept in offers if kept.draw == draw]
        result = _read_one(fits, read) if fits else None
        # A refused result cannot spend a raise. A borrowed checkpoint leaves
        # the launch owed and supplies the directory that launch continues.
        if (
            result is not None
            and slot.rerun is not None
            and result[0].measured
            and result[1].state != _COMPLETE
            and draws.positions[slot.rerun.number] in draws.reopened(phase)
        ):
            checkpoints = [kept for kept in fits if not kept.measured]
            result = _read_one(checkpoints, read) if checkpoints else None
        if result is None:
            yield Launch(slot, None if asked is None else asked.number, waits=owed)
            if slot.rerun is not None and owed:
                launching.add(slot.rerun.number)
                continue
            if (
                not through_launches
                or (slot.rerun is None and adaptive)
                or (
                    not through_target
                    and cells is None
                    and all(kept.draw in held for kept in offers)
                )
            ):
                return
            if slot.waiting is not None:
                _settle_waiting(mirror, slot.waiting.number, _FILLED)
            rerun = slot.waiting or slot.rerun
            if asked is not None:
                _finish_asked(mirror, asked, _assumed_row(experiment, phase, mirror, asked, {}))
            else:
                assert rerun is not None  # A new draw was asked for.
                origin_attr = {RERUN_OF_ATTR: rerun.number}
                mirror.add_trial(_assumed_row(experiment, phase, mirror, rerun, origin_attr))
            continue
        match, content = result
        # One result speaks for the draw. The others stay with the phases that trained them.
        passed = [kept for kept in offers if kept.draw == match.draw and kept is not match]
        row = _add_adopted(
            experiment,
            phase,
            mirror,
            slot,
            match,
            content,
            asked,
            _recorded_outcome_sequence(mirror) + 1,
            None,
            passed,
        )
        offers = [kept for kept in offers if kept.draw != match.draw]
        held.add(match.draw)
        yield Adopt(match, row, slot.waiting, False, False)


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
        attempt_id = trial.user_attrs[ATTEMPT_ID_ATTR]
        # What was read is saved even past the deadline.
        if attempt_id in done:
            return done[attempt_id]
        # A rerun goes on from the rows this run wrote and makes every other read again.
        if deadline is not None and len(study.get_trials(deepcopy=False)) > before:
            deadline = deadline._replace(finished=True)
        _require_reread_time(experiment, phase, deadline)
        if not candidate.rereads:
            return candidate.content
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
        attrs.update(
            record_trial_result(
                attrs, result, trial_dir=record.trial_dir, attempt_id=record.attempt_id
            )
        )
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

    @property
    def finished(self) -> int:
        """Return the number of those rows that count toward ``n_trials``."""
        return self.total - self.interrupted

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


def _write_adopted(study: optuna.Study, step: Adopt) -> None:
    """Append an adopted row, after settling the WAITING rerun whose slot it fills.

    A crash in between leaves that rerun settled as never started, which the next pass fills again.

    :param optuna.Study study: The live study.
    :param Adopt step: The row and the slot it fills.
    """
    if step.waiting is not None:
        _settle_waiting(study, step.waiting.number, _FILLED)
    study.add_trial(step.row)
    if step.queued:
        queue_rerun(study, step.row)


def _write_recovery(study: optuna.Study, mirror: optuna.Study) -> None:
    """Record the failure policy's boundary that a walk set. It sets one only after the rows it covers, which the study then holds.

    :param optuna.Study study: The live study.
    :param optuna.Study mirror: Its walked copy.
    """
    recovery = mirror.user_attrs.get(PHASE_RECOVERY_ATTR)
    if recovery != study.user_attrs.get(PHASE_RECOVERY_ATTR):
        study.set_user_attr(PHASE_RECOVERY_ATTR, recovery)


def accepted_boundary(
    study: optuna.Study, experiment: Experiment, phase: Phase, origin: optuna.Study | None
) -> _AcceptedPartialDecision | None:
    """Return the partial result that the phase accepted at this target, in the study it goes on from or in this one.

    :param optuna.Study study: The addressed study before adoption.
    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study | None origin: The study that the phase goes on from (:func:`failure_origin`).
    :return _AcceptedPartialDecision | None: The decision, or ``None`` when the phase trains on.
    """
    decision = None if origin is None else _load_accepted_partial_decision(origin)
    if _at_accepted_partial_target(decision, phase):
        return decision
    return accepted_partial(study, experiment, phase)


def carry_partial_decision(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase,
    decision: _AcceptedPartialDecision,
) -> bool:
    """Accept a timeout boundary again with this study's durable counts.

    Nothing is accepted without a result of the phase's own (:func:`phasesweep.engine.selection.has_partial_result`), as when a deadline ends a live phase, so the run trains the rest of the target.

    :param optuna.Study study: The study holding the whole accepted cohort.
    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param _AcceptedPartialDecision decision: The decision whose timeout scope carries.
    :return bool: Whether the study is partial and has such a result, so its boundary was written.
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
        timeout_scope=decision.timeout_scope,
    )
    return True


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

    Rows are written one at a time, so a stop keeps every row written. The failure limit is judged once all are in (:func:`walk`).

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
    origin = failure_origin(study, others, pool)
    decision = accepted_boundary(study, experiment, phase, origin) if pool else None
    if pool:
        mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
        # A study with an accepted partial result allocates no slot.
        _retire_partial_decision(mirror)
        readable = lending.studies or others
        read = _evidence_reader(experiment, phase, study, readable, deadline, reader_generation_id)
        for step in walk(experiment, phase, mirror, pool, read, origin=origin):
            if isinstance(step, Launch):
                continue
            if launched_under is not None:
                _validate_environment_cohort(
                    study, phase, launched_under, (step.row,), root=_experiment_dir(experiment)
                )
            _write_recovery(study, mirror)
            # It counts the trials the study held.
            _retire_partial_decision(study)
            _write_adopted(study, step)
            adoption.count(step, experiment, phase)
        _write_recovery(study, mirror)
    if decision is not None:
        carry_partial_decision(study, experiment, phase, decision)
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
    remaining = draws.budget(phase).remaining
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
    asked = [each for each in pool if not each.unasked]
    if not asked or not draws_by_result(phase, asked):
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
        if configuration_id(trial.params) in held:
            return max(1, launches)
        if phase.sampler.type == "tpe":
            position = _draw_positions(mirror.get_trials(deepcopy=False))[trial.number]
            sampler.settle(position, trial.params)
    return min(phase.n_jobs, remaining)
