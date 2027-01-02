"""Take an attempt of another phase name for a draw that would train its input again.

:func:`lend` matches every settled attempt of the experiment (:func:`phasesweep.engine.trainings.training_pool`) to the params under which a phase draws the same input. The matches join the phase's own kept attempts as candidates (:func:`phasesweep.engine.reread.kept_attempts`), so one walk decides every draw, and a trial the phase trained to its end goes before another phase's.

A taken row holds the result under the taking phase's own metric, constraints and gates and names the trial that trained it. A study under changed reading settings takes the attempt again from the phase that trained it. A finite or seeded search that draws a matching input can also continue a checkpoint after an interruption, timeout or crash.
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import optuna

from phasesweep.config.composition import inherited_baselines
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    SearchParam,
    configuration_id,
    distinct_trials,
    draws_adaptively,
    draws_known_points,
    draws_whole_space,
    inherited_start,
)
from phasesweep.engine.attempts import (
    GateMeasurement,
    _trial_attempt,
    artifact_gate_verdicts,
    uncopied_value_files,
)
from phasesweep.engine.fingerprints import (
    _identity_payload,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
)
from phasesweep.engine.launch_environment import (
    _may_resume_training,
    environment_changes,
    same_cohort,
)
from phasesweep.engine.lineage import StudyLineage
from phasesweep.engine.optuna import (
    DrawHistory,
    TakenFrom,
    taken_from,
    taken_rows,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
    TrainerLaunch,
    Winner,
    _finished_trials,
    _parsed_trial_outcome,
    _trial_interrupted,
    _trial_outcome_payload,
    _winning_trials,
)
from phasesweep.engine.trainings import (
    ExperimentAttempt,
    TrainingPool,
    drawn_params,
    may_draw,
    trained_input,
)
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    canonical_json_sha256,
    json_object,
    strict_json_loads,
)
from phasesweep.runtime.terminal import and_list, plural

if TYPE_CHECKING:
    from phasesweep.engine.candidates import _Candidate

#: A study, the reading settings it records and one of its rows.
_Reading = tuple[optuna.Study, JsonObject, optuna.trial.FrozenTrial]


class LentAttempt(NamedTuple):
    """An attempt of another phase name, as a draw of the taking phase holds it."""

    #: The attempt, its row under the taking phase's params and naming the trial that trained it.
    owner: ProducingAttempt
    #: The study and row recording its result as the taking phase reads it, or ``None`` when its evidence has to be read again.
    recorded: tuple[optuna.Study, optuna.trial.FrozenTrial] | None
    #: Whether the phase draws it for certain, so that it takes it before its sampler asks.
    unasked: bool
    #: Gate verdicts from every study that read it.
    measurements: Sequence[GateMeasurement] = ()
    #: Whether it belongs to the phase's own search under a former name, which preserves its trial spending and interrupted draws.
    continued: bool = False
    #: Whether the phase can reproduce these continuous values after the inherited start.
    retest: bool = False


class Lending(NamedTuple):
    """What the other phases of an experiment trained for a phase."""

    attempts: Sequence[LentAttempt] = ()
    #: The studies whose attempts can share a directory with a lent one.
    studies: Sequence[optuna.Study] = ()
    #: The studies that hold the phase's own search under a former name.
    former: Sequence[optuna.Study] = ()
    #: Why finished trials of the same input are left out, or ``None``.
    left_out: str | None = None


NOTHING_LENT = Lending()


def draws_by_result(
    phase: Phase, lenders: Iterable[LentAttempt | _Candidate] | None = None
) -> bool:
    """Say whether results to come decide which known points the sampler draws.

    A seeded search can reproduce a point even when it never drew all its coordinates together. The starting point leaves all workers free, whoever trained it.

    :param Phase phase: The phase.
    :param Iterable[LentAttempt | _Candidate] | None lenders: Candidates offering results, or None for the sampler alone.
    :return bool: Whether they do.
    """
    if not draws_adaptively(phase) or draws_whole_space(phase):
        return False
    if distinct_trials(phase) is not None:
        return True
    if phase.sampler.type == "tpe" and phase.n_trials <= phase.sampler.n_startup_trials:
        # Seeded startup draws can be walked in advance, independent of their scores.
        return False
    return phase.sampler.seed is not None and (
        lenders is None or any(each.retest for each in lenders)
    )


def counted_takes(study: optuna.Study) -> Counter[str]:
    """Count the rows a study took that fill a slot, which one waiting for its rerun does not, by the phase that trained them.

    :param optuna.Study study: The study.
    :return Counter[str]: The counts by phase name.
    """
    taken = taken_rows(study)
    finished = _finished_trials(study.get_trials(deepcopy=False))
    return Counter(taken[row.number].phase for row in finished if row.number in taken)


def _starts_at(start: JsonObject | None, params: JsonObject) -> bool:
    """Match the inherited configuration regardless of which repeat member was trained."""
    return start is not None and configuration_id(start) == configuration_id(
        {key: params[key] for key in start}
    )


def lend(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    pool: TrainingPool,
    environment: EnvironmentIdentity | None,
    *,
    first: Collection[str] = (),
) -> Lending:
    """Find what the experiment's other phases trained that this phase draws.

    A draw is certain when ``n_trials`` covers the whole search space, when an earlier study of the phase took its result, or when the phase goes on from the study that holds it (:meth:`StudyLineage.former`). Any other result waits until the sampler draws its configuration (:func:`phasesweep.config.search.draws_known_points`): counted before that, it would be a trial the sampler never asked for.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param TrainingPool pool: What the experiment trained.
    :param EnvironmentIdentity | None environment: The environment of the phase's own trials, else the one it launches under (:func:`phasesweep.engine.launch_environment.phase_environment`), or ``None`` to leave the comparison to the run.
    :param Collection[str] first: Attempts to take before another of the same input, which are those the parents' winners stand on, so that a phase starts from the measurement its parent selected; the newest goes first otherwise.
    :return Lending: The attempts, and what a changed variable or the phase's name in the input leaves out.
    """
    payload = _identity_payload(experiment, phase, inherited)
    lineage = pool.lineage
    former = lineage.former(phase)
    mine = lineage.own(phase)
    search = _own_search(former, mine)
    drawn = [
        (attempt, params)
        for attempt in pool.attempts
        if not attempt.ran_as(phase)
        and (
            params := drawn_params(
                payload, phase, attempt.trained, unnamed=attempt.trained.unnamed is not None
            )
        )
        is not None
    ]
    own = {
        attempt.trained.unnamed or attempt.trained.key: attempt.finished
        for attempt in sorted(pool.attempts, key=lambda attempt: attempt.finished)
        if attempt.ran_as(phase) and drawn_params(payload, phase, attempt.trained) is not None
    }
    whole = draws_whole_space(phase)
    known = draws_known_points(phase)
    start = inherited_start(phase, inherited_baselines(experiment, phase, inherited))
    unfinished = _unfinished_inputs(payload, phase, pool.attempts, search)
    matches: list[tuple[ExperimentAttempt, JsonObject, bool]] = []
    elsewhere: dict[str, optuna.trial.FrozenTrial] = {}
    lenders: set[str] = set()
    # What this phase would take if the input did not name the phase that trained it.
    named: dict[str, str] = {}
    for attempt, params in drawn:
        unnamed = attempt.trained.unnamed
        attempt_id = _attempt_id(attempt.owner.trial)
        unasked = whole or attempt_id in search
        first_drawn = _starts_at(start, params)
        may_come = known or first_drawn
        own_search = search.get(attempt_id, False)
        if not _may_offer(experiment, attempt, own_search=own_search, checkpoint=may_come):
            continue
        certain = (unasked or first_drawn) and not own.get(unnamed or attempt.trained.key)
        # A crash under a different dataset says nothing about this draw.
        # Even a former name may supply a spent trial only in the same cohort.
        if environment is None or same_cohort(environment, attempt.owner.trial):
            if unnamed is None and (unasked or may_come or attempt.trained.key in unfinished):
                matches.append((attempt, params, unasked))
            elif unnamed is not None and certain and attempt.finished:
                named[unnamed] = attempt.phase
        elif certain and unnamed is None and attempt.finished and not attempt.planned:
            elsewhere[attempt.trained.key] = attempt.owner.trial
            lenders.add(attempt.phase)
    for attempt, _, _ in matches:
        elsewhere.pop(attempt.trained.key, None)
    left_out = None
    if elsewhere and environment is not None:
        ran = f"{plural(len(elsewhere), 'finished trial')} of {and_list(sorted(lenders))}"
        changes = environment_changes(environment, next(reversed(elsewhere.values())))
        left_out = f"trains again what {ran} trained: {changes}"
    if named:
        ran = f"{plural(len(named), 'trial')} of {and_list(sorted(set(named.values())))}"
        left_out = (
            f"trains the input of {ran} again: it names its phase or trial number ({{phase}}, "
            "{trial_id}), which keeps a result within its phase; {run_name} does not."
        )
    if not matches:
        return Lending(studies=lineage.studies, former=former, left_out=left_out)
    # Keep the order in which the inputs last ran. Within an input the stable
    # sort keeps every fallback newest first, after any chosen parent.
    newest = {attempt.trained.key: i for i, (attempt, _, _) in enumerate(matches)}
    matches.reverse()
    matches.sort(
        key=lambda match: (
            _attempt_id(match[0].owner.trial) not in first,
            newest[match[0].trained.key],
        )
    )
    readings = attempt_readings(
        lineage.studies, {_attempt_id(match[0].owner.trial) for match in matches}
    )
    history = {study.study_name for study in (*mine, *former)}
    lent = (
        _as_lent(
            experiment,
            phase,
            attempt,
            params,
            readings[_attempt_id(attempt.owner.trial)],
            history,
            unasked=unasked,
            continued=search.get(_attempt_id(attempt.owner.trial), False),
            finishes=unfinished.get(attempt.trained.key, False),
        )
        for attempt, params, unasked in matches
    )
    attempts = [each for each in lent if each is not None]
    if attempts and draws_by_result(phase) and distinct_trials(phase) is None:
        # Draw seeds include the phase name. An independent continuous sample from
        # another name is no reason to idle workers between batches. A fixed input
        # can be a saved pilot point, and a retest can combine earlier draws.
        axes = [key for key, param in phase.search_space.items() if param.size() is None]
        sampled = {
            (key, row.params[key])
            for study in (*lineage.by_phase.get(phase.name, ()), *former)
            for row in study.get_trials(deepcopy=False)
            for key in axes
            if key in row.params
        }

        def retest(row: optuna.trial.FrozenTrial) -> bool:
            """Check the borrower's values against the producer's original distributions."""
            if _starts_at(start, row.params):
                return False
            for key in axes:
                source = row.distributions.get(key)
                if (
                    isinstance(source, optuna.distributions.FloatDistribution)
                    and source.step is None
                    and (key, row.params[key]) not in sampled
                ):
                    return False
            return True

        attempts = [each._replace(retest=retest(each.owner.trial)) for each in attempts]
    # Also those that only an earlier search of the phase went on from.
    held = {
        each.owner.study.study_name
        for each in attempts
        if search.get(_attempt_id(each.owner.trial))
    }
    held.update(study.study_name for study in former)
    return Lending(
        attempts,
        lineage.studies,
        [study for study in lineage.studies if study.study_name in held],
        left_out,
    )


def possible_takes(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    attempts: Sequence[ExperimentAttempt],
    lineage: StudyLineage,
    marks: Mapping[str, SearchParam],
) -> Iterator[tuple[ExperimentAttempt, JsonObject]]:
    """Find what the phase could take from others if the values its parents have yet to select turn out right.

    A continuous search can take its inherited start, trials it goes on from (:meth:`StudyLineage.former`), those it took before and results at the input of a trial it left unfinished.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: Its parent layer, a mark in place of each value that no phase has selected yet.
    :param Sequence[ExperimentAttempt] attempts: The trials to choose from.
    :param StudyLineage lineage: Study ownership for the projected attempts.
    :param Mapping[str, SearchParam] marks: The searched parameter each mark stands for a value of.
    :return Iterator[tuple[ExperimentAttempt, JsonObject]]: Each such attempt and the params the phase would draw it under.
    """
    payload = _identity_payload(experiment, phase, inherited)
    endless = distinct_trials(phase) is None
    start = inherited_start(phase, inherited_baselines(experiment, phase, inherited))
    checkpoints = draws_known_points(phase)
    search = _own_search(lineage.former(phase), lineage.own(phase))
    unfinished = _unfinished_inputs(payload, phase, attempts, search)
    for attempt in attempts:
        if attempt.ran_as(phase):
            continue
        attempt_id = _attempt_id(attempt.owner.trial)
        params = may_draw(payload, phase, attempt.trained, marks)
        if params is None:
            continue
        first_drawn = _starts_at(start, params)
        if endless and not (
            first_drawn or attempt_id in search or attempt.trained.key in unfinished
        ):
            continue
        if _may_offer(
            experiment,
            attempt,
            own_search=search.get(attempt_id, False),
            checkpoint=checkpoints or first_drawn,
        ):
            yield attempt, params


def _may_offer(
    experiment: Experiment, attempt: ExperimentAttempt, *, own_search: bool, checkpoint: bool
) -> bool:
    """Tell whether a matching attempt can supply a result or checkpoint.

    :param Experiment experiment: Current location of the training directories.
    :param ExperimentAttempt attempt: A physical attempt in the experiment.
    :param bool own_search: Whether the phase goes on from this attempt as its own.
    :param bool checkpoint: Whether the phase can draw the attempt's exact input again.
    :return bool: Whether to offer the result or checkpoint to the draw.
    """
    if attempt.finished or own_search:
        return True
    if not checkpoint:
        return False
    trial = attempt.owner.trial
    if _trial_interrupted(trial):
        return True
    outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    if outcome is None or outcome.outcome != "failure":
        return False
    return _may_resume_training(TrainerLaunch(trial, _experiment_dir(experiment)))


def _unfinished_inputs(
    payload: JsonObject,
    phase: Phase,
    attempts: Sequence[ExperimentAttempt],
    search: Collection[object],
) -> dict[str, bool]:
    """Find the inputs a phase still owes a result to go on with its trials: those of its unfinished ones and, under ``repeats``, the missing members of the groups it started. It takes the score of whichever phase finishes one.

    :param JsonObject payload: The phase's current identity payload.
    :param Phase phase: The phase.
    :param Sequence[ExperimentAttempt] attempts: What the experiment trained.
    :param Collection[object] search: The attempts of other names that belong to the phase's search.
    :return dict[str, bool]: By the key of the input, whether a trial of the phase was interrupted there.
    """
    held = [
        attempt
        for attempt in attempts
        if attempt.ran_as(phase) or attempt.owner.trial.user_attrs.get(ATTEMPT_ID_ATTR) in search
    ]
    owed: dict[str, bool] = {}
    for attempt in held:
        if not attempt.finished:
            stopped = _trial_interrupted(attempt.owner.trial)
            owed[attempt.trained.key] = stopped or owed.get(attempt.trained.key, False)
        if phase.repeats is None:
            continue
        if (params := drawn_params(payload, phase, attempt.trained)) is not None:
            for value in phase.repeats.values:
                member = trained_input(payload, {**params, phase.repeats.key: value})
                if member is not None:
                    owed.setdefault(member.key, False)
    done = {attempt.trained.key for attempt in held if attempt.finished}
    return {key: stopped for key, stopped in owed.items() if key not in done}


def _own_search(former: Sequence[optuna.Study], mine: Sequence[optuna.Study]) -> dict[object, bool]:
    """Collect the attempts of other phase names that belong to a phase's search: those of the studies it goes on from, and those that its own studies took.

    :param Sequence[optuna.Study] former: The studies it goes on from (:meth:`StudyLineage.former`).
    :param Sequence[optuna.Study] mine: The studies it ran under its name (:meth:`StudyLineage.own`).
    :return dict[object, bool]: By attempt ID, whether the phase ran it itself, so that it goes on from an interrupted one and a crash has spent a trial.
    """

    def rows(study: optuna.Study) -> Iterator[tuple[object, TakenFrom | None]]:
        for row in study.get_trials(deepcopy=False):
            yield row.user_attrs.get(ATTEMPT_ID_ATTR), taken_from(row)

    own: dict[object, bool] = {
        attempt: True
        for study in former
        for attempt, source in rows(study)
        if source is None or source.former
    }
    for study in mine:
        for attempt, source in rows(study):
            if source is not None:
                own[attempt] = source.former or own.get(attempt, False)
    return own


def winning_attempts(winners: Iterable[Winner]) -> set[str]:
    """Collect the attempts some winners stand on, every repeats member among them.

    :param Iterable[Winner] winners: Phase winners, or a dry run's stand-ins, which stand on none.
    :return set[str]: The attempt IDs.
    """
    return {
        attempt_id
        for winner in winners
        for attempt_id in _winning_trials(
            winner.trial_number, winner.attempt_id, winner.repeats
        ).values()
        if attempt_id is not None
    }


def _attempt_id(trial: optuna.trial.FrozenTrial) -> str:
    """Return the attempt a settled launch recorded.

    :param optuna.trial.FrozenTrial trial: The launch's row.
    :return str: The attempt ID.
    """
    return str(trial.user_attrs[ATTEMPT_ID_ATTR])


def attempt_readings(
    studies: Sequence[optuna.Study], attempts: set[str]
) -> dict[str, list[_Reading]]:
    """Find every row that holds one of some attempts, whichever phase's study read it.

    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :param set[str] attempts: The attempts' IDs.
    :return dict[str, list[_Reading]]: The rows by attempt ID, in study order.
    """
    found: dict[str, list[_Reading]] = defaultdict(list)
    for study in studies:
        reading = recorded_reading(study)
        if reading is None:
            continue
        for row in study.get_trials(deepcopy=False):
            attempt_id = row.user_attrs.get(ATTEMPT_ID_ATTR)
            if isinstance(attempt_id, str) and attempt_id in attempts and row.state.is_finished():
                found[attempt_id].append((study, reading, row))
    return found


def gate_measurements(
    owner: ProducingAttempt, readings: Sequence[_Reading]
) -> list[GateMeasurement]:
    """Collect gate verdicts for one physical attempt, including those of borrowers.

    :param ProducingAttempt owner: The attempt as launched.
    :param Sequence[_Reading] readings: Finished rows holding that attempt.
    :return list[GateMeasurement]: Verdicts with the original reading marked.
    """
    return [
        GateMeasurement(row, recorded_gates(reading), study.study_name == owner.study.study_name)
        for study, reading, row in readings
    ]


def taken_row(
    row: optuna.trial.FrozenTrial, params: JsonObject, source: TakenFrom, target: int
) -> optuna.trial.FrozenTrial:
    """Copy an attempt under the borrowing phase's parameters and target.

    :param optuna.trial.FrozenTrial row: The recorded attempt or a reading of it.
    :param JsonObject params: Its parameters in the borrowing search.
    :param TakenFrom source: The trial that trained it.
    :param int target: The target under which the borrower took it.
    :return optuna.trial.FrozenTrial: The copy without the producer's sampler state.
    """
    taken = copy.copy(row)
    taken.params = dict(params)
    taken.user_attrs = {
        **row.user_attrs,
        TAKEN_FROM_ATTR: source._asdict(),
        TRIAL_TARGET_ATTR: target,
    }
    taken.system_attrs = {}
    return taken


def _as_lent(
    experiment: Experiment,
    phase: Phase,
    attempt: ExperimentAttempt,
    params: JsonObject,
    readings: Sequence[_Reading],
    history: Collection[str],
    *,
    unasked: bool,
    continued: bool,
    finishes: bool,
) -> LentAttempt | None:
    """Give an attempt the form a draw of the taking phase holds it in.

    :param Experiment experiment: The config.
    :param Phase phase: The taking phase.
    :param ExperimentAttempt attempt: The attempt.
    :param JsonObject params: The taking phase's params at its input.
    :param Sequence[_Reading] readings: Every row that holds it.
    :param Collection[str] history: The borrower's studies under all its names.
    :param bool unasked: Whether the phase takes it before its sampler asks.
    :param bool continued: Whether it belongs to the phase's own search (:attr:`LentAttempt.continued`).
    :param bool finishes: Whether a trial of the phase was interrupted at its input, so that the phase has the result as its own.
    :return LentAttempt | None: The attempt, or ``None`` when its evidence has to be read again and a file for it went with its directory.
    """
    source = TakenFrom(attempt.phase, attempt.owner.trial.number, former=continued or finishes)
    # A result that fails this phase is settled under the n_trials the phase first took it at, as
    # one it trained is. A study opened by an edit takes it again.
    held_at = [
        target
        for study, _, row in readings
        if study.study_name in history
        and isinstance(target := row.user_attrs.get(TRIAL_TARGET_ATTR), int)
    ]
    target = min(held_at, default=phase.n_trials)
    launched = attempt.owner.trial.user_attrs.get(TRIAL_TARGET_ATTR)
    if continued and isinstance(launched, int):
        target = launched
    owner = attempt.owner._replace(trial=taken_row(attempt.owner.trial, params, source, target))
    if attempt.planned:
        return LentAttempt(owner, (owner.study, owner.trial), unasked, continued=continued)
    if not attempt.finished:
        if not continued and not _trial_interrupted(owner.trial):
            # The producer spent its trial. The borrower still owes a launch in that directory.
            attrs = owner.trial.user_attrs
            outcome = _parsed_trial_outcome(attrs[TRIAL_OUTCOME_ATTR])
            assert outcome is not None
            attrs[TRIAL_OUTCOME_ATTR] = _trial_outcome_payload(
                outcome.sequence, "interrupted", cause=outcome.cause
            )
        return LentAttempt(owner, None, unasked, continued=continued)
    measurements = gate_measurements(owner, readings)
    current = reading_settings(experiment, phase)
    results = [
        (study, taken_row(judged, params, source, target))
        for study, reading, row in readings
        if (judged := _as_read(row, reading, current)) is not None
        # A failure another study read again may be the missing file's, not the attempt's.
        and (
            row.state == optuna.trial.TrialState.COMPLETE
            or study.study_name == owner.study.study_name
        )
    ]
    if results:
        # A study that measured it goes before the one that recorded its failure.
        results.sort(key=lambda result: result[1].state == optuna.trial.TrialState.COMPLETE)
        return LentAttempt(owner, results[-1], unasked, measurements, continued)
    # The phase already spent this trial, even under a former name. Missing
    # evidence fails its re-read just as it does for a trial it trained itself.
    if held_at:
        return LentAttempt(owner, None, unasked, measurements, continued)
    record = _trial_attempt(attempt.owner.trial, attempt.phase, _experiment_dir(experiment))
    verdicts = artifact_gate_verdicts(record, gates=phase.gates, measurements=measurements)
    # An unavailable observation stays blank. Its file is required only if the
    # metric, a constraint or a gate also needs it.
    required = experiment.model_copy(update={"observe": []}) if experiment.observe else experiment
    if uncopied_value_files(record, required) or (verdicts is not None and verdicts.untested):
        return None
    return LentAttempt(owner, None, unasked, measurements, continued)


def _as_read(
    row: optuna.trial.FrozenTrial, reading: JsonObject, current: JsonObject
) -> optuna.trial.FrozenTrial | None:
    """Return a recorded result as other reading settings give it, when the record alone says so.

    A row records one verdict per gate of the study that read it, in that study's order (:func:`phasesweep.engine.fingerprints.recorded_gates`), and every reader pairs them by position. A measured result passed all of them, so it stands for a phase with some of those gates, which keeps their verdicts and drops the rest. A failure stands only for the same gates, since a dropped one may be why it failed.

    :param optuna.trial.FrozenTrial row: The recorded row.
    :param JsonObject reading: The reading settings of its study.
    :param JsonObject current: The reading settings to give it under.
    :return optuna.trial.FrozenTrial | None: The row with a verdict for each current gate, or ``None`` when its evidence has to be read again.
    """
    if not same_extraction({**reading, "gates": current["gates"]}, current):
        return None
    recorded, wanted = (_gate_ids(settings["gates"]) for settings in (reading, current))
    if not set(wanted) <= set(recorded) or (
        row.state != optuna.trial.TrialState.COMPLETE and set(wanted) != set(recorded)
    ):
        return None
    raw = row.user_attrs.get(GATES_ATTR)
    if raw is None or wanted == recorded:
        return row
    verdicts = strict_json_loads(raw) if isinstance(raw, str) else None
    if not isinstance(verdicts, list) or len(verdicts) != len(recorded):
        return None
    judged = copy.copy(row)
    kept = json.dumps([verdicts[recorded.index(gate)] for gate in wanted], sort_keys=True)
    judged.user_attrs = {**row.user_attrs, GATES_ATTR: kept}
    return judged


def _gate_ids(gates: JsonValue) -> list[str]:
    """Identify gates by their settings, a count and a fraction that are equal numbers kept apart.

    :param JsonValue gates: The gates of recorded or current reading settings.
    :return list[str]: One digest per gate, in order.
    """
    assert isinstance(gates, list)
    return [canonical_json_sha256(json_object(gate)) for gate in gates]


def log_takes(
    experiment: Experiment, phase: Phase, study: optuna.Study, takes: Collection[int]
) -> None:
    """Print each take's trial line, naming the trial that trained the measurement.

    :param Experiment experiment: The config.
    :param Phase phase: The taking phase.
    :param optuna.Study study: The live study.
    :param Collection[int] takes: Numbers of the rows adoption took (:attr:`phasesweep.engine.reread.Adoption.taken`), printed once the phase's start line, which counts them, is out.
    """
    from phasesweep.engine.read import source_labels

    trials = study.get_trials(deepcopy=False)
    # An interrupted one shows as the trial that its rerun names.
    takes = [number for number in takes if not _trial_interrupted(trials[number])]
    if not takes:
        return
    labels = source_labels(experiment, study)
    target = DrawHistory(trials).target(phase)
    for number in takes:
        log_trial_line(
            experiment,
            phase,
            trials[number],
            trials,
            len(_finished_trials(trials[: number + 1])),
            recovered=False,
            target=target,
            taken_from=labels[number],
        )
