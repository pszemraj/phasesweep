"""Take a finished attempt of another phase for a draw that would train its input again.

:func:`lend` matches every finished attempt of the experiment (:func:`phasesweep.engine.trainings.training_pool`) to the params under which a phase draws the same input. The matches join the phase's own kept attempts as candidates (:func:`phasesweep.engine.reread.kept_attempts`), so one walk decides every draw, and a trial the phase trained to its end goes before another phase's.

A taken row holds the result under the taking phase's own metric, constraints and gates and names the trial that trained it. It belongs to the study that took it alone: no other study adopts it, and a study under changed reading settings takes the attempt again from the phase that trained it, which alone keeps and retries what the attempt left on disk.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

import optuna

from phasesweep.config.composition import inherited_baselines
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import distinct_trials, inheritance_cell, inherited_start
from phasesweep.engine.attempts import (
    GateMeasurement,
    _trial_attempt,
    artifact_gate_verdicts,
    uncopied_value_files,
)
from phasesweep.engine.fingerprints import (
    _identity_payload,
    _semantic_phase_dump,
    draw_settings,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
)
from phasesweep.engine.launch_environment import environment_changes, same_cohort
from phasesweep.engine.optuna import DrawHistory, TakenFrom, _study_phase, taken_from
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_TARGET_ATTR,
    Winner,
    _finished_trials,
    _recorded_identity,
    _winning_trials,
)
from phasesweep.engine.trainings import ExperimentAttempt, TrainingPool, drawn_params, may_draw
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

#: A study, the reading settings it records and one of its rows.
_Reading = tuple[optuna.Study, JsonObject, optuna.trial.FrozenTrial]


class LentAttempt(NamedTuple):
    """A finished attempt of another phase, as a draw of the taking phase holds it."""

    #: The attempt, its row under the taking phase's params and naming the trial that trained it.
    owner: ProducingAttempt
    #: The study and row recording its result as the taking phase reads it, or ``None`` when its evidence has to be read again.
    recorded: tuple[optuna.Study, optuna.trial.FrozenTrial] | None
    #: The search continued under a new name. It may itself have borrowed this result.
    continued_from: str | None
    #: Gate verdicts from every study that read it.
    measurements: Sequence[GateMeasurement] = ()


class Lending(NamedTuple):
    """What the other phases of an experiment trained for a phase."""

    attempts: Sequence[LentAttempt] = ()
    #: The studies whose attempts can share a directory with a lent one.
    studies: Sequence[optuna.Study] = ()
    #: Why finished trials of the same input are left out, or ``None``.
    left_out: str | None = None


NOTHING_LENT = Lending()


def draws_whole_space(phase: Phase) -> bool:
    """Say whether a phase draws every configuration its search space holds.

    :param Phase phase: The phase.
    :return bool: ``False`` for an endless space, or more configurations than ``n_trials``.
    """
    cells = distinct_trials(phase)
    return cells is not None and phase.n_trials >= cells


def lend(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    pool: TrainingPool,
    environment: EnvironmentIdentity | None,
    *,
    first: Collection[str] = (),
    open_values: Collection[str] = (),
) -> Lending:
    """Find what the experiment's other phases trained that this phase draws.

    A draw is certain when ``n_trials`` covers the whole search space. A phase that launched none of its own draws also continues the search of a name the config dropped, or gave another search (:func:`_moved_here`). Any other result waits until the sampler draws its configuration, which happens only in a finite search space: counted before that, it would be a trial the sampler never asked for.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param TrainingPool pool: What the experiment trained.
    :param EnvironmentIdentity | None environment: The environment of the phase's own trials, else the one it launches under (:func:`phasesweep.engine.launch_environment.phase_environment`), or ``None`` to leave the comparison to the run.
    :param Collection[str] first: Attempts to take before another of the same input, which are those the parents' winners stand on, so that a phase starts from the measurement its parent selected; the newest goes first otherwise.
    :param Collection[str] open_values: Marks for the values parents have yet to select, if this is a read of what the phase might take.
    :return Lending: The attempts, and what a changed variable or the phase's name in the input leaves out.
    """
    payload = _identity_payload(experiment, phase, inherited)
    searches = {
        each.name: draw_settings(_semantic_phase_dump(each, ranking=False))
        for each in experiment.phases
    }
    moved = _moved_here(pool.studies, phase, searches)
    own = {
        attempt.trained.unnamed or attempt.trained.key: attempt.finished
        for attempt in sorted(pool.attempts, key=lambda attempt: attempt.finished)
        if attempt.phase == phase.name and drawn_params(payload, phase, attempt.trained) is not None
    }
    whole = draws_whole_space(phase)
    finite = distinct_trials(phase) is not None
    start = inherited_start(phase, inherited_baselines(experiment, phase, inherited))
    matches: list[tuple[ExperimentAttempt, JsonObject, str | None]] = []
    elsewhere: dict[str, optuna.trial.FrozenTrial] = {}
    lenders: set[str] = set()
    # What this phase would take if the input did not name the phase that trained it.
    named: dict[str, str] = {}
    for attempt in pool.attempts:
        if attempt.phase == phase.name or not attempt.finished:
            continue
        unnamed = attempt.trained.unnamed
        params = (
            may_draw(payload, phase, attempt.trained, open_values)
            if open_values and unnamed is None
            else drawn_params(payload, phase, attempt.trained, unnamed=unnamed is not None)
        )
        if params is None:
            continue
        continued_from = None
        if not own:
            continued_from = (
                attempt.phase
                if attempt.phase not in searches
                else moved.get(_attempt_id(attempt.owner.trial))
            )
        unasked = whole or continued_from is not None
        first_drawn = start is not None and start == inheritance_cell(
            phase.search_space, {key: params[key] for key in start}
        )
        certain = (unasked or first_drawn) and not own.get(unnamed or attempt.trained.key)
        if environment is None or same_cohort(environment, attempt.owner.trial):
            if unnamed is None and (unasked or finite):
                matches.append((attempt, params, continued_from))
            elif unnamed is not None and certain:
                named[unnamed] = attempt.phase
        elif certain and unnamed is None and not attempt.planned:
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
        return Lending(left_out=left_out)
    # Keep a moved search's own measurements together, including the ones it took.
    # Only a retry within that search can replace one of those measurements.
    newest = {
        (attempt.trained.key, continued_from): attempt for attempt, _, continued_from in matches
    }
    # A partial search can borrow in a different order from the producer's launches.
    # Its own row order breaks ties when it continues under a new name.
    order = {attempt_id: index for index, attempt_id in enumerate(moved)}
    matches.sort(
        key=lambda match: (
            _attempt_id(match[0].owner.trial) not in first,
            match[2] is None,
            match[0] is not newest[match[0].trained.key, match[2]],
            order.get(_attempt_id(match[0].owner.trial), len(order)) if match[2] is not None else 0,
        )
    )
    readings = _readings(pool.studies, {_attempt_id(match[0].owner.trial) for match in matches})
    lent = (
        _as_lent(
            experiment,
            phase,
            attempt,
            params,
            readings[_attempt_id(attempt.owner.trial)],
            continued_from,
        )
        for attempt, params, continued_from in matches
    )
    return Lending([each for each in lent if each is not None], pool.studies, left_out)


def _moved_here(
    studies: Sequence[optuna.Study], phase: Phase, searches: Mapping[str, JsonObject]
) -> dict[str, str]:
    """Collect the attempts of the search a phase runs from studies of a name that runs another now, as after a rename.

    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :param Phase phase: The phase.
    :param Mapping[str, JsonObject] searches: The draw settings of each phase the config names.
    :return dict[str, str]: The old phase name for each attempt in study order, including results it borrowed.
    """
    moved: dict[str, str] = {}
    for study in studies:
        named, record = _study_phase(study.study_name), _recorded_identity(study)
        if named is None or record is None:
            continue
        searched = draw_settings(json_object(record["payload"]["phase"]))
        if searches.get(named[1]) != searched == searches[phase.name]:
            for row in study.get_trials(deepcopy=False):
                attempt = row.user_attrs.get(ATTEMPT_ID_ATTR)
                # A borrower keeps the draw, but the producer alone paid for its retry chain.
                if isinstance(attempt, str) and (attempt not in moved or taken_from(row) is None):
                    moved[attempt] = named[1]
    return moved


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


def _readings(studies: Sequence[optuna.Study], attempts: set[str]) -> dict[str, list[_Reading]]:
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
    continued_from: str | None,
) -> LentAttempt | None:
    """Give an attempt the form a draw of the taking phase holds it in.

    :param Experiment experiment: The config.
    :param Phase phase: The taking phase.
    :param ExperimentAttempt attempt: The attempt.
    :param JsonObject params: The taking phase's params at its input.
    :param Sequence[_Reading] readings: Every row that holds it.
    :param str | None continued_from: The name of the search being continued, if any.
    :return LentAttempt | None: The attempt, or ``None`` when its evidence has to be read again and a file for it went with its directory.
    """
    source = TakenFrom(attempt.phase, attempt.owner.trial.number)
    # A result that fails this phase is settled under the n_trials the phase first took it at, as
    # one it trained is. A study opened by an edit takes it again.
    held_at = [
        target
        for study, _, row in readings
        if (named := _study_phase(study.study_name)) is not None
        and named[1] == phase.name
        and isinstance(target := row.user_attrs.get(TRIAL_TARGET_ATTR), int)
    ]
    target = min(held_at, default=phase.n_trials)
    owner = attempt.owner._replace(trial=taken_row(attempt.owner.trial, params, source, target))
    if attempt.planned:
        return LentAttempt(owner, (owner.study, owner.trial), continued_from)
    measurements = [
        GateMeasurement(row, recorded_gates(reading), study.study_name == owner.study.study_name)
        for study, reading, row in readings
    ]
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
        return LentAttempt(owner, results[-1], continued_from, measurements)
    record = _trial_attempt(attempt.owner.trial, attempt.phase, _experiment_dir(experiment))
    verdicts = artifact_gate_verdicts(record, gates=phase.gates, measurements=measurements)
    if uncopied_value_files(record, experiment) or (verdicts is not None and verdicts.untested):
        return None
    return LentAttempt(owner, None, continued_from, measurements)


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

    if not takes:
        return
    trials = study.get_trials(deepcopy=False)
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
