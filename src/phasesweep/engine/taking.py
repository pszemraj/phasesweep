"""Take an attempt of another phase name for a draw that would train its input again.

:func:`lend` matches every settled attempt of the experiment (:func:`phasesweep.engine.trainings.training_pool`) to the params under which a phase draws the same input. The matches join the phase's own kept attempts as candidates (:func:`phasesweep.engine.reread.kept_attempts`), so one walk decides every draw, and a trial the phase trained to its end goes before another phase's.

A taken row holds the result under the taking phase's own metric, constraints and gates and names the trial that trained it. It belongs to the study that took it alone: no other study adopts it, and a study under changed reading settings takes the attempt again from the phase that trained it, which alone, also under a new name, keeps and retries what the attempt left on disk.
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import optuna

from phasesweep.config.composition import inherited_baselines
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    SearchParam,
    distinct_trials,
    draws_whole_space,
    inheritance_cell,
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
    addressed_by,
    current_draws,
    draw_settings,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
    study_address,
)
from phasesweep.engine.launch_environment import environment_changes, same_cohort
from phasesweep.engine.optuna import (
    DrawHistory,
    TakenFrom,
    _study_phase,
    opened_order,
    taken_from,
    taken_rows,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CONFIGS_ATTR,
    GATES_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_TARGET_ATTR,
    Winner,
    _finished_trials,
    _recorded_identity,
    _trial_interrupted,
    _winning_trials,
)
from phasesweep.engine.trainings import (
    ExperimentAttempt,
    ParentLayer,
    TrainingPool,
    drawn_params,
    may_draw,
    redrawn_params,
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
    #: Whether it belongs to the phase's own search under a former name, so that the phase goes on from it as from its own trials: it reruns an interrupted one, and a crash has spent a trial.
    continued: bool = False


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


def counted_takes(study: optuna.Study) -> Counter[str]:
    """Count the rows a study took that fill a slot, which one waiting for its rerun does not, by the phase that trained them.

    :param optuna.Study study: The study.
    :return Counter[str]: The counts by phase name.
    """
    taken = taken_rows(study)
    finished = _finished_trials(study.get_trials(deepcopy=False))
    return Counter(taken[row.number].phase for row in finished if row.number in taken)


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

    A draw is certain when ``n_trials`` covers the whole search space, when an earlier study of the phase took its result, or when the phase goes on from the study that holds it (:func:`former_studies`). Any other result waits until the sampler draws its configuration, which happens only in a finite search space: counted before that, it would be a trial the sampler never asked for.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param TrainingPool pool: What the experiment trained.
    :param EnvironmentIdentity | None environment: The environment of the phase's own trials, else the one it launches under (:func:`phasesweep.engine.launch_environment.phase_environment`), or ``None`` to leave the comparison to the run.
    :param Collection[str] first: Attempts to take before another of the same input, which are those the parents' winners stand on, so that a phase starts from the measurement its parent selected; the newest goes first otherwise.
    :return Lending: The attempts, and what a changed variable or the phase's name in the input leaves out.
    """
    payload = _identity_payload(experiment, phase, inherited)
    former = former_studies(experiment, phase, ParentLayer(dict(inherited)), pool.studies)
    search = _own_search(phase, former, pool.studies)
    drawn = [
        (attempt, params)
        for attempt in pool.attempts
        if attempt.phase != phase.name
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
        if attempt.phase == phase.name and drawn_params(payload, phase, attempt.trained) is not None
    }
    whole = draws_whole_space(phase)
    finite = distinct_trials(phase) is not None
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
        # What another phase left unfinished is its own to go on with.
        if not (attempt.finished or search.get(attempt_id)):
            continue
        first_drawn = start is not None and start == inheritance_cell(
            phase.search_space, {key: params[key] for key in start}
        )
        certain = (unasked or first_drawn) and not own.get(unnamed or attempt.trained.key)
        if environment is None or same_cohort(environment, attempt.owner.trial):
            if unnamed is None and (unasked or finite or attempt.trained.key in unfinished):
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
        return Lending(former=former, left_out=left_out)
    # A finished trainer runs again only when a raised ``n_trials`` asks for it, so its newest
    # result goes before the ones it replaced.
    newest = {attempt.trained.key: attempt for attempt, _, _ in matches}
    matches.sort(
        key=lambda match: (
            _attempt_id(match[0].owner.trial) not in first,
            match[0] is not newest[match[0].trained.key],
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
            unasked=unasked,
            continued=search.get(_attempt_id(attempt.owner.trial), False),
            finishes=unfinished.get(attempt.trained.key, False),
        )
        for attempt, params, unasked in matches
    )
    attempts = [each for each in lent if each is not None]
    # Also those that only an earlier search of the phase went on from.
    held = {each.owner.study.study_name for each in attempts if each.continued}
    held.update(study.study_name for study in former)
    return Lending(
        attempts,
        pool.studies,
        [study for study in pool.studies if study.study_name in held],
        left_out,
    )


def possible_takes(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    attempts: Sequence[ExperimentAttempt],
    studies: Sequence[optuna.Study],
    marks: Mapping[str, SearchParam],
) -> Iterator[tuple[ExperimentAttempt, JsonObject]]:
    """Find what the phase could take from others if the values its parents have yet to select turn out right.

    An endless search takes only the trials it goes on from (:func:`former_studies`), those it took before and results at the input of a trial it left unfinished.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: Its parent layer, a mark in place of each value that no phase has selected yet.
    :param Sequence[ExperimentAttempt] attempts: The trials to choose from.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :param Mapping[str, SearchParam] marks: The searched parameter each mark stands for a value of.
    :return Iterator[tuple[ExperimentAttempt, JsonObject]]: Each such attempt and the params the phase would draw it under.
    """
    endless = distinct_trials(phase) is None
    payload = _identity_payload(experiment, phase, inherited)
    layer = ParentLayer(dict(inherited), marks)
    search = _own_search(phase, former_studies(experiment, phase, layer, studies), studies)
    unfinished = _unfinished_inputs(payload, phase, attempts, search)
    for attempt in attempts:
        if attempt.phase == phase.name:
            continue
        attempt_id = _attempt_id(attempt.owner.trial)
        if endless and not (attempt_id in search or attempt.trained.key in unfinished):
            continue
        if not (attempt.finished or search.get(attempt_id)):
            continue
        if (params := may_draw(payload, phase, attempt.trained, marks)) is not None:
            yield attempt, params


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
        if attempt.phase == phase.name
        or attempt.owner.trial.user_attrs.get(ATTEMPT_ID_ATTR) in search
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


def _own_search(
    phase: Phase, former: Sequence[optuna.Study], studies: Sequence[optuna.Study]
) -> dict[object, bool]:
    """Collect the attempts of other phase names that belong to a phase's search: those of the studies it goes on from, and those that its own studies took.

    :param Phase phase: The phase.
    :param Sequence[optuna.Study] former: The studies it goes on from (:func:`former_studies`).
    :param Sequence[optuna.Study] studies: Every study of the experiment.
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
    for study in studies:
        named = _study_phase(study.study_name)
        if named is not None and named[1] == phase.name:
            for attempt, source in rows(study):
                if source is not None:
                    own[attempt] = source.former or own.get(attempt, False)
    return own


def former_studies(
    experiment: Experiment, phase: Phase, layer: ParentLayer, studies: Sequence[optuna.Study]
) -> list[optuna.Study]:
    """Find the studies that a phase ran under another name, whose trials are its own as those of its earlier studies are: the one answer for the trials it counts, the checkpoints it goes on from and the trainers a run waits for.

    Of several former names, it goes on from the one with the study whose search is the closest to its own (:func:`_succession`), if it draws an input there, and then from all studies of that name and of those the phase had in between. A study that ran beside the closest one is another phase's.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param ParentLayer layer: What it inherits.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :return list[optuna.Study]: The studies, oldest first.
    """
    payload = _identity_payload(experiment, phase, layer.values)
    found = [
        (study, named[1], degree)
        for study in sorted(studies, key=opened_order)
        if (named := _study_phase(study.study_name)) is not None
        and (degree := _succession(experiment, phase, study, studies)) is not None
        and redrawn_params(experiment, study, payload, phase, layer)
    ]
    best = min((degree for *_, degree in found), default=None)
    closest = [(study, name) for study, name, degree in found if degree == best]
    names = {name for _, name in closest}
    own = []
    for study, name, degree in found:
        # Under a later name, the phase took over the trials of an earlier one.
        followed = name in names or any(
            source.former and source.phase in names
            for row in study.get_trials(deepcopy=False)
            if (source := taken_from(row)) is not None
        )
        if degree == best or (
            followed
            and not any(_stood_beside(study, other) for other, called in closest if called != name)
        ):
            names.add(name)
            own.append(study)
    return own


def phase_study_name(
    experiment: Experiment, phase: Phase, inherited: JsonObject, studies: Sequence[optuna.Study]
) -> str:
    """Return the name of the study a phase goes on in: its newest one if that ran under its name, the current draws and the reading settings, else a new one.

    An edit never leads back into an earlier study, also when it undoes the one before, a rename included. Every new study starts from all that the phase tried, whereas an earlier one lacks what the phase spent since.

    :param Experiment experiment: Experiment supplying the namespace and the reading settings.
    :param Phase phase: The phase.
    :param JsonObject inherited: The parent layer of the phase's overrides.
    :param Sequence[optuna.Study] studies: Every study of the experiment, those of names the config no longer has among them.
    :return str: The study name.
    """
    address = study_address(experiment, phase, inherited)
    studies = sorted(studies, key=opened_order)
    name = (experiment.experiment, phase.name)
    own = [study for study in studies if _study_phase(study.study_name) == name]
    # A run that was refused before its first trial leaves an empty study, which only the next one may fill, so that the ledger lists the studies in the order they ran.
    ran = [study for study in own if study.get_trials(deepcopy=False)]
    for newest in (*ran[-1:], *own[-1:]):
        if addressed_by(newest.study_name, address):
            later = {study.study_name for study in studies[studies.index(newest) + 1 :]} - {
                study.study_name for study in own
            }
            former = former_studies(
                experiment, phase, ParentLayer(inherited), studies if later else ()
            )
            if later.isdisjoint(study.study_name for study in former):
                return newest.study_name
    earlier = sum(addressed_by(study.study_name, address) for study in own)
    return f"{address}::{earlier + 1}" if earlier else address


def _succession(
    experiment: Experiment, phase: Phase, study: optuna.Study, studies: Sequence[optuna.Study]
) -> int | None:
    """Say how a phase comes to go on from a study of another name.

    The first phase that runs the study's search does, else the first that searches the same values with another sampler, the one of the study's name before the others. So ``lr`` can become ``lr_coarse`` beside a narrower ``lr``. Without either, an edit came with the rename: every phase that is new since and searches a key of the study goes on from a name that is gone, at the inputs it draws, or, under the old parents and fixed values, from a name that a phase with others uses now. Phases are compared with those that have the same parents. The others draw other inputs, though they may run the same search under the study's name, as one learning rate phase per optimizer does. A phase that a config held beside the study's own is no new name of it.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param optuna.Study study: The study.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :return int | None: 0 for the same search, 1 for the same values, 2 for a new phase after an edit, or ``None``.
    """
    named, record = _study_phase(study.study_name), _recorded_identity(study)
    if named is None or named[1] == phase.name or record is None:
        return None
    ran = draw_settings(json_object(record["payload"]["phase"]))
    configs = _configs(study)
    parents = [config[named[1]][1] for config in configs if named[1] in config]
    peers = sorted(
        (
            each
            for each in experiment.phases
            if each.inherits == phase.inherits
            or (each.name == named[1] and each.inherits in parents)
        ),
        key=lambda each: each.name != named[1],
    )
    others = [
        other for other in studies if _study_phase(other.study_name) == (named[0], phase.name)
    ]
    configs += [
        config
        for other in others
        for config in _configs(other)
        if named[1] in config and config[named[1]][0] == ran and config[named[1]][1] in parents
    ]

    def values(settings: JsonObject) -> JsonObject:
        return {**settings, "sampler": None}

    for degree, wanted in enumerate((ran, values(ran))):
        for each in peers:
            draws = current_draws(each)
            if (values(draws) if degree else draws) != wanted:
                continue
            if each.name == named[1]:
                return None
            if not any(each.name in held and held[each.name][0] == draws for held in configs):
                return degree if each is phase else None
    keys, searched = phase.search_space.keys(), json_object(ran["search_space"]).keys()
    if any(phase.name in held for held in configs) or not (keys & searched or keys == searched):
        return None
    namesake = next((each for each in experiment.phases if each.name == named[1]), None)

    def moved(each: Phase) -> bool:
        fixed = current_draws(each)["fixed_overrides"]
        return each.inherits not in parents or fixed != ran["fixed_overrides"]

    return 2 if namesake is None or (moved(namesake) and not moved(phase)) else None


def _configs(study: optuna.Study) -> list[dict[str, tuple[JsonObject, JsonValue]]]:
    """Read the phases of each config that ran in a study (:data:`phasesweep.engine.state.CONFIGS_ATTR`).

    :param optuna.Study study: The study.
    :return list[dict[str, tuple[JsonObject, JsonValue]]]: By phase name, what each phase drew and its parents.
    """
    configs = study.user_attrs.get(CONFIGS_ATTR, [])
    assert isinstance(configs, list)
    return [
        {
            name: (json_object(json_object(each)["draws"]), json_object(each)["inherits"])
            for name, each in json_object(config).items()
        }
        for config in configs
    ]


def record_config(study: optuna.Study, experiment: Experiment) -> None:
    """Record the phases of the config that runs in a study now, if it is the first such config.

    :param optuna.Study study: The study a phase goes on in.
    :param Experiment experiment: The config.
    """
    configs = study.user_attrs.get(CONFIGS_ATTR, [])
    phases = {
        phase.name: {"draws": current_draws(phase), "inherits": phase.inherits}
        for phase in experiment.phases
    }
    if phases not in configs:
        study.set_user_attr(CONFIGS_ATTR, [*configs, phases])


def _stood_beside(study: optuna.Study, other: optuna.Study) -> bool:
    """Say whether a config that ran in a study held the phase of another one too, under the same parents and fixed values.

    :param optuna.Study study: A study.
    :param optuna.Study other: A study of another name.
    :return bool: Whether it did, so that the two are different phases.
    """
    named = _study_phase(other.study_name)
    assert named is not None  # Only studies of phases are compared.
    branches = [
        (draws["fixed_overrides"], parents)
        for draws, parents in (config[named[1]] for config in _configs(other) if named[1] in config)
    ]
    return any(
        (draws["fixed_overrides"], parents) in branches
        for draws, parents in (config[named[1]] for config in _configs(study) if named[1] in config)
    )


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
        if (named := _study_phase(study.study_name)) is not None
        and named[1] == phase.name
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
        return LentAttempt(owner, None, unasked, continued=continued)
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
        return LentAttempt(owner, results[-1], unasked, measurements, continued)
    record = _trial_attempt(attempt.owner.trial, attempt.phase, _experiment_dir(experiment))
    verdicts = artifact_gate_verdicts(record, gates=phase.gates, measurements=measurements)
    if uncopied_value_files(record, experiment) or (verdicts is not None and verdicts.untested):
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
