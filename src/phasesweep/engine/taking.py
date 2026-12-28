"""Take an attempt of another phase name for a draw that would train its input again.

:func:`lend` matches every settled attempt of the experiment (:func:`phasesweep.engine.trainings.training_pool`) to the params under which a phase draws the same input. The matches join the phase's own kept attempts as candidates (:func:`phasesweep.engine.reread.kept_attempts`), so one walk decides every draw, and a trial the phase trained to its end goes before another phase's.

A taken row holds the result under the taking phase's own metric, constraints and gates and names the trial that trained it. It belongs to the study that took it alone: no other study adopts it, and a study under changed reading settings takes the attempt again from the phase that trained it, which alone, also under a new name, keeps and retries what the attempt left on disk.
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence, Set
from functools import cache
from pathlib import Path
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
    current_draws,
    draw_settings,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
)
from phasesweep.engine.launch_environment import environment_changes, same_cohort
from phasesweep.engine.optuna import (
    DrawHistory,
    TakenFrom,
    _study_phase,
    taken_from,
    taken_rows,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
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
    TrainingPool,
    drawn_params,
    may_draw,
    trained_input,
)
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.errors import PhaseSweepError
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
    #: Those of them that hold the phase's own search under a former name.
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

    A draw is certain when ``n_trials`` covers the whole search space, when an earlier study of the phase took its result, or when a name the config dropped, or gave another search, trained it in this very search (:class:`_Claim`). A phase that launched none of its own draws also continues such a name's search of the same values under another sampler or, without one, takes what a dropped name trained. Any other result waits until the sampler draws its configuration, which happens only in a finite search space: counted before that, it would be a trial the sampler never asked for.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param TrainingPool pool: What the experiment trained.
    :param EnvironmentIdentity | None environment: The environment of the phase's own trials, else the one it launches under (:func:`phasesweep.engine.launch_environment.phase_environment`), or ``None`` to leave the comparison to the run.
    :param Collection[str] first: Attempts to take before another of the same input, which are those the parents' winners stand on, so that a phase starts from the measurement its parent selected; the newest goes first otherwise.
    :return Lending: The attempts, and what a changed variable or the phase's name in the input leaves out.
    """
    payload = _identity_payload(experiment, phase, inherited)
    names = {each.name for each in experiment.phases}
    claim = _claim(experiment, phase, pool.studies)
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
    # Trials under another parent's value say nothing about which search the phase continues.
    fits = {_attempt_id(attempt.owner.trial) for attempt, _ in drawn}
    moved = claim.exact & fits or claim.alike & fits
    own = {
        attempt.trained.unnamed or attempt.trained.key: attempt.finished
        for attempt in sorted(pool.attempts, key=lambda attempt: attempt.finished)
        if attempt.phase == phase.name and drawn_params(payload, phase, attempt.trained) is not None
    }
    whole = draws_whole_space(phase)
    finite = distinct_trials(phase) is not None
    start = inherited_start(phase, inherited_baselines(experiment, phase, inherited))
    # Of several names the config dropped, a phase continues the one that ran its search.
    gone = moved or {_attempt_id(each.owner.trial) for each, _ in drawn if each.phase not in names}
    search = claim.took.keys() | claim.exact | (set() if own else gone)
    unfinished = _unfinished_inputs(payload, phase, pool.attempts, search)
    matches: list[tuple[ExperimentAttempt, JsonObject, bool]] = []
    goes_on: set[str] = set()
    elsewhere: dict[str, optuna.trial.FrozenTrial] = {}
    lenders: set[str] = set()
    # What this phase would take if the input did not name the phase that trained it.
    named: dict[str, str] = {}
    for attempt, params in drawn:
        unnamed = attempt.trained.unnamed
        attempt_id = _attempt_id(attempt.owner.trial)
        left = attempt_id in search
        unasked = whole or left
        if not claim.admits(attempt, left=left):
            continue
        if left and (claim.own(attempt) or not attempt.finished):
            goes_on.add(attempt_id)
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
        return Lending(left_out=left_out)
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
            continued=_attempt_id(attempt.owner.trial) in goes_on,
            finishes=unfinished.get(attempt.trained.key, False),
        )
        for attempt, params, unasked in matches
    )
    attempts = [each for each in lent if each is not None]
    former = {each.owner.study.study_name for each in attempts if each.continued}
    return Lending(
        attempts,
        pool.studies,
        [study for study in pool.studies if study.study_name in former],
        left_out,
    )


def possible_takes(
    experiment: Experiment,
    phase: Phase,
    payload: JsonObject,
    attempts: Sequence[ExperimentAttempt],
    studies: Sequence[optuna.Study],
    marks: Mapping[str, SearchParam],
) -> Iterator[tuple[ExperimentAttempt, JsonObject]]:
    """Find what the phase could take from others if the values its parents have yet to select turn out right.

    An endless search takes only the trials of a dropped name, those of another name's earlier search that it continues, those it took before and results at the input of a trial it left unfinished.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param JsonObject payload: Its identity payload, a mark in place of each inherited value that no phase has selected yet.
    :param Sequence[ExperimentAttempt] attempts: The trials to choose from.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :param Mapping[str, SearchParam] marks: The searched parameter each mark stands for a value of.
    :return Iterator[tuple[ExperimentAttempt, JsonObject]]: Each such attempt and the params the phase would draw it under.
    """
    endless = distinct_trials(phase) is None
    names = {each.name for each in experiment.phases}
    claim = _claim(experiment, phase, studies)
    gone = {_attempt_id(each.owner.trial) for each in attempts if each.phase not in names}
    search = claim.exact | claim.alike | claim.took.keys() | gone
    unfinished = _unfinished_inputs(payload, phase, attempts, search)
    for attempt in attempts:
        if attempt.phase == phase.name:
            continue
        left = _attempt_id(attempt.owner.trial) in search
        if endless and not (left or attempt.trained.key in unfinished):
            continue
        if not claim.admits(attempt, left=left):
            continue
        if (params := may_draw(payload, phase, attempt.trained, marks)) is not None:
            yield attempt, params


def _unfinished_inputs(
    payload: JsonObject, phase: Phase, attempts: Sequence[ExperimentAttempt], search: Set[object]
) -> dict[str, bool]:
    """Find the inputs a phase still owes a result to go on with its trials: those of its unfinished ones and, under ``repeats``, the missing members of the groups it started. It takes the score of whichever phase finishes one.

    :param JsonObject payload: The phase's current identity payload.
    :param Phase phase: The phase.
    :param Sequence[ExperimentAttempt] attempts: What the experiment trained.
    :param Set[object] search: The attempts of other names that belong to the phase's search.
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


class _Claim(NamedTuple):
    """The attempts of other phase names that belong to the search a phase runs, by attempt ID."""

    #: Those of this very search in studies of a name that runs another now, as after a rename.
    exact: Set[object]
    #: Those of a search of the same values under another sampler, which the phase continues only without the first.
    alike: Set[object]
    #: Those of a study the phase goes on from (:func:`continuing_phases`).
    heir: Set[object]
    #: Those that a study of the phase took, and whether as trials of its own (:attr:`phasesweep.engine.optuna.TakenFrom.former`).
    took: Mapping[object, bool]

    def own(self, attempt: ExperimentAttempt) -> bool:
        """Say whether the phase counts an attempt as a trial it ran itself.

        :param ExperimentAttempt attempt: The attempt, of another phase name.
        :return bool: Whether it does.
        """
        attempt_id = _attempt_id(attempt.owner.trial)
        return self.took.get(attempt_id, attempt_id in self.heir)

    def admits(self, attempt: ExperimentAttempt, *, left: bool) -> bool:
        """Say whether the phase can take an attempt.

        A crash has spent a trial of the phase that goes on from its study. An interrupted trial still owes its result to every phase that continues its search: the first to run goes on from its checkpoint, and the others take the score.

        :param ExperimentAttempt attempt: The attempt, of another phase name.
        :param bool left: Whether the phase continues the search it belongs to.
        :return bool: Whether it can.
        """
        owed = self.own(attempt) or _trial_interrupted(attempt.owner.trial)
        return attempt.finished or (left and owed)


def _claim(experiment: Experiment, phase: Phase, studies: Sequence[optuna.Study]) -> _Claim:
    """Collect what the ledger holds of the search a phase runs. A study includes what it kept from an earlier edit.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :return _Claim: The attempts.
    """

    def values(settings: JsonObject | None) -> JsonObject:
        return {**(settings or {}), "sampler": None}

    searches = {each.name: current_draws(each) for each in experiment.phases}
    here = searches[phase.name]
    exact: set[object] = set()
    alike: set[object] = set()
    heir: set[object] = set()
    took: dict[object, bool] = {}
    for study in studies:
        named, record = _study_phase(study.study_name), _recorded_identity(study)
        rows = {
            row.user_attrs.get(ATTEMPT_ID_ATTR): taken_from(row)
            for row in study.get_trials(deepcopy=False)
        }
        if named is None or record is None:
            continue
        if named[1] == phase.name:
            took |= {row: source.former for row, source in rows.items() if source is not None}
            continue
        if phase in continuing_phases(experiment, study):
            heir |= {row for row, source in rows.items() if source is None or source.former}
        ran = draw_settings(json_object(record["payload"]["phase"]))
        now = searches.get(named[1])
        if now != ran == here:
            exact |= rows.keys()
        elif values(now) != values(ran) == values(here):
            alike |= rows.keys()
    return _Claim(exact, alike, heir, took)


def continuing_phases(experiment: Experiment, study: optuna.Study) -> list[Phase]:
    """Find the phases that go on from a study, at most one of those with the same parents: it waits for a trainer that a killed run left there and counts its crashes, at the inputs it draws.

    That is the phase that runs the study's search now: the one of its name, else the first in the config, as when ``lr`` becomes ``lr_coarse`` and a narrower ``lr`` is added. When none does, it is the phase of its name, however that was edited. For a name the config dropped, an edit came with the rename, so it is the first phase that searches the same values with another sampler, else the first that searches the same keys. Phases with other parents draw other inputs, though they may search the same values, as one learning rate phase per optimizer does. A phase that ran its present search beside the study is no new name of it (:func:`_neighbors`).

    :param Experiment experiment: The config.
    :param optuna.Study study: A study of any phase.
    :return list[Phase]: The phases, the one of the study's name first, or none for a dropped name whose search no phase runs.
    """
    named, record = _study_phase(study.study_name), _recorded_identity(study)
    phases = sorted(experiment.phases, key=lambda each: named is None or each.name != named[1])
    own = phases[0] if named is not None and phases[0].name == named[1] else None
    if record is None:
        return [] if own is None else [own]

    def likeness(settings: JsonObject) -> tuple[JsonObject, JsonObject, JsonObject]:
        """Give the settings from the whole search to what it is about."""
        keys: list[JsonValue] = [*sorted(json_object(settings["search_space"]))]
        about: JsonObject = {"keys": keys, "fixed_overrides": settings["fixed_overrides"]}
        return settings, {**settings, "sampler": None}, about

    ran = likeness(draw_settings(json_object(record["payload"]["phase"])))
    now = [(each, likeness(current_draws(each))) for each in phases]
    if any(each is not own and has[-1] == ran[-1] for each, has in now):
        beside = _neighbors(experiment, study)
        now = [(each, has) for each, has in now if each is own or (each.name, has[0]) not in beside]
    found = []
    for parents in dict.fromkeys(tuple(each.inherits) for each in phases):
        peers = [(each, has) for each, has in now if tuple(each.inherits) == parents]
        exact, alike, about = (
            next((each for each, has in peers if has[degree] == wanted), None)
            for degree, wanted in enumerate(ran)
        )
        if own is None:
            heir = exact or alike or about
        else:
            heir = exact or (own if tuple(own.inherits) == parents else None)
        if heir is not None:
            found.append(heir)
    return found


def _neighbors(experiment: Experiment, study: optuna.Study) -> list[tuple[str, JsonObject]]:
    """List the phases of the configs under which a study's trials were launched.

    :param Experiment experiment: The config, which says where the runs recorded theirs.
    :param optuna.Study study: A study of any phase.
    :return list[tuple[str, JsonObject]]: Each one's name and what it drew then.
    """
    root = _experiment_dir(experiment)
    generations = {
        row.user_attrs.get(GENERATION_ID_ATTR)
        for row in study.get_trials(deepcopy=False)
        if taken_from(row) is None
    }
    return [
        ran
        for generation in generations
        if isinstance(generation, str)
        for ran in _phases_of_run(root, generation)
    ]


@cache
def _phases_of_run(root: Path, generation: str) -> list[tuple[str, JsonObject]]:
    """Read the phases of the config a run recorded, which never changes.

    :param Path root: The experiment's artifact root.
    :param str generation: The run's generation ID.
    :return list[tuple[str, JsonObject]]: Each phase's name and what it drew, or none when the record is gone.
    """
    try:
        ran = _load_generation_experiment(root, generation)
    except PhaseSweepError:
        return []
    return [(phase.name, current_draws(phase)) for phase in ran.phases]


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
