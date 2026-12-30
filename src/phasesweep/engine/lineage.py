"""Tell which phase of an earlier config each phase of the current one is.

An edit is the difference between two configs, so a rename shows only there. The first phase that opens a study under an edited config records that config in the ledger, together with the earlier phases that each of its phases goes on from (:func:`record_config`). :func:`_match` decides that once, from what the configs draw and which phases have trials. Every reader takes the answer from the record: which trials a phase counts, which checkpoints it goes on from, which trainers a run waits for and which study it opens.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    Repeats,
    SearchParam,
    draw_spelling,
    lattice_steps,
    respelled_number,
    sampler_search_space,
    space_contains,
    space_draws,
)
from phasesweep.engine.fingerprints import addressed_by, current_draws, study_address
from phasesweep.engine.ledger import experiment_studies_for
from phasesweep.engine.optuna import _study_phase
from phasesweep.engine.repeats import _SEARCH_SPACE
from phasesweep.engine.state import CONFIG_ATTR, OPENED_ATTR
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    json_object,
    json_text,
    json_value,
    strict_json_loads,
)

#: A phase of a config that ran, as the config's number and the phase's name.
_Place = tuple[int, str]


class _Past(NamedTuple):
    """A phase as one config had it."""

    #: The number of the config and the phase's name.
    place: _Place
    #: What it drew and from which parents (:func:`_drawing`).
    drew: JsonObject
    #: The phases of earlier configs that it goes on from, or none when that config added it.
    was: list[_Place]
    #: This place and each one it goes on from.
    line: frozenset[_Place]


def _drawing(phase: Phase) -> JsonObject:
    """Return what tells an edited phase from an unchanged one: what it draws and from which parents.

    :param Phase phase: The phase.
    :return JsonObject: Its draw settings and ``inherits``.
    """
    return {**current_draws(phase), "inherits": [*phase.inherits]}


def _names(value: JsonValue) -> list[str]:
    """Narrow a recorded list of phase names.

    :param JsonValue value: The list.
    :return list[str]: The names.
    """
    assert isinstance(value, list)
    return [name for name in value if isinstance(name, str)]


def _former(value: JsonValue) -> list[_Place]:
    """Narrow the recorded places of the phases that one goes on from.

    :param JsonValue value: The list.
    :return list[_Place]: The places.
    """
    assert isinstance(value, list)
    pairs = [each for each in value if isinstance(each, list)]
    return [(at, name) for at, name in pairs if isinstance(at, int) and isinstance(name, str)]


def _with_config(
    configs: Sequence[Mapping[str, _Past]],
    drawing: Mapping[str, JsonObject],
    was: Mapping[str, list[_Place]],
) -> list[Mapping[str, _Past]]:
    """Add a config to those that ran before it.

    :param Sequence[Mapping[str, _Past]] configs: Those configs, by phase name, oldest first.
    :param Mapping[str, JsonObject] drawing: What each phase of the new one draws.
    :param Mapping[str, list[_Place]] was: The phases each of them goes on from.
    :return list[Mapping[str, _Past]]: All of them.
    """
    at = len(configs)
    added = {
        name: _Past((at, name), drew, was[name], _line(configs, was[name]) | {(at, name)})
        for name, drew in drawing.items()
    }
    return [*configs, added]


def _line(configs: Sequence[Mapping[str, _Past]], was: Sequence[_Place]) -> frozenset[_Place]:
    """Join the lines of some earlier phases.

    :param Sequence[Mapping[str, _Past]] configs: The configs, oldest first.
    :param Sequence[_Place] was: The phases.
    :return frozenset[_Place]: The places of all.
    """
    return frozenset[_Place]().union(*(configs[at][name].line for at, name in was))


class StudyLineage:
    """Phase history and study ownership for one reading of the ledger."""

    def __init__(self, experiment: Experiment, studies: Sequence[optuna.Study]) -> None:
        """Resolve the current config against the openings of all studies.

        :param Experiment experiment: Current config.
        :param Sequence[optuna.Study] studies: All studies of the experiment, oldest first under each name.
        """
        recorded = {}
        ran = {}
        by_phase: dict[str, list[optuna.Study]] = {}
        empty: set[str] = set()
        for study in studies:
            attrs = study.user_attrs
            for key, value in attrs.items():
                if key.startswith(CONFIG_ATTR):
                    recorded[int(key.removeprefix(CONFIG_ATTR))] = json_object(value)
            named = _study_phase(study.study_name)
            if named is None or named[0] != experiment.experiment:
                continue
            by_phase.setdefault(named[1], []).append(study)
            if not study.get_trials(deepcopy=False):
                empty.add(study.study_name)
            elif isinstance(opened := attrs.get(OPENED_ATTR), int):
                ran[study.study_name] = (opened, named[1])
        drawing = {phase.name: _drawing(phase) for phase in experiment.phases}
        configs = _history(
            json_text(
                {str(number): recorded[number] for number in sorted(recorded)}, sort_keys=False
            ),
            json_text(drawing, sort_keys=False),
            frozenset(ran.values()),
        )
        now = configs[-1]
        others = {
            name
            for name, place in ran.items()
            if place[1] in now and place not in now[place[1]].line
        }
        self.experiment = experiment
        self.studies = studies
        self.configs = configs
        self.ran = ran
        self.others = others
        self.by_phase = by_phase
        self.empty = empty

    def former(self, phase: Phase) -> list[optuna.Study]:
        """Find studies the phase ran under another name.

        :param Phase phase: The current phase.
        :return list[optuna.Study]: Its earlier studies in ledger order.
        """
        line = self.configs[-1][phase.name].line
        return [
            study
            for study in self.studies
            if (place := self.ran.get(study.study_name)) is not None
            and place[1] != phase.name
            and place in line
        ]

    def own(self, phase: Phase, found: Sequence[optuna.Study] | None = None) -> list[optuna.Study]:
        """Keep the studies of this name that belong to the phase.

        :param Phase phase: The current phase.
        :param Sequence[optuna.Study] | None found: A caller's copy of the named studies, or the ledger's by default.
        :return list[optuna.Study]: The phase's own studies in the same order.
        """
        if found is None:
            found = self.by_phase.get(phase.name, ())
        return [study for study in found if study.study_name not in self.others]

    def phase_study_name(self, phase: Phase, inherited: JsonObject) -> str:
        """Address the newest study if its draws and reading still match, otherwise a new one.

        Reversing an edit cannot reopen an earlier study. It lacks the trials spent since.

        :param Phase phase: The current phase.
        :param JsonObject inherited: Its parent overrides.
        :return str: The study name.
        """
        address = study_address(self.experiment, phase, inherited)
        own = self.by_phase.get(phase.name, [])
        # A run that was refused before its first trial leaves an empty study, which only the next one may fill, so that the ledger lists the studies in the order they ran.
        ran = [study for study in self.own(phase) if study.study_name not in self.empty]
        empty = [study for study in own[-1:] if study.study_name in self.empty]
        for newest in (*ran[-1:], *empty):
            if addressed_by(newest.study_name, address):
                opened = self.ran.get(newest.study_name)
                # What the phase ran under other names since the study was opened.
                if opened is None or not any(
                    place in self.configs[-1][phase.name].line and place[1] != phase.name
                    for place in set(self.ran.values()) - self.configs[opened[0]][phase.name].line
                ):
                    return newest.study_name
        earlier = sum(addressed_by(study.study_name, address) for study in own)
        return f"{address}::{earlier + 1}" if earlier else address


@lru_cache(maxsize=8)
def _history(recorded: str, current: str, ran: frozenset[_Place]) -> Sequence[Mapping[str, _Past]]:
    """Read the edit once for each state of the ledger, which every reader asks about.

    :param str recorded: The recorded configs by number as JSON, oldest first.
    :param str current: What each phase of the current one draws, as JSON.
    :param frozenset[_Place] ran: The phases with trials.
    :return Sequence[Mapping[str, _Past]]: The configs by phase name, the current one last.
    """
    configs: list[Mapping[str, _Past]] = []
    for config in json_object(strict_json_loads(recorded)).values():
        phases = {name: json_object(phase) for name, phase in json_object(config).items()}
        configs = _with_config(
            configs,
            {name: json_object(phase["drew"]) for name, phase in phases.items()},
            {name: _former(phase["was"]) for name, phase in phases.items()},
        )
    drawing = {
        name: json_object(drew) for name, drew in json_object(strict_json_loads(current)).items()
    }
    if configs and {name: past.drew for name, past in configs[-1].items()} == drawing:
        return configs
    return _with_config(configs, drawing, _match(configs, drawing, ran))


def record_config(study: optuna.Study, experiment: Experiment) -> None:
    """Record the config, if an edit changed what a phase draws, and in a study without trials that this config opened it.

    :param optuna.Study study: The study a phase is about to go on in.
    :param Experiment experiment: The config.
    """
    studies = experiment_studies_for(study)
    history = StudyLineage(experiment, studies)
    configs = history.configs
    number = len(configs) - 1
    record: JsonObject = {
        name: {"drew": past.drew, "was": [[*place] for place in past.was]}
        for name, past in configs[-1].items()
    }
    key = f"{CONFIG_ATTR}{number}"
    if not any(key in each.user_attrs for each in studies):
        study.set_user_attr(key, record)
    if study.study_name in history.empty and study.user_attrs.get(OPENED_ATTR) != number:
        study.set_user_attr(OPENED_ATTR, number)


def _match(
    configs: Sequence[Mapping[str, _Past]],
    drawing: Mapping[str, JsonObject],
    ran: Collection[_Place],
) -> dict[str, list[_Place]]:
    """Link searches by unchanged draws, name and uncovered parts of a split or merge.

    :param Sequence[Mapping[str, _Past]] configs: Recorded configs, oldest first.
    :param Mapping[str, JsonObject] drawing: The edited config's phases.
    :param Collection[_Place] ran: Places with trials.
    :return dict[str, list[_Place]]: The earlier phases by phase name.
    """
    was: dict[str, list[_Place]] = {name: [] for name in drawing}
    if not configs:
        return was

    boxes = {name: _box(drawing, name) for name in drawing}
    old: dict[_Place, dict[str, SearchParam]] = {}
    candidates: dict[_Place, list[str]] = {}
    exact: dict[_Place, list[str]] = {}
    for config in reversed(configs):
        previous = {name: past.drew for name, past in config.items()}
        for former, past in config.items():
            if config is not configs[-1] and past.line.isdisjoint(ran):
                continue
            place = past.place
            old[place] = _box(previous, former)
            candidates[place] = [
                name
                for name in drawing
                if _overlap(past.drew, drawing[name], old[place], boxes[name])
            ]
            exact[place] = [
                name
                for name in candidates[place]
                if old[place] == boxes[name]
                and all(
                    past.drew[key] == drawing[name][key]
                    for key in ("search_space", "sampler", "repeats")
                )
            ]

    # An unchanged search keeps its history. Pair exact renames (including
    # swaps) next. Equivalent copies pair in declaration order so one crash
    # cannot spend the budget of every copy added beside it.
    last = len(configs) - 1
    continued = {p for config in configs for past in config.values() for p in past.was}
    paired = {name: past.place for name, past in configs[-1].items() if name in exact[past.place]}
    for place, same in exact.items():
        if place in continued or place in paired.values():
            continue
        for name in same:
            if name not in paired:
                paired[name] = place
                break
    for name, place in paired.items():
        was[name].append(place)
    for name, past in configs[-1].items():
        if name not in candidates[past.place]:
            continue
        # A name that survives a renumbering follows its new search. If the
        # other name disappeared, a range edit can also be a merge.
        if name not in paired or (
            paired[name][1] not in drawing and past.place not in paired.values()
        ):
            was[name].append(past.place)

    # A split or merge can span several edits. Only assume a split where
    # the continuing search leaves some of the shared inputs uncovered.
    lines = {name: _line(configs, places) for name, places in was.items()}
    for place, matches in candidates.items():
        at, former = place
        past = configs[at][former]
        if past.line.isdisjoint(ran):
            continue
        owners = [name for name in matches if place in lines[name]]
        if any(other in exact[place] for other in owners):
            continue
        # If the whole search moved, a probe inside it starts independently.
        keys = json_object(past.drew["search_space"]).keys()
        whole = [
            name
            for name in matches
            if not lines[name]
            and keys == json_object(drawing[name]["search_space"]).keys()
            and _covers(boxes[name], old[place], old[place])
        ]
        for name in matches:
            if name in paired or place in _line(configs, was[name]):
                continue
            restored = not was[name] and (name == former or name in exact[place])
            if not restored:
                if any(_covers(boxes[other], old[place], boxes[name]) for other in owners):
                    continue
                if not owners and whole and name not in whole and not lines[name]:
                    continue
                if (at < last or past.drew["sampler"] != drawing[name]["sampler"]) and any(
                    _covers(old[p], old[place], boxes[name])
                    for p in was[name]
                    if p[0] > at or p in lines[name]
                ):
                    continue
            was[name].append(place)
    return was


def _overlap(
    before: JsonObject,
    after: JsonObject,
    old: Mapping[str, SearchParam],
    new: Mapping[str, SearchParam],
) -> bool:
    """Start a new budget when every search key changes, even if the name stays.

    Matching resolved inputs still lend their results and checkpoints at a draw.
    Trainer defaults therefore play no part in assigning search history.

    :param JsonObject before: The earlier phase's draws.
    :param JsonObject after: The edited phase's draws.
    :param Mapping[str, SearchParam] old: The earlier phase's possible inputs.
    :param Mapping[str, SearchParam] new: The edited phase's possible inputs.
    :return bool: Whether the searches can share history.
    """
    had = json_object(before["search_space"]).keys()
    has = json_object(after["search_space"]).keys()
    return (had == has or not had.isdisjoint(has)) and all(
        _common(old[key], new[key]) for key in old.keys() & new.keys()
    )


class _Fixed(CategoricalParam):
    """A fixed value, as a search with one choice."""


def _fixed(values: JsonObject) -> dict[str, SearchParam]:
    """Represent configured trainer values as single-choice axes."""
    return {
        key: _Fixed.model_construct(type="categorical", choices=[value])
        for key, value in values.items()
    }


def _box(
    drawing: Mapping[str, JsonObject], name: str, *, exported: bool = False
) -> dict[str, SearchParam]:
    """Return the values a phase can train or export, by trainer key.

    :param Mapping[str, JsonObject] drawing: What each phase of its config draws.
    :param str name: The name of the phase.
    :param bool exported: Whether to exclude the repeat key as a winner does.
    :return dict[str, SearchParam]: The values, without the keys that only the trainer config sets.
    """
    box: dict[str, SearchParam] = {}
    drew = drawing[name]
    for parent in _names(drew["inherits"]):
        box |= _box(drawing, parent, exported=True)
    box |= _SEARCH_SPACE.validate_python(drew["search_space"])
    box |= _fixed(json_object(drew["fixed_overrides"]))
    repeats = drew["repeats"]
    if repeats is None:
        return box
    axis = Repeats.model_validate(repeats)
    if exported:
        box.pop(axis.key, None)
        return box
    return sampler_search_space(box, axis)


def _holds(param: SearchParam, value: object) -> bool:
    """Say whether a parameter draws a value, in either spelling of a whole number.

    :param SearchParam param: The parameter.
    :param object value: The value.
    :return bool: Whether it does.
    """
    return space_contains(param, value) or respelled_number(param, value) is not None


def _ends(param: SearchParam) -> Sequence[object]:
    """List the values that span a parameter: its choices or its bounds.

    :param SearchParam param: The parameter.
    :return Sequence[object]: The values.
    """
    return param.choices if isinstance(param, CategoricalParam) else (param.low, param.high)


def _common(one: SearchParam, two: SearchParam) -> Sequence[object]:
    """List the values that span what two parameters both draw.

    :param SearchParam one: A parameter.
    :param SearchParam two: The other one.
    :return Sequence[object]: The values, none when they share nothing.
    """
    if isinstance(one, CategoricalParam) or isinstance(two, CategoricalParam):
        listed, other = (one, two) if isinstance(one, CategoricalParam) else (two, one)
        return [value for value in _ends(listed) if _holds(other, value)]
    low, high = max(one.low, two.low), min(one.high, two.high)
    return (low, high) if low <= high else ()


def _covers_axis(axis: SearchParam, one: SearchParam, two: SearchParam) -> bool:
    """Prove that an axis draws the shared values of two searches.

    :param SearchParam axis: The axis that might cover the shared values.
    :param SearchParam one: One of the other two axes.
    :param SearchParam two: The second axis.
    :return bool: Whether the bounds and spacing prove coverage.
    """
    common = _common(one, two)
    if not all(space_draws(axis, draw_spelling(axis, json_value(value))) for value in common):
        return False
    if isinstance(one, CategoricalParam) or isinstance(two, CategoricalParam):
        return True
    if len(set(common)) <= 1:
        return True
    if isinstance(axis, CategoricalParam) or axis.type != one.type or axis.type != two.type:
        return False
    step = axis.step
    if step is None:
        return True
    # An enclosing lattice covers the interior only if one of the two lattices is aligned with
    # it and advances by whole steps of it. The actual trial inputs still decide which carry.
    return any(
        other.step is not None
        and lattice_steps(other.step, 0, step) is not None
        and lattice_steps(other.low, axis.low, step) is not None
        for other in (one, two)
    )


def _covers(
    box: Mapping[str, SearchParam],
    one: Mapping[str, SearchParam],
    two: Mapping[str, SearchParam],
) -> bool:
    """Say whether a phase can train all that two others both can.

    :param Mapping[str, SearchParam] box: What the phase can train (:func:`_box`).
    :param Mapping[str, SearchParam] one: What one of the others can.
    :param Mapping[str, SearchParam] two: What the other can.
    :return bool: Whether it can.
    """
    for key in box.keys() | one.keys() | two.keys():
        theirs = [each[key] for each in (one, two) if key in each]
        if key not in box:
            if len(theirs) == 2:
                return False
        elif theirs and not _covers_axis(box[key], theirs[0], theirs[-1]):
            return False
    return True
