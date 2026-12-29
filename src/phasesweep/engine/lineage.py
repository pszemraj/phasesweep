"""Tell which phase of an earlier config each phase of the current one is.

An edit is the difference between two configs, so a rename shows only there. The first phase that opens a study under an edited config records that config in the ledger, together with the earlier phases that each of its phases goes on from (:func:`record_config`). :func:`_match` decides that once, from what the configs draw and which phases have trials. Every reader takes the answer from the record: which trials a phase counts, which checkpoints it goes on from, which trainers a run waits for and which study it opens.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from itertools import chain
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    Repeats,
    SearchParam,
    distinct_trials,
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


def _configs(
    experiment: Experiment, studies: Sequence[optuna.Study]
) -> Sequence[Mapping[str, _Past]]:
    """Read the configs that ran and add the current one, unless every phase draws the same as in the last of them.

    :param Experiment experiment: The config.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :return Sequence[Mapping[str, _Past]]: The configs by phase name, the current one last.
    """
    recorded = {
        int(key.removeprefix(CONFIG_ATTR)): json_object(value)
        for study in studies
        for key, value in study.user_attrs.items()
        if key.startswith(CONFIG_ATTR)
    }
    drawing = {phase.name: _drawing(phase) for phase in experiment.phases}
    return _history(
        json_text({str(number): recorded[number] for number in sorted(recorded)}, sort_keys=False),
        json_text(drawing, sort_keys=False),
        frozenset(_ran(studies).values()),
    )


@lru_cache(maxsize=8)
def _history(recorded: str, current: str, ran: frozenset[_Place]) -> Sequence[Mapping[str, _Past]]:
    """Read the edit once for each state of the ledger, which every reader asks about.

    :param str recorded: The recorded configs by number as JSON, oldest first.
    :param str current: What each phase of the current one draws, as JSON.
    :param frozenset[_Place] ran: The phases that have trials.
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


def _ran(studies: Sequence[optuna.Study]) -> dict[str, _Place]:
    """Return which phase of which config opened each study that has trials.

    :param Sequence[optuna.Study] studies: The studies.
    :return dict[str, _Place]: By study name.
    """
    places = {}
    for study in studies:
        named, opened = _study_phase(study.study_name), study.user_attrs.get(OPENED_ATTR)
        if named is not None and isinstance(opened, int) and study.get_trials(deepcopy=False):
            places[study.study_name] = (opened, named[1])
    return places


def record_config(study: optuna.Study, experiment: Experiment) -> None:
    """Record the config, if an edit changed what a phase draws, and in a study without trials that this config opened it.

    :param optuna.Study study: The study a phase is about to go on in.
    :param Experiment experiment: The config.
    """
    studies = experiment_studies_for(study)
    configs = _configs(experiment, studies)
    number = len(configs) - 1
    record: JsonObject = {
        name: {"drew": past.drew, "was": [[*place] for place in past.was]}
        for name, past in configs[-1].items()
    }
    key = f"{CONFIG_ATTR}{number}"
    if not any(key in each.user_attrs for each in studies):
        study.set_user_attr(key, record)
    if not study.get_trials(deepcopy=False) and study.user_attrs.get(OPENED_ATTR) != number:
        study.set_user_attr(OPENED_ATTR, number)


def former_studies(
    experiment: Experiment, phase: Phase, studies: Sequence[optuna.Study]
) -> list[optuna.Study]:
    """Find the studies that a phase ran under another name, whose trials are its own as those of its earlier studies are (:func:`own_studies`).

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the experiment, those of one name oldest first.
    :return list[optuna.Study]: The studies.
    """
    line = _configs(experiment, studies)[-1][phase.name].line
    ran = _ran(studies)
    former = {name for name, place in ran.items() if place in line and place[1] != phase.name}
    return [study for study in studies if study.study_name in former]


def own_studies(
    experiment: Experiment,
    phase: Phase,
    studies: Sequence[optuna.Study],
    found: Sequence[optuna.Study] | None = None,
) -> list[optuna.Study]:
    """Find the studies that a phase ran under its name, without those that ran while another phase had it. To the phase, their trials are those of any other phase.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :param Sequence[optuna.Study] | None found: The studies of its name as the caller holds them, defaults to those among ``studies``.
    :return list[optuna.Study]: Its own ones, in the same order.
    """
    others = studies_of_others(experiment, studies)
    if found is None:
        name = (experiment.experiment, phase.name)
        found = [study for study in studies if _study_phase(study.study_name) == name]
    return [study for study in found if study.study_name not in others]


def studies_of_others(experiment: Experiment, studies: Sequence[optuna.Study]) -> set[str]:
    """Find the studies under a name of the config that another phase had when they ran.

    :param Experiment experiment: The config.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :return set[str]: Their names.
    """
    now = _configs(experiment, studies)[-1]
    return {
        name
        for name, place in _ran(studies).items()
        if place[1] in now and place not in now[place[1]].line
    }


def unclaimed_studies(
    experiment: Experiment, phase: Phase, studies: Sequence[optuna.Study]
) -> set[str]:
    """Find the studies whose unfinished trials a phase may finish although they are not its own: those that no phase of the config goes on from, if the phase's search is finite, so that it comes to the input by itself.

    The run waits for the trainer of such a trial as long as it lives, and goes on from its checkpoint after that.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the experiment.
    :return set[str]: Their names.
    """
    if distinct_trials(phase) is None:
        return set()
    now = _configs(experiment, studies)[-1]
    held = {place for past in now.values() for place in past.line}
    return {name for name, place in _ran(studies).items() if place not in held}


def phase_study_name(
    experiment: Experiment, phase: Phase, inherited: JsonObject, studies: Sequence[optuna.Study]
) -> str:
    """Return the name of the study a phase goes on in: its newest one if that ran under the current draws and reading settings, else a new one.

    An edit never leads back into an earlier study, also when it undoes the one before, a rename included. Every new study starts from all that the phase tried, whereas an earlier one lacks what the phase spent since.

    :param Experiment experiment: Experiment supplying the namespace and the reading settings.
    :param Phase phase: The phase.
    :param JsonObject inherited: The parent layer of the phase's overrides.
    :param Sequence[optuna.Study] studies: Every study of the experiment, those of names the config no longer has among them, those of one name oldest first.
    :return str: The study name.
    """
    address = study_address(experiment, phase, inherited)
    places, configs = _ran(studies), _configs(experiment, studies)
    name = (experiment.experiment, phase.name)
    own = [study for study in studies if _study_phase(study.study_name) == name]
    # A run that was refused before its first trial leaves an empty study, which only the next one may fill, so that the ledger lists the studies in the order they ran.
    mine = own_studies(experiment, phase, studies)
    ran = [study for study in mine if study.get_trials(deepcopy=False)]
    empty = [study for study in own[-1:] if not study.get_trials(deepcopy=False)]
    for newest in (*ran[-1:], *empty):
        if addressed_by(newest.study_name, address):
            opened = places.get(newest.study_name)
            # What the phase ran under other names since the study was opened.
            if opened is None or not any(
                place in configs[-1][phase.name].line and place[1] != phase.name
                for place in {*places.values()} - configs[opened[0]][phase.name].line
            ):
                return newest.study_name
    earlier = sum(addressed_by(study.study_name, address) for study in own)
    return f"{address}::{earlier + 1}" if earlier else address


def _match(
    configs: Sequence[Mapping[str, _Past]],
    drawing: Mapping[str, JsonObject],
    ran: Collection[_Place],
) -> dict[str, list[_Place]]:
    """Find the earlier phases that each phase of an edited config goes on from.

    A parent that was renamed still is the parent, and one whose name went to another phase no longer is, so a child is compared once its parents are matched. Each round settles the phases below those the round before settled.

    :param Sequence[Mapping[str, _Past]] configs: The configs that ran, oldest first.
    :param Mapping[str, JsonObject] drawing: What each phase of the edited one draws.
    :param Collection[_Place] ran: The phases that have trials.
    :return dict[str, list[_Place]]: The earlier phases by phase name.
    """
    was: dict[str, list[_Place]] = {
        name: [configs[-1][name].place] if configs and name in configs[-1] else []
        for name in drawing
    }
    for _ in drawing:
        settled = _Edit(configs, drawing, ran, was).match()
        if settled == was:
            break
        was = settled
    return was


class _Likeness(NamedTuple):
    """How a phase differs from an earlier one, whatever their names. The least is the closest."""

    #: Whether it has other parents.
    parents: bool
    #: Whether it has other repeats, or one of the two fixes a key that the other leaves to the trainer config.
    fixed: bool
    #: The part of the earlier search that it does not draw.
    lacks: float
    #: The part of its own search that the earlier one did not draw.
    adds: float
    #: Whether its search reads otherwise in any way.
    space: bool
    sampler: bool

    @property
    def exact(self) -> bool:
        """Say whether both run the same search."""
        return self.same_search and not self.sampler

    @property
    def same_search(self) -> bool:
        """Say whether both search the same values, under any sampler."""
        return not (self.parents or self.fixed or self.space)

    @property
    def cost(self) -> float:
        """Count the edits that lead from the one to the other. An edited search costs more the less of the old one it draws, and other parents or a value that only one of them sets, which few earlier trials fit, cost the most."""
        space = 1 + 0.6 * self.lacks + 0.15 * self.adds if self.space else 0.0
        return 2 * self.parents + 2 * self.fixed + space + 1.25 * self.sampler


#: The cost of a new phase. It is more than most pairs cost, so that one edit explains a search that went and another that came where it can. A pair that differs in more is none.
_NEW = 4.5
#: The cost of a new name, also of any number of them when phases only trade names or move up a number, and of a phase that comes back after a config without it.
_RENAMED = 1.0


class _Edit:
    """The step from the configs that ran to an edited one.

    A config says what its phases draw, not which phase became which, and most edits can be read in more than one way: a phase was narrowed and its neighbour dropped, or the phase was dropped and its neighbour took its name. The reading with the fewest edits is taken (:meth:`_cheapest`).
    """

    def __init__(
        self,
        configs: Sequence[Mapping[str, _Past]],
        drawing: Mapping[str, JsonObject],
        ran: Collection[_Place],
        was: Mapping[str, list[_Place]],
    ) -> None:
        """Compare the phases of both sides.

        :param Sequence[Mapping[str, _Past]] configs: The configs that ran, oldest first.
        :param Mapping[str, JsonObject] drawing: What each phase of the edited one draws.
        :param Collection[_Place] ran: The phases that have trials.
        :param Mapping[str, list[_Place]] was: The former phases of each phase as far as they are known.
        """
        self.configs = configs
        self.drawing = drawing
        self.lines = {name: _line(configs, formers) for name, formers in was.items()}
        every = [past for config in reversed(configs) for past in config.values()]
        self.boxes = {name: _box(drawing, name) for name in drawing}
        self.old_boxes = {
            (at, name): _box({each: past.drew for each, past in config.items()}, name)
            for at, config in enumerate(configs)
            for name in config
        }
        self.like = {
            (past.place, name): self._likeness(past, name)
            for past in every
            for name in drawing
            if self._can_be(past, name)
        }
        #: The phases of the last config that the edit left alone. Each is itself, and no other phase is.
        self.kept = {
            name: past
            for name, past in (configs[-1].items() if configs else ())
            if name in drawing and self._same(past, name)
        }
        #: The phases that have trials, the latest first.
        self.ran = [past for past in every if not past.line.isdisjoint(ran)]
        continued = {place for past in every for place in past.line if place != past.place}
        #: The phases of the last config, and those with trials that left before it.
        self.last = [
            past
            for past in every
            if self._in_last_config(past) or (past in self.ran and past.place not in continued)
        ]

    def _in_last_config(self, past: _Past) -> bool:
        """Say whether a phase was in the last config that ran.

        :param _Past past: The phase.
        :return bool: Whether it was.
        """
        return past.place[0] == len(self.configs) - 1

    def _can_be(self, past: _Past, name: str) -> bool:
        """Say whether a phase of the edited config can be an earlier one: both search a common key, or none, and they fix no key to different values, their parents included.

        :param _Past past: The earlier phase.
        :param str name: The name in the edited one.
        :return bool: Whether it can.
        """
        had = json_object(past.drew["search_space"]).keys()
        has = json_object(self.drawing[name]["search_space"]).keys()
        return (not had.isdisjoint(has) or had == has) and self._agrees(past, name)

    def _agrees(self, past: _Past, name: str) -> bool:
        """Say whether a phase and an earlier one, with their parents, fix no key to different values.

        :param _Past past: The earlier phase.
        :param str name: The name of the phase.
        :return bool: Whether they do not.
        """
        old, new = self.old_boxes[past.place], self.boxes[name]
        return all(
            _share(old[key], new[key])
            for key in old.keys() & new.keys()
            if isinstance(old[key], _Fixed) and isinstance(new[key], _Fixed)
        )

    def _likeness(self, past: _Past, name: str) -> _Likeness:
        """Compare an earlier phase with one of the edited config.

        :param _Past past: The earlier phase.
        :param str name: The other's name.
        :return _Likeness: How they differ.
        """
        drew, at = self.drawing[name], past.place[0]
        parents_had, parents_has = _names(past.drew["inherits"]), _names(drew["inherits"])
        old, new = self.old_boxes[past.place], self.boxes[name]
        spaces = [json_object(each["search_space"]) for each in (past.drew, drew)]
        fixed = [json_object(each["fixed_overrides"]) for each in (past.drew, drew)]
        searched = spaces[0].keys() | spaces[1].keys()
        return _Likeness(
            parents=len(parents_had) != len(parents_has)
            or any(
                (at, one) not in self.lines[other]
                for one, other in zip(parents_had, parents_has, strict=True)
            ),
            fixed=past.drew["repeats"] != drew["repeats"]
            or any(key not in new for key in fixed[0])
            or any(key not in old for key in fixed[1]),
            lacks=_lacks(old, new, searched),
            adds=_lacks(new, old, searched),
            space=spaces[0] != spaces[1],
            sampler=past.drew["sampler"] != drew["sampler"],
        )

    def _continues(self, past: _Past, name: str) -> bool:
        """Say whether an edit can lead from an earlier phase to one of the edited config. One that left the config before the last one comes back by its name or its search.

        :param _Past past: The earlier phase.
        :param str name: The name in the edited config.
        :return bool: Whether it can.
        """
        mine = self.kept.get(name)
        if mine or self.kept.get(past.place[1]) is past:
            return past is mine
        like = self.like.get((past.place, name))
        return like is not None and (
            self._in_last_config(past) or past.place[1] == name or like.same_search
        )

    def _cost(self, past: _Past, name: str, *, moved: bool) -> float:
        """Count the edits that made an earlier phase the one of a name.

        :param _Past past: The earlier phase.
        :param str name: The name in the edited config.
        :param bool moved: Whether phases traded names or moved up a number, so that no name costs anything here.
        :return float: The cost.
        """
        known = moved or any(name == each for _, each in past.line)
        return self.like[past.place, name].cost + _RENAMED * (
            (not known) + (not self._in_last_config(past))
        )

    def _cheapest(self, fixed: tuple[_Past, str] | None = None) -> tuple[float, dict[str, _Past]]:
        """Read the edit in the way that needs the fewest changes.

        :param tuple[_Past, str] | None fixed: An earlier phase and the name it has now, which the reading must contain, defaults to None.
        :return tuple[float, dict[str, _Past]]: What it costs, and the earlier phase that each name was, without the names of new phases.
        """
        added = len(self.drawing.keys() - (self.configs[-1].keys() if self.configs else ()))
        readings = []
        for moved in (False, True):
            costs = {
                (past.place, name): self._cost(past, name, moved=moved)
                for past in self.last
                for name in self.drawing
                if self._continues(past, name)
                and (fixed is None or (past is fixed[0]) == (name == fixed[1]))
            }
            pairs = _assign([*self.drawing], costs)
            new = len(self.drawing) - len(pairs)
            total = sum(costs[place, name] for place, name in pairs.items()) + _NEW * new
            if moved:
                # Each new phase brings a name of its own.
                total += _RENAMED * (1 + max(added - new, 0))
            readings.append((round(total, 6), pairs))
        total, pairs = min(readings, key=lambda reading: reading[0])
        return total, {name: self.configs[at][old] for (at, old), name in pairs.items()}

    def match(self) -> dict[str, list[_Place]]:
        """Find the earlier phases that each phase goes on from.

        - Each phase is the one that the cheapest reading makes it, and where that leaves a doubt another one as well (:meth:`_goes_on_too`).
        - It takes over an earlier search that was split or merged into it (:meth:`_takes_over`).
        - One that has no former phase yet is the last one with its name if no other phase is that and one of the two fixes a value that the other searches.

        :return dict[str, list[_Place]]: The earlier phases by phase name.
        """
        total, reading = self._cheapest()
        formers = {
            name: [
                *([reading[name]] if name in reading else []),
                *(past for past in self.last if self._goes_on_too(past, name, reading, total)),
            ]
            for name in self.drawing
        }
        lines = {
            name: frozenset[_Place]().union(*(past.line for past in found))
            for name, found in formers.items()
        }
        for name, found in formers.items():
            taken = lines[name]
            for past in self.ran:
                if past.place not in taken and self._takes_over(past, name, reading, lines):
                    found.append(past)
                    taken |= past.line
        for name, found in formers.items():
            if not found:
                held = [*chain(*formers.values())]
                named = [past for past in self.last if past.place[1] == name]
                found += [
                    past for past in named[:1] if past not in held and self._settles(past, name)
                ]
        return {name: [past.place for past in found] for name, found in formers.items()}

    def _goes_on_too(
        self, past: _Past, name: str, reading: Mapping[str, _Past], total: float
    ) -> bool:
        """Say whether a phase goes on from another earlier one than the cheapest reading makes it.

        It does where another reading that says so is less than a new name dearer: from the one of its name, from one that became no phase, and as a new phase from one with its search under another sampler.

        :param _Past past: The other one.
        :param str name: The name of the phase.
        :param Mapping[str, _Past] reading: The cheapest reading.
        :param float total: What it costs.
        :return bool: Whether it does.
        """
        best = reading.get(name)
        if past is best or past not in self.ran or not self._continues(past, name):
            return False
        like = self.like[past.place, name]
        heir = next((each for each, old in reading.items() if old is past), None)
        return (
            self._meets(past, name)
            and not (like.parents or like.fixed)
            and (
                heir is None
                or past.place[1] == name
                or (best is None and like.same_search and not self.like[past.place, heir].exact)
            )
            and self._cheapest((past, name))[0] - total < _RENAMED
        )

    def _takes_over(
        self,
        past: _Past,
        name: str,
        reading: Mapping[str, _Past],
        lines: Mapping[str, frozenset[_Place]],
    ) -> bool:
        """Say whether an edited or added phase takes over an earlier search that it is not the cheapest reading of, so that no result is lost when a search is split, merged or put back.

        - It takes over the very search it runs, and the last one of its name if the reading makes it no other phase of the last config, unless another phase runs exactly that and inherits the same.
        - It takes over any other if the two share a part that neither the phase before the edit nor another phase that goes on from that search draws.

        :param _Past past: The phase that ran the search.
        :param str name: The name of the phase.
        :param Mapping[str, _Past] reading: The cheapest reading.
        :param Mapping[str, frozenset[_Place]] lines: The lines of all phases from that reading.
        :return bool: Whether it does.
        """
        like, best = self.like.get((past.place, name)), reading.get(name)
        kept = best and self._in_last_config(best) and self._same(best, name)
        if like is None or not self._meets(past, name) or kept:
            return False
        heirs = [
            heir
            for heir, line in lines.items()
            if heir != name and past.place in line and self._meets(past, heir)
        ]
        named = [config[name] for config in self.configs if name in config]
        back = past in named[-1:] and not (best and self._in_last_config(best))
        old, new = self.old_boxes[past.place], self.boxes[name]
        if like.exact or back:
            return not any(
                (past.place, heir) in self.like
                and self.like[past.place, heir].exact
                and _covers(self.boxes[heir], old, new)
                for heir in heirs
            )
        others = [self.boxes[heir] for heir in heirs]
        # Which of two phases of the last config a new name was is a guess, which must not cost a result.
        known = best and (
            best.place[1] == name or (self._in_last_config(best) and not self._in_last_config(past))
        )
        if best and known:
            others.append(self.old_boxes[best.place])
        return not any(_covers(other, old, new) for other in others)

    def _same(self, past: _Past, name: str) -> bool:
        """Say whether a phase trains what an earlier one did, so that at most its name was edited.

        :param _Past past: The earlier phase.
        :param str name: The name of the phase.
        :return bool: Whether it does.
        """
        like = self.like.get((past.place, name))
        return like is not None and like.exact and self.old_boxes[past.place] == self.boxes[name]

    def _meets(self, past: _Past, name: str) -> bool:
        """Say whether a phase and an earlier one can train the same input.

        :param _Past past: The earlier phase.
        :param str name: The name of the phase.
        :return bool: Whether they can.
        """
        old, new = self.old_boxes[past.place], self.boxes[name]
        return all(_share(old[key], new[key]) for key in old.keys() & new.keys())

    def _settles(self, past: _Past, name: str) -> bool:
        """Say whether a phase and an earlier one can share a trial although they search other keys, as one of them fixes a value that the other searches.

        :param _Past past: The earlier phase.
        :param str name: The name of the phase.
        :return bool: Whether they can.
        """
        old, new = self.old_boxes[past.place], self.boxes[name]
        return self._agrees(past, name) and any(
            isinstance(old[key], _Fixed) != isinstance(new[key], _Fixed)
            and _share(old[key], new[key])
            for key in old.keys() & new.keys()
        )


def _assign(names: Sequence[str], costs: Mapping[tuple[_Place, str], float]) -> dict[_Place, str]:
    """Pair names with places at the least cost in total, where a name without a place costs :data:`_NEW`.

    :param Sequence[str] names: The names.
    :param Mapping[tuple[_Place, str], float] costs: The cost of each pair that is possible.
    :return dict[_Place, str]: The names by place.
    """
    holders: dict[_Place, str] = {}
    for new in names:
        # Each name that has to look for a place if this one is added: what that costs so far, and the places that change hands for it.
        looking: dict[str, tuple[float, dict[_Place, str]]] = {new: (0.0, {})}
        found = True
        while found:
            found = False
            for place, holder in holders.items():
                for name, (spent, moves) in [*looking.items()]:
                    if name != holder and (place, name) in costs:
                        less = spent + costs[place, name] - costs[place, holder]
                        if holder not in looking or less < looking[holder][0] - 1e-9:
                            looking[holder] = (less, {**moves, place: name})
                            found = True
        ends = [(spent + _NEW, moves) for spent, moves in looking.values()] + [
            (spent + costs[place, name], {**moves, place: name})
            for name, (spent, moves) in looking.items()
            for place in dict.fromkeys(place for place, _ in costs)
            if place not in holders and (place, name) in costs
        ]
        holders.update(min(ends, key=lambda end: end[0])[1])
    return holders


class _Fixed(CategoricalParam):
    """A fixed value, as a search with one choice."""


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
    box |= {
        key: _Fixed.model_construct(type="categorical", choices=[value])
        for key, value in json_object(drew["fixed_overrides"]).items()
    }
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


def _share(one: SearchParam, two: SearchParam) -> bool:
    """Say whether two parameters both draw some value.

    :param SearchParam one: A parameter.
    :param SearchParam two: The other one.
    :return bool: Whether they do.
    """
    return bool(_common(one, two))


def _covers_axis(axis: SearchParam, one: SearchParam, two: SearchParam) -> bool:
    """Prove that an axis draws the shared values of two searches.

    :param SearchParam axis: The axis that might cover the shared values.
    :param SearchParam one: One of the other two axes.
    :param SearchParam two: The second axis.
    :return bool: Whether the bounds and spacing prove coverage.
    """
    common = _common(one, two)
    if not all(space_draws(axis, value) for value in common):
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
    box: Mapping[str, SearchParam], one: Mapping[str, SearchParam], two: Mapping[str, SearchParam]
) -> bool:
    """Say whether a phase can train all that two others both can.

    A key that a phase does not set has the trainer config's value, which is taken for one that the others can train.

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


def _lacks(
    box: Mapping[str, SearchParam], other: Mapping[str, SearchParam], keys: Collection[str]
) -> float:
    """Measure the part of a search that another phase does not draw, from 0 for none of it to 1 for all.

    :param Mapping[str, SearchParam] box: What the phase can train (:func:`_box`).
    :param Mapping[str, SearchParam] other: What the other one can.
    :param Collection[str] keys: The keys that either searches.
    :return float: The part.
    """
    held = 1.0
    for key in keys & box.keys():
        one, two = box[key], other.get(key)
        if two is None:
            return 1.0
        kept: float
        size: float
        if isinstance(one, CategoricalParam):
            size = len(one.choices)
            kept = sum(_holds(two, value) for value in one.choices)
        elif isinstance(two, CategoricalParam):
            size, kept = 1.0, float(one.low == one.high and _share(one, two))
        else:
            scale = math.log if one.log and two.log else float
            size = scale(one.high) - scale(one.low)
            kept = min(scale(one.high), scale(two.high)) - max(scale(one.low), scale(two.low))
        held *= max(kept, 0.0) / size if size else float(_share(one, two))
    return 1 - held
