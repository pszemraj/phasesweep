"""The one rule for "this was already trained": a key of what a trial's trainer received, and the pool of an experiment's attempts under it.

A phase that draws a configuration some attempt of the experiment trained uses that attempt's result, whichever phase launched it. :func:`trained_input` keys what a trainer received from a study's identity payload and a trial's params, so a value counts the same whether the config sets, fixes, inherits, searches or repeats it. :func:`training_pool` keys every attempt in the ledger, and :func:`drawn_params` finds the params under which a phase draws one.

The key holds everything PhaseSweep controls that can change a training and nothing that only names, orders, bounds or reads trials. The tracked environment is not in it: which variables count changes with ``execution.passthrough_env``, so it is compared per attempt (:func:`phasesweep.engine.launch_environment.same_cohort`). The code revision is not in it either, since a commit that leaves the trainer alone changes it too; ``provenance`` is, which is where a config says that the code changed.
"""

from __future__ import annotations

import json
import re
import string
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import NamedTuple

import optuna

from phasesweep.config.composition import inherited_baselines, trainer_default_keys
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    SearchParam,
    inheritance_cell,
    sampler_search_space,
    space_contains,
)
from phasesweep.engine.fingerprints import (
    _identity_payload,
    _inherited_override_payload,
    _named_identity,
    _recorded_trainer_directory,
    _trainer_directory_identity,
    moved_trainer_directory,
    spelled_today,
    study_recorded_root,
)
from phasesweep.engine.launch_environment import _trainer_finished
from phasesweep.engine.lineage import studies_of_others
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import ASSUMED_ATTR, Winner, _recorded_identity
from phasesweep.engine.trial_dirs import ProducingAttempt, producing_attempts
from phasesweep.runtime.commands import compose_trainer_input, flatten_trainer_config
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    canonical_json_sha256,
    json_object,
    json_path,
    json_value,
    strict_json_loads,
)
from phasesweep.runtime.terminal import INPUT_DIGITS

#: The shell variables that carry what ``{phase}`` and ``{trial_id}`` do.
_IDENTITY_VARIABLE = re.compile(r"\bPHASESWEEP_(?:PHASE|TRIAL_ID)\b")
_PHASE_NAME = "__phasesweep_phase__"
_TRIAL_NUMBER = "__phasesweep_trial_id__"
#: What each trial's own values in the base config compare as: they say where it writes. An
#: override that spells one of the placeholders reaches the trainer as that text, so it compares
#: as another input.
_PER_TRIAL_STAND_INS = {
    "{phase}": _PHASE_NAME,
    "{trial_id}": _TRIAL_NUMBER,
    "{trial_dir}": "__phasesweep_trial_dir__",
    "{run_name}": "__phasesweep_run_name__",
}


class TrainedInput(NamedTuple):
    """What one trial's trainer received."""

    #: Equal for two trials exactly when training both is training one input twice.
    key: str
    #: The part of the key beside :attr:`values`: how the trainer is started and on what.
    setup: str
    #: The whole trainer config with the trial's overrides applied: nested as a config file holds
    #: it, or by dotted key for a command line.
    values: JsonObject
    #: For an input that names its phase or trial number, the key it would have without either.
    unnamed: str | None


def trained_input(payload: JsonObject, params: JsonObject) -> TrainedInput | None:
    """Key the input a trial's trainer received.

    An input that carries the phase name or the trial number can be chosen by them, so the phase's name joins its key and only that phase's draws share it. A trainer script that reads either variable itself is not seen.

    :param JsonObject payload: The identity payload of the trial's study (:func:`phasesweep.engine.fingerprints._identity_payload`).
    :param JsonObject params: The trial's sampled values, its repeat value included.
    :return TrainedInput | None: The input, or ``None`` when these values cannot be composed.
    """
    phase = json_object(payload["phase"])
    name, command = str(phase["name"]), str(payload["trial_command"])
    fmt = str(payload["override_format"])
    to_command_line = fmt in ("argparse", "hydra")
    try:
        composed = compose_trainer_input(
            json_object(payload["trainer_config"]),
            {
                **json_object(payload["inherited_effective_overrides"]),
                **json_object(phase["fixed_overrides"]),
                **params,
            },
            # Both files hold the same values, and only JSON reads back as it was written.
            fmt if to_command_line else "json_file",
            substitutions=_PER_TRIAL_STAND_INS,
        )
        values = json_object(strict_json_loads(composed) if isinstance(composed, str) else composed)
        if to_command_line:
            values = flatten_trainer_config(values)
    except ValueError:
        return None
    wire = json.dumps(values)
    owned = (
        _command_names_its_trial(command)
        or _TRIAL_NUMBER in wire
        or _PHASE_NAME in wire
        or _IDENTITY_VARIABLE.search(wire) is not None
    )
    started: JsonObject = {
        "trial_command": command,
        "override_format": fmt,
        "execution": payload["execution"],
        "provenance": payload["provenance"],
        # A trainer spread over two GPUs trains differently from one on a single leased GPU.
        "devices": [phase["gpu_policy"], phase.get("whole_node_device_count")],
    }
    shared = canonical_json_sha256(started)
    setup = canonical_json_sha256({**started, "phase": name}) if owned else shared
    key, unnamed = (canonical_json_sha256([each, _comparable(values)]) for each in (setup, shared))
    return TrainedInput(key, setup, values, unnamed if owned else None)


def _command_names_its_trial(command: str) -> bool:
    """Say whether a trial command can choose its training by the phase or the trial number.

    :param str command: The ``trial_command`` template.
    :return bool: Whether it holds either placeholder or the variable that carries one.
    """
    placeholders = {name for _, name, _, _ in string.Formatter().parse(command)}
    return (
        not placeholders.isdisjoint({"phase", "trial_id"})
        or _IDENTITY_VARIABLE.search(command) is not None
    )


def _comparable(value: JsonValue) -> JsonValue:
    """Spell a trainer value so that values no trainer tells apart are equal.

    A float reached by arithmetic misses its decimal spelling by a rounding error. Every zero is one value, as in ``weight_decay: 0`` beside a searched ``0.0``. Other equal numbers of two types stay apart, because libraries read ``1`` as a count and ``1.0`` as a fraction.

    :param JsonValue value: A value, or a mapping or list of them.
    :return JsonValue: Its comparable spelling.
    """
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    if value == 0:
        return 0
    return float(f"{value:.{INPUT_DIGITS}g}") if isinstance(value, float) else value


def drawn_params(
    payload: JsonObject, phase: Phase, trained: TrainedInput, *, unnamed: bool = False
) -> JsonObject | None:
    """Find the params under which a phase draws what an attempt trained.

    The searched and repeat values are read out of the attempt's input, so no search space is enumerated and an endless range matches like a list.

    :param JsonObject payload: The phase's current identity payload.
    :param Phase phase: The phase.
    :param TrainedInput trained: What the attempt's trainer received.
    :param bool unnamed: Match an input that names its phase or trial number by the rest of it, defaults to False.
    :return JsonObject | None: The params as the phase's sampler spells them, or ``None`` when no draw of the phase trains this input.
    """
    params = _read_draw(payload, phase, trained, ())
    own = None if params is None else trained_input(payload, params)
    if own is None:
        return None
    same = own.unnamed == trained.unnamed if unnamed else own.key == trained.key
    return params if same else None


def may_draw(
    payload: JsonObject, phase: Phase, trained: TrainedInput, marks: Mapping[str, SearchParam]
) -> JsonObject | None:
    """Find what a phase would draw to train an attempt's input, if values yet to be selected turn out right.

    :param JsonObject payload: The phase's identity payload, a mark in place of each inherited value that no phase has selected yet.
    :param Phase phase: The phase.
    :param TrainedInput trained: What the attempt's trainer received or will receive, under the same marks.
    :param Mapping[str, SearchParam] marks: The searched parameter each mark stands for a value of.
    :return JsonObject | None: The params, a mark for each that depends on a selection, or ``None`` when no selection makes the two one input.
    """
    params = _read_draw(payload, phase, trained, marks)
    own = None if params is None else trained_input(payload, params)
    return params if own is not None and may_be_one(own, trained, marks) else None


def may_be_one(one: TrainedInput, other: TrainedInput, marks: Mapping[str, SearchParam]) -> bool:
    """Say whether two inputs are one if the values yet to be selected turn out right.

    :param TrainedInput one: An input.
    :param TrainedInput other: The other.
    :param Mapping[str, SearchParam] marks: The searched parameter each mark in them stands for a value of.
    :return bool: Whether some selection makes them equal.
    """
    mine, theirs = (flatten_trainer_config(each.values) for each in (one, other))
    if one.setup != other.setup or mine.keys() != theirs.keys():
        return False

    def selectable(value: JsonValue, other: JsonValue) -> bool:
        """Say whether a value is a mark whose parameter can turn out as the other value."""
        if not isinstance(value, str) or value not in marks:
            return False
        return (isinstance(other, str) and other in marks) or (
            _as_drawn(marks[value], other) is not None
        )

    return all(
        selectable(mine[key], theirs[key])
        or selectable(theirs[key], mine[key])
        or _same_value(mine[key], theirs[key])
        for key in mine
    )


def _same_value(one: JsonValue, other: JsonValue) -> bool:
    """Say whether no trainer tells two values apart (:func:`_comparable`).

    :param JsonValue one: A value.
    :param JsonValue other: The other.
    :return bool: Whether they are one.
    """
    return canonical_json_sha256(_comparable(one)) == canonical_json_sha256(_comparable(other))


def _read_draw(
    payload: JsonObject, phase: Phase, trained: TrainedInput, marks: Collection[str]
) -> JsonObject | None:
    """Read a phase's searched and repeat values out of an attempt's input.

    :param JsonObject payload: The phase's identity payload, which names the override format.
    :param Phase phase: The phase.
    :param TrainedInput trained: What the attempt's trainer received.
    :param Collection[str] marks: Marks that stand for values yet to be selected, kept as they are.
    :return JsonObject | None: The values as the phase's sampler spells them, or ``None`` when one is missing or outside its search space.
    """
    params: JsonObject = {}
    by_dotted_key = payload["override_format"] in ("argparse", "hydra")
    for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
        try:
            value = json_value(
                json_path(trained.values, *([key] if by_dotted_key else key.split(".")))
            )
        except (KeyError, TypeError):
            return None
        if isinstance(value, str) and value in marks:
            params[key] = value
        elif (drawn := _as_drawn(param, value)) is not None:
            params[key] = drawn[0]
        else:
            return None
    return params


def _as_drawn(param: SearchParam, value: JsonValue) -> tuple[JsonValue] | None:
    """Return a trained value as a search parameter spells it.

    :param SearchParam param: The searched parameter, or the repeat axis.
    :param JsonValue value: The value a trainer received at its key.
    :return tuple[JsonValue] | None: The drawn value alone, since a choice can be null, or ``None`` when the parameter does not hold it.
    """
    if isinstance(param, CategoricalParam):
        wanted = canonical_json_sha256(_comparable(value))
        return next(
            (
                (choice,)
                for choice in param.choices
                if canonical_json_sha256(_comparable(choice)) == wanted
            ),
            None,
        )
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not space_contains(param, value):
        return None
    if isinstance(param, FloatParam):
        point = param.inherited_point(float(value))
        return None if point is None else (point,)
    return (int(value),)


class ExperimentAttempt(NamedTuple):
    """An attempt of the experiment and what its trainer received."""

    owner: ProducingAttempt
    #: The phase name that launched it, in the config or not.
    phase: str
    trained: TrainedInput
    #: Whether another phase of the config has that name now.
    renamed: bool = False

    def ran_as(self, phase: Phase) -> bool:
        """Say whether a phase of the config launched it, under the name it has now.

        :param Phase phase: The phase.
        :return bool: Whether it did.
        """
        return self.phase == phase.name and not self.renamed

    @property
    def planned(self) -> bool:
        """Say whether its result is assumed."""
        return ASSUMED_ATTR in self.owner.trial.user_attrs

    @property
    def finished(self) -> bool:
        """Say whether the attempt holds a finished trainer's result, which any phase can read."""
        return _trainer_finished(self.owner.trial)


class TrainingPool(NamedTuple):
    """What an experiment trained so far, whichever phase launched it."""

    #: Every settled attempt, oldest first.
    attempts: Sequence[ExperimentAttempt] = ()
    #: Every study of every phase name, whose rows hold the attempts' results.
    studies: Sequence[optuna.Study] = ()


def training_pool(experiment: Experiment, studies: Sequence[optuna.Study]) -> TrainingPool:
    """Key every settled attempt of the experiment, each from the study that launched it.

    :param Experiment experiment: The current config, whose layout names a moved trainer directory.
    :param Sequence[optuna.Study] studies: Every study of every phase name in the ledger.
    :return TrainingPool: The attempts and the studies.
    """
    payloads = {study.study_name: _payload_today(experiment, study) for study in studies}
    others = studies_of_others(experiment, studies)
    attempts = []
    for owner in producing_attempts(studies, root=_experiment_dir(experiment)).values():
        payload = payloads[owner.study.study_name]
        if payload is None or not owner.trial.state.is_finished():
            continue
        trained = trained_input(payload, json_object(owner.trial.params))
        if trained is not None:
            renamed = owner.study.study_name in others
            attempts.append(ExperimentAttempt(owner, owner.phase, trained, renamed))
    return TrainingPool(
        sorted(attempts, key=lambda attempt: _launched_at(attempt.owner.trial)), studies
    )


class ParentLayer(NamedTuple):
    """What a phase inherits as far as that is settled before the run launches anything."""

    #: The parent values by key, a mark in place of each that a parent has yet to select.
    values: JsonObject
    #: The searched parameter each of those marks stands for a value of; empty once every parent stands on its winner.
    marks: Mapping[str, SearchParam] = MappingProxyType({})
    #: The searched values, by key, of each trial that a parent yet to select measured outside the bounds. A measured draw never trains again, so none of them can win.
    ruled_out: Sequence[JsonObject] = ()

    def supposing(self, ran: JsonObject) -> JsonObject:
        """Suppose that each open value turns out as the one an earlier study ran under.

        :param JsonObject ran: The parent values that study recorded.
        :return JsonObject: The parent values by key, without an open one the study did not inherit.
        """
        settled = {
            key: value
            for key, value in self.values.items()
            if not (isinstance(value, str) and value in self.marks)
        }
        return settled | {
            key: ran[key] for key in self.values.keys() - settled.keys() if key in ran
        }

    def rules_out(self, trained: TrainedInput) -> bool:
        """Say whether an input needs a selection that can no longer be made.

        :param TrainedInput trained: What a trial's trainer received.
        :return bool: Whether it needs one of :attr:`ruled_out`.
        """
        values = flatten_trainer_config(trained.values)
        needed = {
            mark: values[key]
            for key, mark in self.values.items()
            if isinstance(mark, str) and mark in self.marks and key in values
        }
        return any(
            each.keys() <= needed.keys()
            and all(_same_value(needed[mark], value) for mark, value in each.items())
            for each in self.ruled_out
        )


#: What a phase without a parent inherits.
NO_PARENT = ParentLayer({})


def redrawn_params(
    experiment: Experiment,
    study: optuna.Study,
    payload: JsonObject,
    phase: Phase,
    layer: ParentLayer = NO_PARENT,
) -> dict[int, JsonObject]:
    """Find the params under which a phase draws again what the trials of a study trained.

    :param Experiment experiment: The current config.
    :param optuna.Study study: One of the phase's studies.
    :param JsonObject payload: The phase's current identity payload.
    :param Phase phase: The phase.
    :param ParentLayer layer: What the phase inherits, if ``payload`` holds marks, so that a trial counts while some selection makes the phase draw it, defaults to no open value.
    :return dict[int, JsonObject]: The params by trial number, without the trials it no longer draws.
    """
    source = _payload_today(experiment, study)
    if source is None:
        return {}
    searched = json_object(json_object(source["phase"])["search_space"]).keys()
    found = {}
    for trial in study.get_trials(deepcopy=False):
        # A trial stopped before it drew its values trained nothing.
        if searched <= trial.params.keys():
            trained = trained_input(source, json_object(trial.params))
            if trained is None:
                continue
            params = (
                may_draw(payload, phase, trained, layer.marks)
                if layer.marks
                else drawn_params(payload, phase, trained)
            )
            if params is not None and not layer.rules_out(trained):
                found[trial.number] = params
    return found


class MeasuredStart(NamedTuple):
    """The configuration an inheriting phase starts from, which a parent's winner trained."""

    #: The phase whose winner trained it.
    parent: str
    #: The searched keys' values there.
    baselines: JsonObject
    #: The searched keys no config layer sets, which ran at the trainer's own defaults.
    defaults: list[str]


def measured_start(
    experiment: Experiment, phase: Phase, inherited: Mapping[str, Winner]
) -> MeasuredStart | None:
    """Find the parent whose winner trained, repeat for repeat, the configuration a phase starts from.

    A gate the parent does not have could reject its winner, and another ``reduce`` scores it differently, so such a parent measured nothing the phase can compare with.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param Mapping[str, Winner] inherited: The parents' winners or stand-ins, by phase name.
    :return MeasuredStart | None: The first such parent in ``inherits`` order, if any.
    """

    def trained(source: Phase, layer: JsonObject, params: JsonObject) -> set[str | None]:
        """Key what each repeat member of one configuration of a phase trains."""
        payload = _identity_payload(experiment, source, layer)
        members: list[JsonObject] = (
            [{}]
            if source.repeats is None
            else [{source.repeats.key: value} for value in source.repeats.values]
        )
        inputs = [trained_input(payload, {**params, **member}) for member in members]
        return {None if each is None else each.key for each in inputs}

    layer = _inherited_override_payload(phase, inherited)
    baselines = inherited_baselines(experiment, phase, layer)
    defaults = trainer_default_keys(experiment, phase, layer)
    if not phase.search_space or len(baselines) + len(defaults) < len(phase.search_space):
        return None
    wanted = trained(phase, layer, baselines)
    reduction = phase.repeats and phase.repeats.reduce
    for name in phase.inherits:
        source = experiment.phase(name)
        if (
            all(gate in source.gates for gate in phase.gates)
            and (source.repeats and source.repeats.reduce) == reduction
            and None not in wanted
            and trained(source, {}, dict(inherited[name].effective_overrides)) == wanted
        ):
            return MeasuredStart(name, inheritance_cell(phase.search_space, baselines), defaults)
    return None


def _launched_at(trial: optuna.trial.FrozenTrial) -> tuple[datetime, int]:
    """Order trials of several studies by the time they were launched.

    :param optuna.trial.FrozenTrial trial: A trial.
    :return tuple[datetime, int]: Its start, then its number.
    """
    return trial.datetime_start or datetime.min, trial.number


def _payload_today(experiment: Experiment, study: optuna.Study) -> JsonObject | None:
    """Return the identity payload a study records, with its trainer directory named as today's config names it.

    A moved or renamed directory accounts for nothing a trial measured.

    :param Experiment experiment: The current config.
    :param optuna.Study study: A study of any phase.
    :return JsonObject | None: The payload, or ``None`` for a study without an identity.
    """
    identity = _recorded_identity(study)
    if identity is None:
        return None
    identity, root = spelled_today(identity, experiment, study_recorded_root(study))
    if moved_trainer_directory(experiment, _recorded_trainer_directory(identity), root) is not None:
        identity = _named_identity(identity, _trainer_directory_identity(experiment))
    return identity["payload"]
