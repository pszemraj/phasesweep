"""How a phase composes trainer overrides from its parents' exports (values or origins, by parent name) and its own keys, for config validation and the engine alike."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from phasesweep.config.search import draw_spelling
from phasesweep.runtime.commands import flatten_trainer_config, trial_substitutions
from phasesweep.runtime.json import JsonObject, JsonValue, json_path

if TYPE_CHECKING:
    from phasesweep.config.models import Experiment, Phase

V = TypeVar("V")


def override_keys(phase: Phase) -> Iterator[tuple[str, str]]:
    """Yield each trainer key the phase sets, which shadows any parent's value, with its field.

    :param Phase phase: The phase.
    :return Iterator[tuple[str, str]]: ``(field, key)`` pairs for ``fixed_overrides``, ``search_space`` and ``repeats.key``.
    """
    yield from (("fixed_overrides", key) for key in phase.fixed_overrides)
    yield from (("search_space", key) for key in phase.search_space)
    if phase.repeats is not None:
        yield "repeats.key", phase.repeats.key


def local_keys(phase: Phase) -> set[str]:
    """Return the trainer keys a phase sets itself, which no parent's value reaches.

    :param Phase phase: The phase.
    :return set[str]: Its fixed, searched and repeat keys.
    """
    return {key for _field, key in override_keys(phase)}


def parent_layer(phase: Phase, exports: Mapping[str, Mapping[str, V]]) -> dict[str, V]:
    """Return each exported key's value from the last parent in ``inherits`` that exports it.

    :param Phase phase: The phase whose inheritance order applies.
    :param Mapping[str, Mapping[str, V]] exports: Each parent's exported values, by parent name.
    :return dict[str, V]: Parent values by key, including keys the phase shadows.
    """
    return {key: value for parent in phase.inherits for key, value in exports[parent].items()}


def replaced_keys(phase: Phase, layer: Mapping[str, object]) -> set[str]:
    """Return the trainer keys every trial of a phase overrides, whose ``trainer_config`` values none of its trials receive.

    :param Phase phase: The phase.
    :param Mapping[str, object] layer: The parent layer, or only the parent values that reach the trainer.
    :return set[str]: Its own keys and every key its parents export.
    """
    return local_keys(phase) | layer.keys()


def replaced_keys_by_phase(phases: Sequence[Phase]) -> list[set[str]]:
    """Return the trainer keys each phase of a plan overrides in every trial, from the config alone.

    :param Sequence[Phase] phases: A plan or a prefix of one, parents before children.
    :return list[set[str]]: The keys each phase sets or inherits, in plan order.
    """
    exports: dict[str, dict[str, None]] = {}
    replaced: list[set[str]] = []
    for phase in phases:
        layer = parent_layer(phase, exports)
        exports[phase.name] = winner_overrides(
            phase, layer, dict.fromkeys(phase.fixed_overrides), dict.fromkeys(phase.search_space)
        )
        replaced.append(replaced_keys(phase, layer))
    return replaced


def plan_replaced_keys(phases: Sequence[Phase]) -> set[str]:
    """Return the trainer keys every phase of a plan overrides in every trial, from the config alone.

    :param Sequence[Phase] phases: A plan or a prefix of one, parents before children.
    :return set[str]: The keys each phase sets or inherits; empty for an empty plan.
    """
    replaced = replaced_keys_by_phase(phases)
    return set.intersection(*replaced) if replaced else set()


def without_replaced(trainer_config: Mapping[str, JsonValue], keys: Iterable[str]) -> JsonObject:
    """Return the trainer base without the values an override replaces whole.

    An override walks its dotted key through nested mappings, creating any that are missing, and
    replaces the value at its end (:func:`phasesweep.runtime.commands.compose_trainer_input`), so
    neither that value nor a mapping on the way that held only it reaches the trainer. A key whose
    path runs through a value that is not a mapping is kept: such an override fails the trial.

    :param Mapping[str, JsonValue] trainer_config: The trainer base.
    :param Iterable[str] keys: Dotted trainer keys an override sets in every trial.
    :return JsonObject: A copy without those values.
    """
    stripped: JsonObject = deepcopy(dict(trainer_config))
    for key in keys:
        *parents, leaf = key.split(".")
        chain: list[tuple[JsonObject, str]] = []
        node = stripped
        for part in parents:
            child = node.get(part)
            if not isinstance(child, dict):
                break
            chain.append((node, part))
            node = child
        else:
            node.pop(leaf, None)
            for owner, part in reversed(chain):
                if owner[part]:
                    break
                del owner[part]
    return stripped


def effective_inherited(phase: Phase, layer: Mapping[str, V]) -> dict[str, V]:
    """Keep the parent values the phase's own keys do not shadow, which reach its trainer.

    :param Phase phase: The phase.
    :param Mapping[str, V] layer: The parent layer.
    :return dict[str, V]: The inherited values the trainer receives, by key.
    """
    shadowed = local_keys(phase)
    return {key: value for key, value in layer.items() if key not in shadowed}


def inherited_baselines(
    experiment: Experiment, phase: Phase, layer: Mapping[str, JsonValue]
) -> JsonObject:
    """Return stable values the trainer would receive if an inheriting phase did not search their keys.

    CLI formats flatten literal dotted trainer keys. File formats keep them separate from
    nested overrides. A trainer-config value expanded from a runtime placeholder has no
    shared fallback across phases. Only scalars can be searched. A zero takes the spelling of the child axis.

    :param Experiment experiment: Trainer base and wire format.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] layer: The parent layer.
    :return JsonObject: The parent layer's value, else the trainer base's, by searched key.
    """
    if not phase.inherits:
        return {}
    placeholders = trial_substitutions(Path(), 0, "", "")
    values: JsonObject = {}
    for key in phase.search_space:
        try:
            value = _configured_value(experiment, layer, key)
        except (KeyError, TypeError):
            continue
        if key not in layer and isinstance(value, str) and any(p in value for p in placeholders):
            continue
        if value is None or isinstance(value, str | bool | int | float):
            values[key] = draw_spelling(phase.search_space[key], value)
    return values


def trainer_default_keys(
    experiment: Experiment, phase: Phase, layer: Mapping[str, JsonValue]
) -> list[str]:
    """Name the searched keys no config layer sets, which the trainer runs at its own default when a phase does not search them.

    :param Experiment experiment: Trainer base and wire format.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] layer: The parent layer.
    :return list[str]: Those keys in ``search_space`` order; empty for a phase with no parent.
    """
    if not phase.inherits:
        return []
    unset: list[str] = []
    for key in phase.search_space:
        try:
            _configured_value(experiment, layer, key)
        except KeyError:
            unset.append(key)
        except TypeError:
            pass
    return unset


def _configured_value(experiment: Experiment, layer: Mapping[str, JsonValue], key: str) -> object:
    """Return the value the config gives a trainer key: the parent layer's, else the trainer base's.

    :param Experiment experiment: Trainer base and wire format.
    :param Mapping[str, JsonValue] layer: The parent layer.
    :param str key: A trainer key as a phase writes it.
    :raises KeyError: Neither sets the key.
    :raises TypeError: The key's path runs through a base value that is not a mapping.
    :return object: The configured value.
    """
    if key in layer:
        return layer[key]
    if experiment.override_format in ("argparse", "hydra"):
        return json_path(flatten_trainer_config(experiment.trainer_config), key)
    return json_path(experiment.trainer_config, *key.split("."))


def trial_overrides(phase: Phase, layer: Mapping[str, JsonValue], params: JsonObject) -> JsonObject:
    """Compose a trial's overrides: the parent layer, then fixed overrides, then sampled values.

    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] layer: The parent layer.
    :param JsonObject params: The trial's sampled values, its repeat value included.
    :return JsonObject: The overrides the trainer receives.
    """
    return {**layer, **phase.fixed_overrides, **params}


def winner_overrides(
    phase: Phase, layer: Mapping[str, V], fixed: Mapping[str, V], params: Mapping[str, V]
) -> dict[str, V]:
    """Compose what a winner exports: its trial's overrides without the repeat key, which differs between replicates.

    :param Phase phase: The phase.
    :param Mapping[str, V] layer: The parent layer.
    :param Mapping[str, V] fixed: A value for each ``fixed_overrides`` key: its own, or its origin.
    :param Mapping[str, V] params: The winner's values; only ``search_space`` keys are exported.
    :return dict[str, V]: The exported values by key.
    """
    out = {**layer, **fixed, **{key: params[key] for key in phase.search_space if key in params}}
    if phase.repeats is not None:
        out.pop(phase.repeats.key, None)
    return out
