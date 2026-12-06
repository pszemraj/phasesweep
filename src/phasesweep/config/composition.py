"""How a phase composes trainer overrides from its parents' exports (values or origins, by parent name) and its own keys, for config validation and the engine alike."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, TypeVar

from phasesweep.runtime.json import JsonObject, JsonValue

if TYPE_CHECKING:
    from phasesweep.config.models import Phase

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


def effective_inherited(phase: Phase, layer: Mapping[str, V]) -> dict[str, V]:
    """Keep the parent values the phase's own keys do not shadow, which reach its trainer.

    :param Phase phase: The phase.
    :param Mapping[str, V] layer: The parent layer.
    :return dict[str, V]: The inherited values the trainer receives, by key.
    """
    shadowed = local_keys(phase)
    return {key: value for key, value in layer.items() if key not in shadowed}


def inherited_baselines(
    phase: Phase, layer: Mapping[str, V], trainer_config: Mapping[str, V]
) -> dict[str, V]:
    """Return what each searched key's trainer would receive if a phase with ``inherits`` did not search it.

    That is the value its inherited phases ran at, so a later phase's space is expected to hold it. A root phase has no such value, and neither has a key both sources lack, whose default lives inside the trainer.

    :param Phase phase: The phase.
    :param Mapping[str, V] layer: The parent layer.
    :param Mapping[str, V] trainer_config: ``trainer_config`` flattened to dotted keys.
    :return dict[str, V]: The parent layer's value, else ``trainer_config``'s, by searched key.
    """
    if not phase.inherits:
        return {}
    return {
        key: layer[key] if key in layer else trainer_config[key]
        for key in phase.search_space
        if key in layer or key in trainer_config
    }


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
