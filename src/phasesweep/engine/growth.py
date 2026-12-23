"""Whether a changed search-space key only gains values, so its study can continue in place.

Values compare by their JSON text. A grid grows while its axis stays an int or float range, since
Optuna fixes a categorical's choices; random and TPE grow a widened range that keeps its type,
``log`` and drawable values; CMA-ES never grows, since it samples a changed range at random.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Sampler,
    SearchParam,
    grid_search_space,
    lattice_steps,
)
from phasesweep.engine.grid_order import _SEARCH_PARAM, _json_text
from phasesweep.engine.optuna import _grid_axis_kind
from phasesweep.engine.state import PhaseIdentityRecord
from phasesweep.runtime.json import JsonObject

#: What a phase that retrains nothing and loads carries: an inheriting phase may not search a key
#: the phase it inherits sampled, so it takes no ``inherits`` and sets the other values itself.
#: ``{phase}`` is the phase being grown.
STANDALONE_PHASE = "with no `inherits` and `{phase}`'s other values set in `fixed_overrides`"


@dataclass(frozen=True)
class _GrowthVerdict:
    """What a change to one search-space key does to the values its trials could have drawn."""

    #: Whether the study can continue under the new key.
    grows: bool
    #: The added values or the widened range, as the operator reads them.
    gained: tuple[str, ...] = ()
    #: Why the key cannot change in place, when its two values do not show it.
    reason: str | None = None


_REFUSED = _GrowthVerdict(grows=False)


def _grid_growth(old: SearchParam, new: SearchParam) -> _GrowthVerdict:
    """Judge a grid axis by its enumerated values.

    :param SearchParam old: The recorded axis.
    :param SearchParam new: The configured axis.
    :return _GrowthVerdict: The verdict.
    """
    if "categorical" in (_grid_axis_kind(old), _grid_axis_kind(new)):
        return _GrowthVerdict(
            grows=False,
            reason="holds choices that are not all ints or all floats, which Optuna fixes for "
            "the life of a study",
        )
    old_values = [_json_text(value) for value in grid_search_space({"axis": old})["axis"]]
    new_values = [_json_text(value) for value in grid_search_space({"axis": new})["axis"]]
    if not set(old_values) <= set(new_values):
        return _REFUSED
    return _GrowthVerdict(
        grows=True, gained=tuple(value for value in new_values if value not in old_values)
    )


def _range_growth(old: SearchParam, new: SearchParam) -> _GrowthVerdict:
    """Judge a seeded random or TPE parameter.

    :param SearchParam old: The recorded parameter.
    :param SearchParam new: The configured parameter.
    :return _GrowthVerdict: The verdict.
    """
    if isinstance(old, CategoricalParam) and isinstance(new, CategoricalParam):
        return _GrowthVerdict(
            grows=False, reason="holds choices, which Optuna fixes for the life of a study"
        )
    if not isinstance(old, IntParam | FloatParam) or not isinstance(new, IntParam | FloatParam):
        return _REFUSED
    if old.type != new.type or old.log != new.log or new.low > old.low or new.high < old.high:
        return _REFUSED
    # A stepped range must still hold every value the recorded one could draw.
    if new.step is not None and (
        lattice_steps(old.low, new.low, new.step) is None
        or (
            old.low != old.high
            and (old.step is None or lattice_steps(old.step, 0, new.step) is None)
        )
    ):
        return _REFUSED
    step = "" if old.step == new.step else f" step {_json_text(old.step)} -> {_json_text(new.step)}"
    return _GrowthVerdict(
        grows=True,
        gained=(
            f"{_json_text(old.low)}..{_json_text(old.high)} -> {_json_text(new.low)}..{_json_text(new.high)}{step}",
        ),
    )


def _search_space_growth(
    recorded: JsonObject, current: JsonObject, *, sampler: Sampler
) -> _GrowthVerdict:
    """Judge whether one search-space key only gains values under the phase's sampler.

    :param JsonObject recorded: The key's parameter as the study recorded it.
    :param JsonObject current: The key's parameter as configured now.
    :param Sampler sampler: The phase's sampler, the same in both configs.
    :raises pydantic.ValidationError: Either side is not a valid search parameter.
    :return _GrowthVerdict: What the change gains, or that it cannot happen in place.
    """
    old = _SEARCH_PARAM.validate_python(recorded)
    new = _SEARCH_PARAM.validate_python(current)
    if sampler.type == "cmaes":
        return _GrowthVerdict(
            grows=False,
            reason="changed under CMA-ES, which would sample it at random for the rest of the "
            "study",
        )
    if sampler.type == "grid":
        return _grid_growth(old, new)
    return _range_growth(old, new)


def describe_gains(gained: Mapping[str, Sequence[str]], *, sampler: Sampler) -> str:
    """Name the values a grown search space adds, key by key, the same way on every surface.

    :param Mapping[str, Sequence[str]] gained: Added values or widened ranges, by key.
    :param Sampler sampler: The sampler the growth was judged under.
    :return str: Such as ``lr +0.003, +0.01``, or ``wd 0..0.1 -> 0..0.3`` for a range.
    """
    sign = "+" if sampler.type == "grid" else ""
    return "; ".join(
        f"{key} {', '.join(f'{sign}{value}' for value in values)}" for key, values in gained.items()
    )


def recorded_growth(record: PhaseIdentityRecord) -> tuple[tuple[int, str], ...]:
    """Name each growth a study's identity records, judged under its recorded sampler.

    :param PhaseIdentityRecord record: The study's identity record.
    :raises pydantic.ValidationError: The record holds an invalid sampler or search parameter.
    :return tuple[tuple[int, str], ...]: ``(first_position, gains)`` per growth, such as
        ``(12, "lr +0.003, +0.01")``.
    """
    phase = record["payload"].get("phase")
    raw_sampler = phase.get("sampler") if isinstance(phase, dict) else None
    sampler = Sampler.model_validate(raw_sampler)
    steps: list[tuple[int, str]] = []
    for before, entry in itertools.pairwise(record["search_spaces"]):
        gained: dict[str, tuple[str, ...]] = {}
        for key, new in sorted(entry["search_space"].items()):
            old = before["search_space"].get(key)
            if old == new or not isinstance(old, dict) or not isinstance(new, dict):
                continue
            if values := _search_space_growth(old, new, sampler=sampler).gained:
                gained[key] = values
        if gained:
            steps.append((entry["first_position"], describe_gains(gained, sampler=sampler)))
    return tuple(steps)
