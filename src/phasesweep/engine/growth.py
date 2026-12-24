"""Whether a changed search-space key only gains values, so its study can continue in place.

Values compare by their JSON text. A grid grows while its axis stays an int or float range, since
Optuna fixes a categorical's choices; random and TPE grow a widened range that keeps its type,
``log`` and drawable values; CMA-ES never grows, since it samples a changed range at random.
"""

from __future__ import annotations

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
from phasesweep.errors import PHASE_COPY, PathFreeStep, continue_or_new_phase
from phasesweep.runtime.json import JsonObject


@dataclass(frozen=True)
class _GrowthVerdict:
    """What a change to one search-space key does to the values its trials could have drawn."""

    #: Whether the study can continue under the new key.
    grows: bool
    #: The added values or the widened range, as the operator reads them.
    gained: tuple[str, ...] = ()
    #: Why the key cannot change in place, when its two values do not show it.
    reason: str | None = None
    #: The edit that gets the new values without training the recorded ones again, if one does.
    step: PathFreeStep | None = None


_REFUSED = _GrowthVerdict(grows=False)
_CUT = _GrowthVerdict(
    grows=False, step=continue_or_new_phase("Keep the recorded values and only add new ones")
)
_ADDED_CHOICES_STEP = PathFreeStep(
    f"Restore the choices and search only the added ones in {PHASE_COPY}."
)


def _choices_step(old: SearchParam, new: SearchParam) -> PathFreeStep | None:
    """Offer the way to try added choices that Optuna cannot add to the study.

    :param SearchParam old: The recorded parameter.
    :param SearchParam new: The configured parameter.
    :return PathFreeStep | None: The step, or ``None`` when the change adds no choice.
    """
    if not isinstance(old, CategoricalParam) or not isinstance(new, CategoricalParam):
        return None
    added = any(value not in old.choices for value in new.choices)
    return _ADDED_CHOICES_STEP if added else None


def _grid_growth(old: SearchParam, new: SearchParam) -> _GrowthVerdict:
    """Judge a grid axis by its enumerated values.

    :param SearchParam old: The recorded axis.
    :param SearchParam new: The configured axis.
    :return _GrowthVerdict: The verdict.
    """
    kinds = {_grid_axis_kind(old), _grid_axis_kind(new)}
    if "categorical" in kinds:
        ints_among_floats = (
            _grid_axis_kind(old) == "float"
            and isinstance(new, CategoricalParam)
            and all(type(value) in (int, float) for value in new.choices)
        )
        return _GrowthVerdict(
            grows=False,
            reason="holds choices that are not all ints or all floats, which Optuna fixes for "
            "the life of a study",
            step=(
                PathFreeStep(
                    "Write every choice as a float, such as `0.0`, to continue this study."
                )
                if ints_among_floats
                else _choices_step(old, new)
            ),
        )
    old_values = [_json_text(value) for value in grid_search_space({"axis": old})["axis"]]
    new_values = [_json_text(value) for value in grid_search_space({"axis": new})["axis"]]
    if not set(old_values) <= set(new_values):
        return _CUT if len(kinds) == 1 else _REFUSED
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
            grows=False,
            reason="holds choices, which Optuna fixes for the life of a study",
            step=_choices_step(old, new),
        )
    if not isinstance(old, IntParam | FloatParam) or not isinstance(new, IntParam | FloatParam):
        return _REFUSED
    if old.type != new.type or old.log != new.log:
        return _REFUSED
    if new.low > old.low or new.high < old.high:
        return _CUT
    # A stepped range must still hold every value the recorded one could draw.
    if new.step is not None and (
        lattice_steps(old.low, new.low, new.step) is None
        or (
            old.low != old.high
            and (old.step is None or lattice_steps(old.step, 0, new.step) is None)
        )
    ):
        return _CUT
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
            step=_choices_step(old, new)
            or PathFreeStep(
                f"Restore the range and search the new one with `random` or `tpe` in {PHASE_COPY}."
            ),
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
