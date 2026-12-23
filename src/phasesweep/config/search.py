"""Search-space and sampler config models."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated, Literal, Self, TypeAlias

from pydantic import AfterValidator, Field, SkipValidation, model_validator

from phasesweep.config.common import (
    ConfigFloat,
    ConfigInt,
    StrictJsonScalar,
    _Frozen,
    check_bounds,
)
from phasesweep.runtime.json import canonical_json_sha256
from phasesweep.runtime.terminal import plural

if TYPE_CHECKING:
    from phasesweep.config.models import Phase
    from phasesweep.runtime.json import JsonObject


_OPTUNA_EXACT_INT_LIMIT = 1 << 53
_MAX_GRID_CARDINALITY = 4_096


def lattice_steps(value: float, origin: float, step: float) -> int | None:
    """Count the steps from ``origin`` to ``value``, compared on Python's shortest decimal spelling.

    :param float value: The value to place.
    :param float origin: The lattice's origin.
    :param float step: Positive spacing.
    :return int | None: Steps from ``origin`` to ``value``, or ``None`` when ``value`` is off the lattice.
    """
    ratio = (Fraction(str(value)) - Fraction(str(origin))) / Fraction(str(step))
    return ratio.numerator if ratio.denominator == 1 else None


def _step_count(low: float, high: float, step: float) -> int:
    """Count the steps from ``low`` to ``high``.

    :param float low: Inclusive lower bound.
    :param float high: Inclusive upper bound.
    :param float step: Positive spacing.
    :raises ValueError: ``high - low`` is not a whole number of steps.
    :return int: Number of steps between the bounds.
    """
    if (steps := lattice_steps(high, low, step)) is None:
        raise ValueError(f"step {step} does not divide high - low ({high} - {low}).")
    return steps


class _RangeParam(_Frozen):
    """A numeric search parameter between inclusive bounds."""

    type: str
    low: float
    high: float
    log: bool = False
    step: float | None = None

    @model_validator(mode="after")
    def _validate_range(self) -> Self:
        """Refuse inverted bounds, a log scale from a nonpositive low, and an off-lattice step.

        :raises ValueError: The range cannot be sampled as configured.
        :return Self: Self, unchanged.
        """
        check_bounds(self.low, self.high, names=("low", "high"))
        if self.log and self.low <= 0:
            raise ValueError(f"log: true needs low > 0; got low={self.low}.")
        if self.step is not None:
            if self.log and self.step != type(self).model_fields["step"].default:
                raise ValueError(f"log: true cannot be combined with step {self.step}.")
            _step_count(self.low, self.high, self.step)
        return self


class FloatParam(_RangeParam):
    """Float search parameter, optionally log-scaled or stepped."""

    type: Literal["float"]
    low: ConfigFloat
    high: ConfigFloat
    step: ConfigFloat | None = Field(default=None, gt=0)

    def inherited_point(self, value: float) -> float | None:
        """Find the point matching a baseline or draw, allowing roundoff on stepped axes.

        A trainer setting or a random draw reached by float arithmetic misses its step by a
        rounding error. The tolerance is the fraction of a step within which Optuna itself
        accepts a stepped value, so it scales with the axis and holds where a range crosses zero.

        :param float value: A baseline or a sampled float.
        :return float | None: The matching point, or None outside the space.
        """
        if self.step is None:
            return value if self.low <= value <= self.high else None
        index = round((value - self.low) / self.step)
        point = float(Fraction(str(self.low)) + index * Fraction(str(self.step)))
        close = abs(value - point) < 1e-8 * self.step
        return point if close and self.low <= point <= self.high else None


class IntParam(_RangeParam):
    """Integer search parameter, optionally log-scaled or stepped."""

    type: Literal["int"]
    low: ConfigInt = Field(ge=-_OPTUNA_EXACT_INT_LIMIT, le=_OPTUNA_EXACT_INT_LIMIT)
    high: ConfigInt = Field(ge=-_OPTUNA_EXACT_INT_LIMIT, le=_OPTUNA_EXACT_INT_LIMIT)
    step: ConfigInt = Field(default=1, ge=1)


def _check_choices(choices: list[StrictJsonScalar]) -> list[StrictJsonScalar]:
    """Require Optuna-storable scalars that stay distinct once stored (Optuna keeps the first of equal choices, so ``1``, ``1.0`` and ``true`` cannot coexist).

    :param list[StrictJsonScalar] choices: Choices in configured order.
    :raises ValueError: A choice is not a scalar, is not finite, or equals an earlier one.
    :return list[StrictJsonScalar]: The choices, unchanged.
    """
    for index, choice in enumerate(choices):
        if not isinstance(choice, str | int | float | None):
            raise ValueError(
                f"element {index} is a {type(choice).__name__}, not null, a boolean, an "
                "integer, a float or a string."
            )
        if isinstance(choice, float) and not math.isfinite(choice):
            raise ValueError(f"element {index} is {choice!r}, not a finite float.")
        earlier = next((i for i in range(index) if choices[i] == choice), None)
        if earlier is not None:
            raise ValueError(
                f"elements {earlier} ({choices[earlier]!r}) and {index} ({choice!r}) are equal "
                "in Python."
            )
    return choices


# Unvalidated items let _check_choices name the offending element instead of a bare union error.
OptunaChoices: TypeAlias = Annotated[
    list[SkipValidation[StrictJsonScalar]], AfterValidator(_check_choices)
]


class CategoricalParam(_Frozen):
    """Categorical search parameter with an explicit list of choices."""

    type: Literal["categorical"]
    choices: OptunaChoices = Field(min_length=1)


SearchParam = Annotated[
    FloatParam | IntParam | CategoricalParam,
    Field(discriminator="type"),
]


def inheritance_cell(phase: Phase, params: JsonObject) -> JsonObject:
    """Match inherited values and draws on the phase's stepped float axes.

    :param Phase phase: The phase searching these keys.
    :param JsonObject params: The parent's baselines or a child's sampled values.
    :return JsonObject: Comparison values, leaving the trainer input and sampler draw untouched.
    """
    cell = dict(params)
    for key, value in params.items():
        axis = phase.search_space.get(key)
        if (
            isinstance(value, float)
            and isinstance(axis, FloatParam)
            and (point := axis.inherited_point(value)) is not None
        ):
            cell[key] = point
    return cell


def space_contains(param: SearchParam, value: object) -> bool:
    """Say whether a search parameter can draw ``value``.

    Choices match by canonical JSON. A range holds a number within its bounds and on its step lattice, allowing float roundoff as in :meth:`FloatParam.inherited_point`.

    :param SearchParam param: A searched parameter.
    :param object value: The value to look for.
    :return bool: Whether ``param`` contains ``value``.
    """
    if isinstance(param, CategoricalParam):
        wanted = canonical_json_sha256(value)
        return any(canonical_json_sha256(choice) == wanted for choice in param.choices)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    if isinstance(param, FloatParam) and isinstance(value, float):
        return param.inherited_point(value) is not None
    return param.low <= value <= param.high and (
        param.step is None or lattice_steps(value, param.low, param.step) is not None
    )


def respelled_number(param: SearchParam, value: object) -> int | float | None:
    """Return the equal number of the other type that a search parameter draws for ``value``: ``0.0`` for ``0``, or the reverse.

    :param SearchParam param: A searched parameter.
    :param object value: The value to look for.
    :return int | float | None: The number as drawn, or ``None`` when ``value`` is drawn as it is written or not at all.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(param, CategoricalParam):
        drawn = [
            choice
            for choice in param.choices
            if isinstance(choice, int | float) and not isinstance(choice, bool) and choice == value
        ]
    else:
        number = int if isinstance(param, IntParam) else float
        drawn = [number(value)] if param.step is not None and space_contains(param, value) else []
    return next((other for other in drawn if type(other) is not type(value)), None)


class Repeats(_Frozen):
    """Run every configuration once per repeat value and rank it by a reducer over them."""

    key: str
    values: OptunaChoices = Field(min_length=2)
    reduce: Literal["mean", "median"] = "mean"


def sampler_search_space(
    search_space: Mapping[str, SearchParam], repeats: Repeats | None
) -> dict[str, SearchParam]:
    """Return a search space with the repeat axis appended when configured.

    :param Mapping[str, SearchParam] search_space: A phase's ``search_space``.
    :param Repeats | None repeats: The phase's repeat axis.
    :return dict[str, SearchParam]: ``search_space`` plus ``repeats.key`` as a categorical axis.
    """
    space = dict(search_space)
    if repeats is not None:
        space[repeats.key] = CategoricalParam(type="categorical", choices=list(repeats.values))
    return space


class Sampler(_Frozen):
    """Optuna sampler configuration."""

    type: Literal["tpe", "random", "grid", "cmaes"] = "tpe"
    seed: ConfigInt | None = Field(default=None, ge=0, le=2**32 - 1)
    n_startup_trials: ConfigInt = Field(default=10, ge=0)

    @model_validator(mode="after")
    def _validate_n_startup_trials_applies(self) -> Sampler:
        """Refuse a non-default ``n_startup_trials`` for a sampler other than tpe.

        :raises ValueError: ``n_startup_trials`` is set for a type that ignores it.
        :return Sampler: Self, unchanged.
        """
        default = Sampler.model_fields["n_startup_trials"].default
        if self.type != "tpe" and self.n_startup_trials != default:
            raise ValueError(
                f"n_startup_trials={self.n_startup_trials} applies only to type tpe, not {self.type}."
            )
        return self


def phase_draws(phase: Phase) -> bool:
    """Return whether the search space or repeats gives the sampler any axis to draw.

    :param Phase phase: Phase to inspect.
    :return bool: ``True`` when the phase is not a fixed configuration.
    """
    return bool(phase.search_space) or phase.repeats is not None


def phase_capability(phase: Phase, *, persistent: bool) -> str:
    """Describe a phase's resume and reproduction contract.

    :param Phase phase: Phase whose sampler is described.
    :param bool persistent: Whether the experiment's trials outlive the run.
    :return str: ``resumable, reproducible``, or the part of it the phase and storage give.
    """
    resume = "resumable" if persistent else "not resumable: in-memory storage"
    sampler = phase.sampler
    reproducible = (sampler.type == "grid" or sampler.seed is not None) and not (
        sampler.type in ("tpe", "cmaes") and phase.n_jobs > 1
    )
    if not phase_draws(phase) or not reproducible:
        return resume
    return f"{resume}, reproducible" if persistent else f"reproducible, {resume}"


def sampler_warnings(phase: Phase) -> list[str]:
    """List advisory sampler and trial-budget warnings; none blocks a run.

    :param Phase phase: Phase whose sampler, trial target and failure budget are checked.
    :return list[str]: One sentence per warning.
    """
    sampler = phase.sampler
    draws = phase_draws(phase)
    warnings: list[str] = []
    if not (draws_whole_groups(phase) and phase.search_space):
        # Only whole repeat groups grow with n_trials; every other bounded phase draws this many.
        distinct = drawn_cells(phase, retried=0)
        if distinct is not None and phase.n_trials > distinct:
            warnings.append(
                f"phases[{phase.name}].n_trials={phase.n_trials} is above its "
                f"{plural(distinct, 'distinct trial')}; the extra trials only retry failures."
            )
    if sampler.type == "tpe" and draws and phase.n_trials <= sampler.n_startup_trials:
        warnings.append(
            f"phases[{phase.name}]: all {phase.n_trials} tpe trials are random, because "
            f"n_startup_trials is {sampler.n_startup_trials}."
        )
    if sampler.type in ("tpe", "cmaes") and draws and phase.n_jobs > 1:
        warnings.append(
            f"phases[{phase.name}]: parallel {sampler.type} draws depend on completion order, so "
            "they are not reproducible."
        )
    repeats = phase.repeats
    if (
        repeats is not None
        and phase.search_space
        and phase.n_trials > len(repeats.values)
        and (phase.sampler.type != "grid" or grid_cardinality(phase) > len(repeats.values))
        and phase.max_consecutive_failures <= len(repeats.values)
    ):
        count = len(repeats.values)
        warnings.append(
            f"phases[{phase.name}].max_consecutive_failures={phase.max_consecutive_failures} is "
            f"not above its {count} repeats.values, so one failing configuration can abort the "
            "phase."
        )
    return warnings


_MAX_REPORTED_CHOICES = 6
_EXPONENT_LITERAL = re.compile(r"([+-]?\d+)(?:\.(\d*))?e([+-]?)(\d+)", re.IGNORECASE)


def exponent_spelling(value: object) -> str | None:
    """Spell a string such as ``1e-4``, which PyYAML's YAML 1.1 loads as text, as the YAML number it looks like.

    :param object value: One configured value.
    :return str | None: The number with a decimal point and a signed exponent, or ``None`` for any other value.
    """
    match = _EXPONENT_LITERAL.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    whole, fraction, sign, exponent = match.groups()
    return f"{whole}.{fraction or '0'}e{sign or '+'}{exponent}"


def search_space_warnings(phase: Phase) -> list[str]:
    """Warn about categorical choices that are numbers written as strings (see :func:`exponent_spelling`).

    :param Phase phase: Phase whose search space and repeat values are checked.
    :return list[str]: One warning per categorical axis with such choices.
    """
    warnings: list[str] = []
    for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
        if not isinstance(param, CategoricalParam):
            continue
        numeric = [
            (choice, spelling)
            for choice in param.choices
            if (spelling := exponent_spelling(choice)) is not None
        ]
        if not numeric:
            continue
        shown = [repr(choice) for choice, _ in numeric[:_MAX_REPORTED_CHOICES]]
        if len(numeric) > _MAX_REPORTED_CHOICES:
            shown.append(f"and {len(numeric) - _MAX_REPORTED_CHOICES} more")
        location = (
            f"phases[{phase.name}].repeats.values"
            if phase.repeats is not None and key == phase.repeats.key
            else f"phases[{phase.name}].search_space.{key}"
        )
        warnings.append(
            f"{location} holds strings: {', '.join(shown)}; YAML reads {numeric[0][1]} as a number."
        )
    return warnings


def draws_whole_groups(phase: Phase) -> bool:
    """Return whether a phase draws whole repeat groups: seeded random with ``repeats``.

    :param Phase phase: Phase to inspect.
    :return bool: ``True`` when ``n_trials`` beyond whole groups only retries failed members.
    """
    return phase.sampler.type == "random" and phase.repeats is not None


def retries_failures(phase: Phase) -> bool:
    """Say whether a raised target can rerun a failed trial of a phase in its directory.

    :param Phase phase: The phase.
    :return bool: ``True`` for a fixed configuration, a grid and seeded random with ``repeats``.
    """
    return not phase_draws(phase) or phase.sampler.type == "grid" or draws_whole_groups(phase)


def conditional_retries(phase: Phase, target: int, remaining: int) -> int:
    """Bound the retries that failures could add by the unspent budget and the failure streak limit.

    :param Phase phase: Phase with more trials to launch under its effective target.
    :param int target: The effective target if those launches measure.
    :param int remaining: Planned slots from the next launch onward, including later adoption.
    :return int: Extra retry slots a later failure could use.
    """
    if remaining == 0 or phase.max_consecutive_failures == 1:
        return 0
    # Each planned measurement can end a streak, and the last can instead end in an abort that
    # the other running jobs outlast.
    streaks = remaining * (phase.max_consecutive_failures - 1) + phase.n_jobs - 1
    return min(max(0, phase.n_trials - target), streaks)


def drawn_cells(phase: Phase, *, retried: int) -> int | None:
    """Return the draws a phase's target makes before the rest of it only retries failed draws.

    An empty ``search_space`` is one configuration, drawn once or once per repeat value. A grid
    draws its cells. Seeded random with ``repeats`` draws the whole repeat groups that
    ``n_trials`` buys beyond the retries its study already spent, none when a lowered target
    leaves no room past them, so a remainder never starts a partial group.

    :param Phase phase: Phase whose target is split into draws and retries.
    :param int retried: Attempts beyond the first at their draw position, finished or still owed.
    :return int | None: The draws, or ``None`` when every slot of the target draws.
    """
    count = 1 if phase.repeats is None else len(phase.repeats.values)
    if not phase.search_space:
        return count
    if phase.sampler.type == "grid":
        return grid_cardinality(phase)
    if not draws_whole_groups(phase):
        return None
    return max(0, phase.n_trials - retried) // count * count


def retry_target_ceiling(phase: Phase, *, finished: int, measured: int, retried: int) -> int | None:
    """Return the most finished trials a phase can use when it holds a bounded number of draws, one more per unmeasured draw.

    A lowered target that buys fewer draws than the study has measured leaves zero unmeasured draws. Seeded random repeats also stop below the next whole group, since a target that reaches it draws that group instead of retrying.

    :param Phase phase: Phase whose ceiling is computed.
    :param int finished: Finished attempts its study holds, interrupted ones left out.
    :param int measured: Draws that have a COMPLETE attempt, feasible or not.
    :param int retried: Attempts beyond the first at their draw position, finished or still owed.
    :return int | None: The ceiling, or ``None`` when the phase is unrestricted.
    """
    cells = drawn_cells(phase, retried=retried)
    if cells is None:
        return None
    unmeasured = max(0, cells - measured)
    if phase.repeats is not None and draws_whole_groups(phase) and phase.search_space:
        return min(finished + unmeasured, retried + cells + len(phase.repeats.values) - 1)
    return finished + unmeasured


def grid_cardinality(phase: Phase) -> int:
    """Return the validated grid size, including its repeat axis.

    :param Phase phase: Phase whose grid can be enumerated.
    :return int: Number of cells in the grid.
    """
    grid = grid_search_space(
        sampler_search_space(phase.search_space, phase.repeats), phase_name=phase.name
    )
    return math.prod(len(values) for values in grid.values())


def _validate_sampler_search_space(phase: Phase, *, persistent: bool) -> None:
    """Check a phase's sampler against its search space, repeats, storage and trial target.

    :param Phase phase: Phase whose sampler and search space are checked together.
    :param bool persistent: Whether the experiment's trials outlive the run.
    :raises ValueError: The sampler cannot run this phase as configured.
    """
    name = phase.name
    sampler = phase.sampler
    if phase.allow_partial_grid and sampler.type != "grid":
        raise ValueError(
            f"phases[{name}].allow_partial_grid: true applies only to sampler.type grid, not "
            f"{sampler.type}."
        )
    repeats = phase.repeats
    if repeats is not None:
        count = len(repeats.values)
        if sampler.type != "grid" and (sampler.type != "random" or sampler.seed is None):
            raise ValueError(
                f"phases[{name}].repeats needs sampler.type grid, or random with a seed; this "
                f"phase uses {sampler.type}"
                + (" without a seed." if sampler.type == "random" else ".")
            )
        if phase.allow_partial_grid:
            raise ValueError(f"phases[{name}].allow_partial_grid and repeats cannot be combined.")
        if sampler.type == "random" and phase.n_trials < count:
            raise ValueError(
                f"phases[{name}].n_trials={phase.n_trials} is below the {count} repeats.values."
            )
    if persistent and phase_draws(phase) and sampler.type != "grid" and sampler.seed is None:
        raise ValueError(
            f"phases[{name}].sampler.type {sampler.type} needs sampler.seed on persistent storage."
        )
    if sampler.type == "cmaes":
        categorical = [k for k, p in phase.search_space.items() if isinstance(p, CategoricalParam)]
        if categorical:
            raise ValueError(
                f"phases[{name}].sampler.type cmaes cannot sample the categorical search_space "
                f"keys {categorical}."
            )
        try:
            # cmaes ships no type information; importing it by name only proves it imports.
            importlib.import_module("cmaes")
        except ImportError as exc:
            raise ValueError(
                f"phases[{name}].sampler.type cmaes needs the cmaes package: pip install cmaes"
            ) from exc
    if sampler.type == "grid" and phase_draws(phase):
        cardinality = grid_cardinality(phase)
        if not phase.allow_partial_grid and phase.n_trials < cardinality:
            if repeats is None:
                tail = ", and allow_partial_grid is false"
            else:
                count = len(repeats.values)
                tail = f" ({plural(cardinality // count, 'configuration')} x {count} repeats)"
            raise ValueError(
                f"phases[{name}].n_trials={phase.n_trials} is below the grid size "
                f"{cardinality}{tail}."
            )


def grid_search_space(
    search_space: Mapping[str, SearchParam],
    *,
    phase_name: str = "<direct>",
) -> dict[str, list[StrictJsonScalar]]:
    """Enumerate Optuna ``GridSampler`` values, counting axes first so an oversized grid is refused cheaply.

    :param Mapping[str, SearchParam] search_space: Search space to enumerate.
    :param str phase_name: Phase named in errors.
    :raises ValueError: An axis cannot be enumerated faithfully, or the grid exceeds the supported size.
    :return dict[str, list[StrictJsonScalar]]: Grid values keyed by parameter name.
    """
    counts: dict[str, int] = {}
    for name, param in search_space.items():
        where = f"phases[{phase_name}].search_space.{name}"
        if isinstance(param, CategoricalParam):
            counts[name] = len(param.choices)
            continue
        if param.log:
            raise ValueError(
                f"{where}: the grid sampler does not take log: true; a log-spaced grid is a list "
                "of choices."
            )
        if param.step is None:
            raise ValueError(f"{where}: the grid sampler needs a step on a float.")
        counts[name] = _step_count(param.low, param.high, param.step) + 1
    cardinality = math.prod(counts.values())
    if cardinality > _MAX_GRID_CARDINALITY:
        raise ValueError(
            f"phases[{phase_name}]: the grid has {cardinality:,} combinations; the limit is "
            f"{_MAX_GRID_CARDINALITY:,}."
        )
    grid: dict[str, list[StrictJsonScalar]] = {}
    for name, param in search_space.items():
        if isinstance(param, CategoricalParam):
            grid[name] = list(param.choices)
            continue
        if isinstance(param, IntParam):
            grid[name] = list(range(param.low, param.high + 1, param.step))
            continue
        assert param.step is not None
        count = counts[name]
        points = [round(param.low + i * param.step, 12) for i in range(count)]
        origin, spacing = Fraction(str(param.low)), Fraction(str(param.step))
        if len(set(points)) != count or any(
            not (param.low <= value <= param.high)
            or Fraction(str(value)) != origin + index * spacing
            for index, value in enumerate(points)
        ):
            raise ValueError(
                f"phases[{phase_name}].search_space.{name}: grid points round to 12 decimal "
                f"places, which breaks low={param.low}, high={param.high} or step={param.step}."
            )
        grid[name] = list(points)
    return grid


def _placeholder_values_for(search_space: Mapping[str, SearchParam]) -> JsonObject:
    """Choose one deterministic valid value per sampler axis for preflight rendering.

    :param Mapping[str, SearchParam] search_space: Parameters keyed by override name.
    :return JsonObject: The low bound or first choice of each parameter.
    """
    return {
        name: param.low if isinstance(param, (FloatParam, IntParam)) else param.choices[0]
        for name, param in search_space.items()
    }
