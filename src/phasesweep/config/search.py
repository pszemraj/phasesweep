"""Search-space and sampler config models."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Collection, Mapping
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
    from phasesweep.runtime.json import JsonObject, JsonValue


_OPTUNA_EXACT_INT_LIMIT = 1 << 53
_OPTUNA_FLOAT_STEP_TOLERANCE = 1e-8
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

    def size(self) -> int | None:
        """Count the values the range holds.

        :return int | None: The count, or ``None`` for a range without a step, unless it is one value.
        """
        if self.step is None:
            return 1 if self.low == self.high else None
        return _step_count(self.low, self.high, self.step) + 1


class FloatParam(_RangeParam):
    """Float search parameter, optionally log-scaled or stepped."""

    type: Literal["float"]
    low: ConfigFloat
    high: ConfigFloat
    step: ConfigFloat | None = Field(default=None, gt=0)

    def value_at(self, index: int) -> float:
        """Return the value ``index`` steps above ``low``, which a range without a step holds alone.

        :param int index: Steps from ``low``.
        :raises ValueError: Neither spelling of the step point is accepted by Optuna.
        :return float: The decimal point if Optuna accepts it, or the point float arithmetic gives.
        """
        step = self.step
        if index == 0 or step is None:
            return self.low
        decimal = self._decimal_value_at(index)
        # Optuna's FloatDistribution measures roundoff in units of the step.
        for point in (decimal, self.low + index * step):
            if (
                self.low <= point <= self.high
                and abs((point - self.low) / step - index) < _OPTUNA_FLOAT_STEP_TOLERANCE
            ):
                return point
        raise ValueError(
            f"Optuna cannot represent step point {decimal} with low={self.low}, "
            f"high={self.high} and step={step}."
        )

    def _decimal_value_at(self, index: int) -> float:
        """Convert the point on the decimal lattice to a float, preserving the sign of zero at low.

        :param int index: Steps from ``low``.
        :return float: The intended decimal point.
        """
        if index == 0:
            return self.low
        return float(Fraction(str(self.low)) + index * Fraction(str(self.step or 0)))

    def sampled_point(self, value: float) -> float | None:
        """Normalize a sampler's floating-point proposal to the configured lattice.

        Optuna adds a whole number of steps in float arithmetic. Prefer the decimal
        point unless Optuna itself rejects that spelling. Explicit inputs stay exact.

        :param float value: A sampler's proposed float.
        :return float | None: The matching point, or None outside the space.
        """
        if self.step is None:
            return value if self.low <= value <= self.high else None
        offset = Fraction(str(value)) - Fraction(str(self.low))
        spacing = Fraction(str(self.step))
        index = round(offset / spacing)
        try:
            point = self.value_at(index)
        except ValueError:
            return None
        if value == point or offset == index * spacing:
            return point
        if value == self.low + index * self.step and self.low <= value <= self.high:
            return point
        return point if abs(value - point) < _OPTUNA_FLOAT_STEP_TOLERANCE * self.step else None

    def _large_lattice_fits(self, last: int) -> bool:
        """Bound Optuna's step error over the interior of a large lattice without enumerating it.

        :param int last: Index of the upper endpoint, checked separately by :meth:`value_at`.
        :return bool: Whether every interior float sum fits Optuna's step tolerance.
        """
        step = self.step
        assert step is not None
        if last > _OPTUNA_EXACT_INT_LIMIT:
            return False

        bounds_and_step = (self.low, self.high, step)
        low, high, spacing = map(Fraction, bounds_and_step)
        if (low, high, spacing) == tuple(Fraction(str(value)) for value in bounds_and_step):
            # Everything is exact if the bounds and their difference fit on a shared binary scale.
            scale = max(low.denominator, high.denominator, spacing.denominator)
            if max(abs(low), abs(high), high - low) * scale < _OPTUNA_EXACT_INT_LIMIT:
                return True

        span = self.high - self.low
        distance = last * step
        if not math.isfinite(span) or not math.isfinite(distance):
            return False
        magnitude = max(abs(self.low), abs(self.high))
        # Each multiplication and addition can round by half an ulp. Subtraction is exact
        # for like-signed values within a factor of two, by Sterbenz's lemma.
        error = (math.ulp(distance) / step + math.ulp(magnitude) / step) / 2
        exact_difference = (self.low > 0 and self.high <= 2 * self.low) or (
            self.high < 0 and self.low >= 2 * self.high
        )
        if not exact_difference:
            error += math.ulp(span) / step / 2
        return error + math.ulp(last) / 2 < _OPTUNA_FLOAT_STEP_TOLERANCE


class IntParam(_RangeParam):
    """Integer search parameter, optionally log-scaled or stepped."""

    type: Literal["int"]
    low: ConfigInt = Field(ge=-_OPTUNA_EXACT_INT_LIMIT, le=_OPTUNA_EXACT_INT_LIMIT)
    high: ConfigInt = Field(ge=-_OPTUNA_EXACT_INT_LIMIT, le=_OPTUNA_EXACT_INT_LIMIT)
    step: ConfigInt = Field(default=1, ge=1)

    def value_at(self, index: int) -> int:
        """Return the value ``index`` steps above ``low``.

        :param int index: Steps from ``low``.
        :return int: The value.
        """
        return self.low + index * self.step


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

    def size(self) -> int:
        """Count the choices.

        :return int: The count.
        """
        return len(self.choices)

    def value_at(self, index: int) -> StrictJsonScalar:
        """Return the choice at a place in the list.

        :param int index: Its place.
        :return StrictJsonScalar: The choice.
        """
        return self.choices[index]


SearchParam = Annotated[
    FloatParam | IntParam | CategoricalParam,
    Field(discriminator="type"),
]


def configuration_id(params: JsonObject) -> str:
    """Identify the exact parameters of a draw, preserving numeric types and values.

    :param JsonObject params: Drawn or inherited values.
    :return str: A digest that two sets of parameters share exactly when they are one configuration.
    """
    return canonical_json_sha256(params)


def space_size(space: Mapping[str, SearchParam]) -> int | None:
    """Count the configurations of a search space without listing them.

    :param Mapping[str, SearchParam] space: The search space.
    :return int | None: The count, or ``None`` when a float key has no step.
    """
    size = 1
    for param in space.values():
        if (values := param.size()) is None:
            return None
        size *= values
    return size


def nearest_untried(
    space: Mapping[str, SearchParam], params: JsonObject, tried: Collection[str]
) -> JsonObject:
    """Find the configuration nearest to a repeated one that no draw holds, in the order that varies the last key fastest.

    :param Mapping[str, SearchParam] space: A finite search space.
    :param JsonObject params: The configuration to start from.
    :param Collection[str] tried: The :func:`configuration_id` of every drawn configuration.
    :raises RuntimeError: Every configuration was drawn.
    :return JsonObject: The configuration.
    """
    axes = [(name, space[name], space[name].size() or 1) for name in sorted(space)]
    total = math.prod(size for _, _, size in axes)
    start = 0
    for name, param, size in axes:
        start = start * size + _value_index(param, params[name])
    for distance in range(1, total):
        for index in (start + distance, start - distance):
            if not 0 <= index < total:
                continue
            found: JsonObject = {}
            for name, param, size in reversed(axes):
                index, place = divmod(index, size)
                found[name] = param.value_at(place)
            if configuration_id(found) not in tried:
                return found
    raise RuntimeError(f"All {total} configurations of the search space were drawn.")


def _value_index(param: SearchParam, value: object) -> int:
    """Return the place of a drawn value in a finite axis, the inverse of ``value_at``.

    :param SearchParam param: The axis.
    :param object value: A value it drew, roundoff included.
    :return int: Its place, from 0.
    """
    if isinstance(param, CategoricalParam):
        return next(place for place, choice in enumerate(param.choices) if choice == value)
    if param.step is None:
        return 0
    assert isinstance(value, int | float)  # A range draws numbers.
    if isinstance(param, IntParam):
        return (int(value) - param.low) // param.step
    return round((value - param.low) / param.step)


def space_contains(param: SearchParam, value: object) -> bool:
    """Say whether a search parameter can draw ``value``.

    Choices match by canonical JSON. A range holds a number within its bounds and on its step lattice.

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
        return value == param.sampled_point(value)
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
        listed = space_contains(param, value)
        drawn = [number(value)] if listed else []
    return next((other for other in drawn if type(other) is not type(value)), None)


def draw_spelling(param: SearchParam, value: JsonValue) -> JsonValue:
    """Spell a numeric zero as the sampler does, leaving every other input exact.

    :param SearchParam param: Axis that may draw the value.
    :param JsonValue value: Configured or previously trained value.
    :return JsonValue: The spelling to check for membership and record on a match.
    """
    if value != 0 or isinstance(value, bool):
        return value
    if isinstance(param, CategoricalParam):
        return next((v for v in param.choices if v == 0 and not isinstance(v, bool)), value)
    if isinstance(param, IntParam):
        return 0
    return param.low if param.low == 0 else 0.0


def space_draws(param: SearchParam, value: object) -> bool:
    """Say whether a search parameter can draw ``value`` with the number type it is written in.

    :param SearchParam param: A searched parameter.
    :param object value: The value to look for.
    :return bool: Whether a draw can be ``value`` itself.
    """
    if isinstance(param, CategoricalParam):
        return space_contains(param, value)
    if isinstance(param, IntParam):
        return isinstance(value, int) and space_contains(param, value)
    if not isinstance(value, float):
        return False
    if param.low == param.high:
        return str(value) == str(param.low)
    return str(value) == str(param.sampled_point(value))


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
    seed: ConfigInt | None = Field(default=0, ge=0, le=2**32 - 1)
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


def draws_adaptively(phase: Phase) -> bool:
    """Say whether a phase's sampler proposes each draw from the results before it.

    :param Phase phase: The phase.
    :return bool: ``True`` under tpe and cmaes, unless the phase holds one fixed configuration.
    """
    return phase_draws(phase) and phase.sampler.type in ("tpe", "cmaes")


def draws_known_points(phase: Phase) -> bool:
    """Say whether a phase's own draws can land exactly on what another phase trained: in a finite space, and in an endless one under a seeded sampler, whose random draws are the same again after an edit.

    :param Phase phase: The phase.
    :return bool: Whether they can.
    """
    return distinct_trials(phase) is not None or phase.sampler.seed is not None


def sampler_warnings(phase: Phase) -> list[str]:
    """List advisory sampler and trial-budget warnings; none blocks a run.

    :param Phase phase: Phase whose sampler, trial target and failure budget are checked.
    :return list[str]: One sentence per warning.
    """
    sampler = phase.sampler
    warnings: list[str] = []
    distinct = distinct_trials(phase)
    if distinct is not None and phase.n_trials > distinct:
        warnings.append(
            f"phases[{phase.name}].n_trials={phase.n_trials} is above its "
            f"{plural(distinct, 'distinct trial')}; the extra trials only retry trainers that fail."
        )
    # Where every configuration is tried, the sampler decides only their order.
    chooses = distinct is None or phase.n_trials < distinct
    if sampler.type == "tpe" and chooses and phase.n_trials <= sampler.n_startup_trials:
        warnings.append(
            f"phases[{phase.name}]: all {phase.n_trials} tpe trials are random, because "
            f"n_startup_trials is {sampler.n_startup_trials}."
        )
    if sampler.type in ("tpe", "cmaes") and chooses and phase.n_jobs > 1:
        warnings.append(
            f"phases[{phase.name}]: parallel {sampler.type} draws depend on completion order, so "
            "they are not reproducible."
        )
    repeats = phase.repeats
    if (
        repeats is not None
        and phase.search_space
        and phase.n_trials > len(repeats.values)
        and distinct != len(repeats.values)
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
    """Say whether a phase finishes one repeat group before the next: seeded random with ``repeats`` whose ``n_trials`` leaves part of the space undrawn.

    :param Phase phase: Phase to inspect.
    :return bool: ``True`` when ``n_trials`` beyond whole groups only retries failed members.
    """
    return (
        phase.sampler.type == "random"
        and phase.repeats is not None
        and not draws_whole_space(phase)
    )


def retries_failures(phase: Phase) -> bool:
    """Say whether a raised target can rerun a failed trial of a phase in its directory.

    :param Phase phase: The phase.
    :return bool: ``True`` for a phase with a finite number of distinct trials and for seeded random with ``repeats``.
    """
    return distinct_trials(phase) is not None or draws_whole_groups(phase)


def conditional_retries(phase: Phase, target: int, remaining: int) -> int:
    """Bound the retries that failures could add: one per launch, within the unspent budget.

    :param Phase phase: Phase with more trials to launch under its effective target.
    :param int target: The effective target if those launches measure.
    :param int remaining: Planned slots from the next launch onward, including later adoption.
    :return int: Extra retry slots a later failure could use.
    """
    if phase.max_consecutive_failures == 1:
        return 0
    return min(max(0, phase.n_trials - target), remaining)


def distinct_trials(phase: Phase) -> int | None:
    """Count the trials that differ in what they train: a phase's configurations, times its repeat values.

    No draw of such a phase repeats an earlier one, whatever its sampler, so once ``n_trials``
    covers them all the rest of it only retries failures.

    :param Phase phase: The phase; an empty ``search_space`` is one configuration.
    :return int | None: The count, or ``None`` when a float key without a step makes it endless.
    """
    return space_size(sampler_search_space(phase.search_space, phase.repeats))


def inherited_start(phase: Phase, baselines: JsonObject) -> JsonObject | None:
    """Find the configuration a phase inherits, which it draws first when every searched axis holds its value.

    :param Phase phase: The phase.
    :param JsonObject baselines: The values its parents ran at, by searched key.
    :return JsonObject | None: The configuration, or ``None`` when the phase has none to draw first.
    """
    if not baselines:
        return None
    held = all(
        key in baselines and space_draws(param, baselines[key])
        for key, param in phase.search_space.items()
    )
    return baselines if held else None


def draws_whole_space(phase: Phase) -> bool:
    """Say whether a phase draws every configuration its search space holds, so that the rest of ``n_trials`` only retries failures.

    :param Phase phase: The phase.
    :return bool: ``False`` for an endless space, or more configurations than ``n_trials``.
    """
    cells = distinct_trials(phase)
    return cells is not None and phase.n_trials >= cells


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
    if sampler.type != "grid" and phase_draws(phase):
        for key, param in phase.search_space.items():
            if isinstance(param, FloatParam) and param.step is not None:
                count = param.size() or 1
                try:
                    if count > _MAX_GRID_CARDINALITY and not param._large_lattice_fits(count - 1):
                        raise ValueError(
                            f"Optuna's precision cannot cover all step points with low={param.low}, "
                            f"high={param.high} and step={param.step}. Use a larger step or narrower bounds."
                        )
                    # Check small axes in full and test the upper endpoint of a large axis.
                    indices = range(1, count) if count <= _MAX_GRID_CARDINALITY else (count - 1,)
                    for index in indices:
                        param.value_at(index)
                except ValueError as exc:
                    raise ValueError(f"phases[{name}].search_space.{key}: {exc}") from exc
    if sampler.type == "grid" and phase_draws(phase):
        grid = grid_search_space(sampler_search_space(phase.search_space, repeats), phase_name=name)
        cardinality = math.prod(len(values) for values in grid.values())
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
        if not isinstance(param, CategoricalParam):
            if param.log:
                raise ValueError(
                    f"{where}: the grid sampler does not take log: true; a log-spaced grid is a list "
                    "of choices."
                )
            if param.step is None:
                raise ValueError(f"{where}: the grid sampler needs a step on a float.")
        size = param.size()
        assert size is not None
        counts[name] = size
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
        points = [param._decimal_value_at(i) for i in range(count)]
        origin, spacing = Fraction(str(param.low)), Fraction(str(param.step))
        if len(set(points)) != count or any(
            round(value, 12) != value
            or not (param.low <= value <= param.high)
            or Fraction(str(value)) != origin + index * spacing
            for index, value in enumerate(points)
        ):
            raise ValueError(
                f"phases[{phase_name}].search_space.{name}: grid points round to 12 decimal "
                f"places, which breaks low={param.low}, high={param.high} or step={param.step}."
            )
        try:
            grid[name] = [param.value_at(i) for i in range(count)]
        except ValueError as exc:
            raise ValueError(f"phases[{phase_name}].search_space.{name}: {exc}") from exc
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
