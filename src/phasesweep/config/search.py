"""Search-space and sampler config models."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple, Self, TypeAlias, TypeGuard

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
        raise ValueError(
            f"step {step} does not divide high - low ({high} - {low}); choose a step that does."
        )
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
                raise ValueError(
                    f"log: true cannot be combined with step {self.step}; remove step."
                )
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

        A trainer setting or random draw can accumulate a few binary rounding
        errors. Use the precision at the point itself so an absolute tolerance
        cannot erase a tiny learning rate. A midpoint belongs to neither step.

        :param float value: A baseline or a sampled float.
        :return float | None: The matching point, or None outside the space.
        """
        if self.step is None:
            return value if self.low <= value <= self.high else None
        low, step = Fraction(str(self.low)), Fraction(str(self.step))
        position = (Fraction(str(value)) - low) / step
        index = round(position)
        target = low + index * step
        if (
            index < 0
            or target > Fraction(str(self.high))
            or abs(position - index) == Fraction(1, 2)
        ):
            return None
        point = float(target)
        return point if abs(value - point) <= 4 * math.ulp(point) else None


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
                f"element {index} is a {type(choice).__name__}; use null, a boolean, an "
                "integer, a finite float or a string."
            )
        if isinstance(choice, float) and not math.isfinite(choice):
            raise ValueError(f"element {index} is {choice!r}; use a finite float.")
        earlier = next((i for i in range(index) if choices[i] == choice), None)
        if earlier is not None:
            raise ValueError(
                f"elements {earlier} ({choices[earlier]!r}) and {index} ({choice!r}) are equal "
                "under Python equality; remove one."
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

    key: str = Field(description="Override key that receives each repeat value, such as seed.")
    values: OptunaChoices = Field(
        min_length=2,
        description="Repeat values, at least two; every configuration runs once per value.",
    )
    reduce: Literal["mean", "median"] = Field(
        default="mean",
        description="How a configuration's member metrics combine into the value it ranks by.",
    )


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
    n_startup_trials: ConfigInt = Field(
        default=10,
        ge=0,
        description=(
            "Number of random trials TPE runs before it starts fitting its "
            "surrogate model. Applies only to sampler.type 'tpe'; other "
            "sampler types never read it and must leave it at the default."
        ),
    )

    @model_validator(mode="after")
    def _validate_n_startup_trials_applies(self) -> Sampler:
        """Refuse a non-default ``n_startup_trials`` for a sampler other than tpe.

        :raises ValueError: ``n_startup_trials`` is set for a type that ignores it.
        :return Sampler: Self, unchanged.
        """
        default = Sampler.model_fields["n_startup_trials"].default
        if self.type != "tpe" and self.n_startup_trials != default:
            raise ValueError(
                f"n_startup_trials={self.n_startup_trials} applies only to type tpe, not "
                f"{self.type}; remove it."
            )
        return self


def phase_draws(phase: Phase) -> bool:
    """Return whether the search space or repeats gives the sampler any axis to draw.

    :param Phase phase: Phase to inspect.
    :return bool: ``True`` when the phase is not a fixed configuration.
    """
    return bool(phase.search_space) or phase.repeats is not None


def draws_discrete_cells(phase: Phase) -> bool:
    """Return whether a phase draws from a countable set of cells: a grid, or seeded random over axes that each take countably many values.

    A categorical, an integer range and a stepped float range are countable, so the value another phase trained at can be one of the cells. A float range with no step is not.

    :param Phase phase: Phase to inspect.
    :return bool: ``True`` for a grid or a seeded random sampler whose every searched axis is countable; ``False`` for a fixed configuration and any other sampler.
    """
    sampler = phase.sampler
    if not phase.search_space:
        return False
    if sampler.type == "grid":
        return True
    return (
        sampler.type == "random"
        and sampler.seed is not None
        and all(
            isinstance(param, CategoricalParam | IntParam) or param.step is not None
            for param in phase.search_space.values()
        )
    )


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
    if not draws and phase.n_trials > 1:
        warnings.append(
            f"phase {phase.name!r} is a fixed configuration: n_trials above 1 only retries "
            "failed attempts, and a launch refuses more than one past the failed ones."
        )
    if sampler.type == "tpe" and draws and phase.n_trials <= sampler.n_startup_trials:
        warnings.append(
            f"Phase {phase.name!r}: tpe with n_trials={phase.n_trials} <= "
            f"n_startup_trials={sampler.n_startup_trials} samples every trial at random; set "
            "sampler.n_startup_trials below n_trials so TPE adapts, or, before the first trial, "
            "use sampler type random with a seed."
        )
    if sampler.type in ("tpe", "cmaes") and draws and phase.n_jobs > 1:
        warnings.append(
            f"Phase {phase.name!r}: parallel {sampler.type} suggestions depend on trial "
            "completion order, so they are not reproducible; use n_jobs: 1 with sampler.seed."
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
            f"Phase {phase.name!r}: max_consecutive_failures={phase.max_consecutive_failures} "
            f"<= {count} repeats.values, so one failing configuration can abort the phase by "
            f"itself. Set max_consecutive_failures above {count}."
        )
    return warnings


_MAX_REPORTED_CHOICES = 6
_EXPONENT_LITERAL = re.compile(r"([+-]?\d+)(?:\.(\d*))?e([+-]?)(\d+)")
_MAX_DECIMAL_SPELLING_CHARS = 24


def _is_numeric_string(choice: object) -> TypeGuard[str]:
    """Say whether a categorical choice is a string that Python reads as a finite float.

    :param object choice: One configured categorical choice.
    :return TypeGuard[str]: ``True`` for a string such as ``"1e-4"``.
    """
    if not isinstance(choice, str):
        return False
    try:
        return math.isfinite(float(choice))
    except ValueError:
        return False


def _numeric_spellings(text: str) -> str:
    """Spell a numeric string as the YAML 1.1 numbers that mean it.

    :param str text: A string for which :func:`_is_numeric_string` holds.
    :return str: The decimal-point-and-signed-exponent form, with a short plain decimal when one exists, or the number unquoted.
    """
    stripped = text.strip()
    match = _EXPONENT_LITERAL.fullmatch(stripped.lower())
    if match is None:
        return f"{stripped} without quotes"
    whole, fraction, sign, exponent = match.groups()
    spellings = [f"{whole}.{fraction or '0'}e{sign or '+'}{exponent}"]
    try:
        number = Decimal(stripped)
    except InvalidOperation:
        return spellings[0]
    if abs(number.adjusted()) <= _MAX_DECIMAL_SPELLING_CHARS:
        plain = format(number, "f")
        if len(plain) <= _MAX_DECIMAL_SPELLING_CHARS:
            spellings.append(plain)
    return " or ".join(spellings)


def search_space_warnings(phase: Phase) -> list[str]:
    """Warn about categorical choices that are numeric-looking strings (PyYAML's YAML 1.1 loads ``1e-4`` as text).

    :param Phase phase: Phase whose search space and repeat values are checked.
    :return list[str]: One warning per categorical axis with such choices.
    """
    warnings: list[str] = []
    for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
        if not isinstance(param, CategoricalParam):
            continue
        numeric = [choice for choice in param.choices if _is_numeric_string(choice)]
        if not numeric:
            continue
        shown = [repr(choice) for choice in numeric[:_MAX_REPORTED_CHOICES]]
        if len(numeric) > _MAX_REPORTED_CHOICES:
            shown.append(f"and {len(numeric) - _MAX_REPORTED_CHOICES} more")
        location = (
            f"phases[{phase.name}].repeats.values"
            if phase.repeats is not None and key == phase.repeats.key
            else f"Phase {phase.name!r}: search_space {key!r}"
        )
        warnings.append(
            f"{location} has categorical choices that load as "
            f"strings, not numbers: {', '.join(shown)} (YAML 1.1 reads an exponent without a "
            "decimal point and sign as text). Write "
            f"{numeric[0].strip()} as {_numeric_spellings(numeric[0])}, and the rest likewise."
        )
    return warnings


def draws_whole_groups(phase: Phase) -> bool:
    """Return whether a phase draws whole repeat groups: seeded random with ``repeats``.

    :param Phase phase: Phase to inspect.
    :return bool: ``True`` when ``n_trials`` beyond whole groups only retries failed members.
    """
    return phase.sampler.type == "random" and phase.repeats is not None


def conditional_member_retries(phase: Phase, target: int, remaining: int) -> int:
    """Bound extra retries by the unspent budget and the failure streak limit.

    :param Phase phase: Phase with more trials to launch under its effective target.
    :param int target: The effective target if those launches measure.
    :param int remaining: Planned slots from the next launch onward, including later adoption.
    :return int: Extra retry slots a later member failure could use.
    """
    if not draws_whole_groups(phase) or phase.max_consecutive_failures == 1:
        return 0
    budget = max(0, phase.n_trials - target)
    if phase.n_jobs == 1:
        # Each planned measurement can end a streak. The last can instead end in an abort.
        return min(budget, remaining * (phase.max_consecutive_failures - 1))
    return budget


def drawn_cells(phase: Phase, *, retried: int) -> int | None:
    """Return the draws a phase's target makes before the rest of it only retries failed draws.

    A grid draws its cells. Seeded random with ``repeats`` draws the whole repeat groups that
    ``n_trials`` buys beyond the retries its study already spent, none when a lowered target
    leaves no room past them, or the one group of an empty ``search_space``, so a remainder never
    starts a partial group.

    :param Phase phase: Phase whose target is split into draws and retries.
    :param int retried: Attempts beyond the first at their draw position, finished or still owed.
    :return int | None: The draws, or ``None`` when every slot of the target draws.
    """
    if phase.sampler.type == "grid":
        return grid_cardinality(phase)
    if phase.repeats is None or not draws_whole_groups(phase):
        return None
    count = len(phase.repeats.values)
    if not phase.search_space:
        return count
    return max(0, phase.n_trials - retried) // count * count


def retry_target_ceiling(phase: Phase, *, finished: int, measured: int, retried: int) -> int | None:
    """Return the most finished trials a fixed configuration (one retry until COMPLETE), grid or seeded random repeats phase (one per unmeasured draw) can use.

    A lowered target that buys fewer draws than the study has measured leaves zero unmeasured draws. Seeded random repeats also stop below the next whole group, since a target that reaches it draws that group instead of retrying.

    :param Phase phase: Phase whose ceiling is computed.
    :param int finished: Finished attempts its study holds, interrupted ones left out.
    :param int measured: Draws that have a COMPLETE attempt, feasible or not.
    :param int retried: Attempts beyond the first at their draw position, finished or still owed.
    :return int | None: The ceiling, or ``None`` when the phase is unrestricted.
    """
    if not phase_draws(phase):
        return finished if measured >= 1 else finished + 1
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


def _repeat_note(phase: Phase, cardinality: int) -> str:
    """Break a repeats grid's cell count into configurations and repeats.

    :param Phase phase: Grid phase whose cells are counted.
    :param int cardinality: The grid's cell count, repeat axis included.
    :return str: ``" (2 configurations x 3 repeats)"``, or an empty string without repeats.
    """
    if phase.repeats is None:
        return ""
    repeats = len(phase.repeats.values)
    return f" ({cardinality // repeats} configurations x {repeats} repeats)"


class TargetCeilingRefusal(NamedTuple):
    """A fixed-configuration or grid target above what the phase can run."""

    diagnosis: str
    remedy: str
    #: The most trials the phase can run: :func:`retry_target_ceiling`.
    at_most: int
    #: Whether the ceiling equals the lowest target the study's records allow, the only one left.
    exact: bool


def trial_target_refusal(
    phase: Phase, *, finished: int, measured: int, floor: int
) -> TargetCeilingRefusal | None:
    """Refuse a fixed-configuration or grid target above :func:`retry_target_ceiling`.

    Seeded random with ``repeats`` is never refused: a target's remainder beyond whole groups
    only retries failed members, and it lapses when none owes a retry.

    :param Phase phase: Phase whose ``n_trials`` is checked.
    :param int finished: Finished attempts its study already holds, interrupted ones left out.
    :param int measured: Draws that have a COMPLETE attempt, feasible or not.
    :param int floor: The lowest target its study's records allow, 0 without a study; a ceiling
        equal to it is the only target the remedy can name.
    :return TargetCeilingRefusal | None: Diagnosis, remedy and ceiling, or ``None`` when the
        target is allowed.
    """
    if draws_whole_groups(phase):
        return None
    # Only seeded random repeats draw fewer cells after retries, so the retries spent are moot.
    ceiling = retry_target_ceiling(phase, finished=finished, measured=measured, retried=0)
    name, target = phase.name, phase.n_trials
    if ceiling is None or target <= ceiling:
        return None
    exact = f"Set phases[{name}].n_trials to {floor}." if ceiling == floor else None
    bound = (ceiling, ceiling == floor)
    if phase_draws(phase):
        cardinality = ceiling - finished + measured
        repeat_note = _repeat_note(phase, cardinality)
        # More trials than the grid holds need more cells, which is the route that keeps the
        # finished ones.
        lower = exact or f"Set phases[{name}].n_trials to at most {ceiling}."
        remedy = f"{lower[:-1]}, or add values to its search_space to run more."
        if finished == 0:
            return TargetCeilingRefusal(
                f"phases[{name}].n_trials={target} exceeds the grid size "
                f"{cardinality}{repeat_note}.",
                remedy,
                *bound,
            )
        return TargetCeilingRefusal(
            f"phases[{name}].n_trials={target} exceeds what the grid allows: "
            f"{plural(finished, 'finished attempt')} and "
            f"{plural(measured, 'COMPLETE or INFEASIBLE cell')} "
            f"in a {cardinality}-cell grid{repeat_note} allow at most {ceiling}.",
            remedy,
            *bound,
        )
    if measured >= 1:
        return TargetCeilingRefusal(
            f"phases[{name}] is a fixed configuration that already has a COMPLETE or "
            f"INFEASIBLE trial; n_trials={target} would run the same configuration again.",
            f"Keep n_trials at {finished}.",
            *bound,
        )
    if finished == 0:
        return TargetCeilingRefusal(
            f"phases[{name}].n_trials={target} with an empty search_space would run {target} "
            "identical trials.",
            exact or "Use n_trials: 1.",
            *bound,
        )
    return TargetCeilingRefusal(
        f"phases[{name}] is a fixed configuration with {plural(finished, 'failed attempt')} "
        "and no completed one; raising n_trials retries it one attempt at a time.",
        exact or f"Use n_trials at most {finished + 1}, not {target}.",
        *bound,
    )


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
            f"{sampler.type}; remove it."
        )
    if persistent and phase_draws(phase) and sampler.type != "grid" and sampler.seed is None:
        raise ValueError(
            f"phases[{name}].sampler.seed is unset, which sampler.type {sampler.type} needs "
            "on persistent storage; add an integer seed to the sampler block."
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
            raise ValueError(
                f"phases[{name}].allow_partial_grid and repeats cannot be combined; for a "
                "subset of configurations use sampler.type random with a seed."
            )
        if sampler.type == "random" and phase.n_trials < count:
            raise ValueError(
                f"phases[{name}].n_trials={phase.n_trials} must be at least the {count} "
                "repeats.values, because seeded random runs each configuration once per value."
            )
        if (
            sampler.type == "grid"
            and not phase.search_space
            and phase.n_trials != count
            and not (persistent and phase.n_trials > count)
        ):
            raise ValueError(
                f"phases[{name}].n_trials={phase.n_trials} must equal the {count} "
                "repeats.values, because an empty search_space runs one configuration once "
                "per repeat value."
            )
    if sampler.type == "cmaes":
        categorical = [k for k, p in phase.search_space.items() if isinstance(p, CategoricalParam)]
        if categorical:
            raise ValueError(
                f"phases[{name}].sampler.type cmaes cannot sample the categorical search_space "
                f"keys {categorical}; use sampler.type tpe or remove them."
            )
        try:
            # cmaes ships no type information; importing it by name only proves it imports.
            importlib.import_module("cmaes")
        except ImportError as exc:
            raise ValueError(
                f"phases[{name}].sampler.type cmaes needs the cmaes package, which is not "
                "installed; run `pip install cmaes`."
            ) from exc
    if not persistent and (refusal := trial_target_refusal(phase, finished=0, measured=0, floor=0)):
        raise ValueError(f"{refusal.diagnosis} {refusal.remedy}")
    if sampler.type == "grid" and phase_draws(phase):
        cardinality = grid_cardinality(phase)
        if not phase.allow_partial_grid and phase.n_trials < cardinality:
            remedy = (
                "raise n_trials or set allow_partial_grid: true."
                if repeats is None
                else f"a grid with repeats runs every cell, so set n_trials: {cardinality}."
            )
            raise ValueError(
                f"phases[{name}].n_trials={phase.n_trials} is below the grid size "
                f"{cardinality}{_repeat_note(phase, cardinality)}; {remedy}"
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
                f"{where}: the grid sampler cannot enumerate log: true; remove log or use "
                "another sampler."
            )
        if param.step is None:
            raise ValueError(f"{where}: the grid sampler needs a step on a float; add one.")
        counts[name] = _step_count(param.low, param.high, param.step) + 1
    cardinality = math.prod(counts.values())
    if cardinality > _MAX_GRID_CARDINALITY:
        raise ValueError(
            f"phases[{phase_name}]: the grid has {cardinality:,} combinations, above the limit "
            f"of {_MAX_GRID_CARDINALITY:,}; shrink the search space or use a stochastic sampler."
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
                f"phases[{phase_name}].search_space.{name}: rounding the grid points to 12 "
                f"decimal places breaks low={param.low}, high={param.high} or step="
                f"{param.step}; rescale the parameter or use categorical choices."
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
