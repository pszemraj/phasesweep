"""Repeat groups: how a repeats phase groups, reduces, and records its trials.

A phase with ``repeats`` runs every configuration once per repeat value, and
selection ranks only complete groups by a reducer over their members. This
module holds the pure parts of that contract: the group key, the statistics,
the winner's ``repeats`` record and its validator, and the evidence members a
winner stands on.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict, get_args

from optuna.trial import TrialState

from phasesweep.engine.paths import _valid_trial_dir_name
from phasesweep.engine.state import (
    PhaseIdentityRecord,
    _unreplaced_attempts,
    _validate_observed_block,
)
from phasesweep.runtime.json import JsonObject, json_object, nonempty_text

if TYPE_CHECKING:
    from optuna.trial import FrozenTrial

    from phasesweep.config.models import Phase
    from phasesweep.config.search import Repeats

ReduceName = Literal["mean", "median"]
"""How a group's member metrics combine into the value that ranks it."""

REDUCERS: tuple[ReduceName, ...] = get_args(ReduceName)

RepeatValue: TypeAlias = str | int | float | bool | None
"""One value of the repeat axis, such as a seed."""

# Two-sided 5% critical values of Student's t for 1 to 30 degrees of freedom. Past the table,
# t_critical adds the first term of the expansion of t about the normal value, which stays
# within 0.15% of t from 31 degrees of freedom on and meets the table without a step.
_T_CRITICAL = (
    12.706205,
    4.302653,
    3.182446,
    2.776445,
    2.570582,
    2.446912,
    2.364624,
    2.306004,
    2.262157,
    2.228139,
    2.200985,
    2.178813,
    2.160369,
    2.144787,
    2.131450,
    2.119905,
    2.109816,
    2.100922,
    2.093024,
    2.085963,
    2.079614,
    2.073873,
    2.068658,
    2.063899,
    2.059539,
    2.055529,
    2.051831,
    2.048407,
    2.045230,
    2.042272,
)
_NORMAL_CRITICAL = 1.959964

_REPEATS_KEYS = frozenset({"key", "reduce", "spread", "members"})
_SPREAD_KEYS = ("n", "mean", "sd", "min", "max")
_MEMBER_KEYS = (
    "trial_number",
    "repeat",
    "metric",
    "generation_id",
    "attempt_id",
    "trial_dir",
    "objective_provenance",
    "trainer_input",
    "constraints",
    "observed",
)


class RepeatSpread(TypedDict):
    """Sample statistics of one group's member metrics."""

    n: int
    mean: float
    sd: float
    min: float
    max: float


class RepeatMember(TypedDict):
    """One trial of a winning group, with the evidence identity it was ranked on."""

    trial_number: int
    repeat: RepeatValue
    metric: float
    generation_id: str
    attempt_id: str
    # The trial directory's name inside its phase, the one the attempt ran in.
    trial_dir: str
    objective_provenance: JsonObject
    trainer_input: JsonObject
    constraints: dict[str, float]
    observed: dict[str, float]


class RepeatsRecord(TypedDict):
    """The ``repeats`` block of a repeats-phase winner."""

    key: str
    reduce: ReduceName
    spread: RepeatSpread
    members: list[RepeatMember]


class RepeatsSummary(TypedDict):
    """String-free projection of a ``repeats`` block for agent-visible payloads."""

    reduce: ReduceName
    n: int
    mean: float
    sd: float
    min: float
    max: float
    member_trials: list[int]


@dataclass(frozen=True)
class RepeatAxis:
    """The repeat axis of one phase, as selection and the trial CSV read it.

    ``slot_size`` is the repeat count for seeded random, whose draws are keyed
    by configuration slot, and ``None`` for grid, whose cells are unique.
    """

    key: str
    values: tuple[RepeatValue, ...]
    reduce: ReduceName
    slot_size: int | None

    def index_of(self, value: object) -> int | None:
        """Return the position of a recorded repeat value on the axis.

        :param object value: The repeat param a trial recorded.
        :return int | None: Its index in ``values``, or ``None`` when it is not one of them.
        """
        return next((index for index, item in enumerate(self.values) if item == value), None)


@dataclass(frozen=True)
class RankedGroup:
    """One complete repeat group as selection ranked it."""

    numbers: tuple[int, ...]
    params: Mapping[str, object]
    reduce: ReduceName
    aggregate: float
    spread: RepeatSpread

    @property
    def representative(self) -> int:
        """Return the highest member trial number, which names the group.

        :return int: The last member's trial number.
        """
        return self.numbers[-1]


@dataclass(frozen=True)
class NoiseBand:
    """Run-to-run spread pooled over the configurations one selection ranked, for comparing means.

    ``pooled_sd`` is the square root of the configurations' sample variances weighted by each
    configuration's ``n - 1``, and ``df``, the sum of those weights, is its degrees of freedom.
    Pooling assumes run-to-run noise is about the same size at every configuration in the phase;
    it then gives one estimate on ``df`` degrees of freedom instead of one per group of two or
    three seeds. A configuration that several seeded-random slots drew ran each seed once per
    slot, and those are readings of one configuration-seed pair, not further seeds: its variance
    is the mean of its slots' and it adds ``n - 1`` once, so a deterministic trainer's identical
    repeat leaves the band unchanged and a nondeterministic one's never adds degrees of freedom.
    """

    pooled_sd: float
    df: int

    def standard_error(self, first: RankedGroup, second: RankedGroup) -> float:
        """Return the standard error of the difference between two group means.

        :param RankedGroup first: One ranked group.
        :param RankedGroup second: Another ranked group.
        :return float: ``pooled_sd * sqrt(1/n_first + 1/n_second)``.
        """
        return self.pooled_sd * math.sqrt(1 / first.spread["n"] + 1 / second.spread["n"])

    def threshold(self, first: RankedGroup, second: RankedGroup) -> float:
        """Return the largest gap between two group means that the noise explains.

        :param RankedGroup first: One ranked group.
        :param RankedGroup second: Another ranked group.
        :return float: The two-sided 5% Student-t critical value at ``df`` times
            :meth:`standard_error`.
        """
        return t_critical(self.df) * self.standard_error(first, second)

    def within(self, winner: RankedGroup, other: RankedGroup) -> bool:
        """Say whether two group means differ by no more than the noise explains.

        :param RankedGroup winner: The winning group.
        :param RankedGroup other: Another ranked group.
        :return bool: Whether the gap is at most :meth:`threshold`.
        """
        return abs(winner.aggregate - other.aggregate) <= self.threshold(winner, other)


@dataclass(frozen=True)
class EvidenceMember:
    """One trial whose evidence backs a winner's published result."""

    trial_number: int
    generation_id: str
    attempt_id: str
    trial_dir: str
    metric: float
    objective_provenance: Mapping[str, object]
    trainer_input: Mapping[str, object]
    constraints: Mapping[str, float]


class EvidenceSource(Protocol):
    """A selected trial or winner whose evidence members can be enumerated."""

    @property
    def trial_number(self) -> int:
        """Trial number of the scalar source trial."""
        ...

    @property
    def generation_id(self) -> str | None:
        """Generation that ran the scalar source trial."""
        ...

    @property
    def attempt_id(self) -> str | None:
        """Attempt that ran the scalar source trial."""
        ...

    @property
    def trial_dir(self) -> str | None:
        """Name of the trial directory the scalar source trial ran in."""
        ...

    @property
    def metric(self) -> float:
        """Published metric value."""
        ...

    @property
    def objective_provenance(self) -> Mapping[str, object] | None:
        """Frozen objective provenance of the scalar source trial."""
        ...

    @property
    def trainer_input(self) -> Mapping[str, object] | None:
        """Generated-input identity of the scalar source trial."""
        ...

    @property
    def constraints(self) -> Mapping[str, float]:
        """Constraint readings of the scalar source trial."""
        ...

    @property
    def repeats(self) -> RepeatsRecord | None:
        """The ``repeats`` block, or ``None`` for a phase without repeats."""
        ...


def repeat_axis(phase: Phase) -> RepeatAxis | None:
    """Return a phase's repeat axis, or ``None`` for a phase without repeats.

    :return RepeatAxis | None: The axis, slotted by repeat count under seeded random.
    """
    return _axis(phase.repeats, phase.sampler.type)


def recorded_repeat_axis(record: PhaseIdentityRecord) -> RepeatAxis | None:
    """Return the repeat axis a study recorded, whatever the config's phase says now.

    A renamed or changed phase no longer supplies the grouping its study's trials ran under,
    so a projection of those trials reads it from the study's identity record.

    :param PhaseIdentityRecord record: The study's identity record.
    :raises pydantic.ValidationError: The record holds an invalid sampler or repeats block.
    :return RepeatAxis | None: The recorded axis, or ``None`` for a phase without repeats.
    """
    from phasesweep.config.search import Repeats, Sampler

    phase = record["payload"].get("phase")
    if not isinstance(phase, dict) or phase.get("repeats") is None:
        return None
    sampler = Sampler.model_validate(phase.get("sampler"))
    return _axis(Repeats.model_validate(phase["repeats"]), sampler.type)


def _axis(repeats: Repeats | None, sampler_type: str) -> RepeatAxis | None:
    """Build a repeat axis from a repeats block and the sampler that draws it.

    :param Repeats | None repeats: The repeats block, or ``None`` without repeats.
    :param str sampler_type: The phase's sampler type.
    :return RepeatAxis | None: The axis, slotted by repeat count under seeded random.
    """
    if repeats is None:
        return None
    return RepeatAxis(
        key=repeats.key,
        values=tuple(repeats.values),
        reduce=repeats.reduce,
        slot_size=len(repeats.values) if sampler_type == "random" else None,
    )


def group_key(position: int, params: Mapping[str, object], axis: RepeatAxis) -> str:
    """Return the key that groups a trial with the other repeats of its configuration.

    The key is the params without the repeat key, plus the configuration slot
    for seeded random, so two slots that drew the same params stay separate
    groups and a complete group never gains a member. The slot comes from the
    trial's draw position (:func:`phasesweep.engine.optuna._draw_positions`),
    so a rerun lands in its source's slot.

    :param int position: The trial's draw position.
    :param Mapping[str, object] params: The trial's recorded params.
    :param RepeatAxis axis: The phase's repeat axis.
    :return str: Canonical JSON of the slot and the remaining params.
    """
    slot = None if axis.slot_size is None else position // axis.slot_size
    rest = {name: value for name, value in params.items() if name != axis.key}
    return json.dumps([slot, rest], sort_keys=True, separators=(",", ":"))


def group_labels_for(trials: Sequence[FrozenTrial], axis: RepeatAxis | None) -> dict[int, int]:
    """Label repeat groups by their highest trial number, keeping reruns in their source slots.

    Trials without a sampled repeat key have no group label.

    :param Sequence[FrozenTrial] trials: Trials from one phase study.
    :param RepeatAxis | None axis: Configured repeat axis, or ``None`` without repeats.
    :return dict[int, int]: Group label by trial number; empty without a repeat axis.
    """
    from phasesweep.engine.optuna import _draw_positions

    positions = _draw_positions(trials)
    if axis is None:
        return {}
    keyed = {
        trial.number: group_key(positions[trial.number], trial.params, axis)
        for trial in trials
        if axis.key in trial.params
    }
    last: dict[str, int] = {}
    for number, key in keyed.items():
        last[key] = max(last.get(key, number), number)
    return {number: last[key] for number, key in keyed.items()}


def standing_repeat_attempts(trials: Sequence[FrozenTrial]) -> list[FrozenTrial]:
    """Choose one reading's representative per draw for repeat ranking and reporting.

    A measurement recovered by a re-read still stands when a later retry did not measure.
    When several attempts measured a draw, the last measurement stands.

    :param Sequence[FrozenTrial] trials: One study's trials in trial-number order.
    :return list[FrozenTrial]: One representative per draw with a non-interrupted attempt.
    """
    from phasesweep.engine.optuna import _draw_positions

    positions = _draw_positions(trials)
    standing = {
        positions[trial.number]: trial for trial in _unreplaced_attempts(trials, interrupted=False)
    }
    for trial in trials:
        if trial.state == TrialState.COMPLETE:
            standing[positions[trial.number]] = trial
    return list(standing.values())


def configuration_slot(
    position: int, params: Mapping[str, object], axis: RepeatAxis | None
) -> tuple[str, str] | None:
    """Key params by the configuration they measure and the slot they fill in it.

    Without a repeat axis a configuration is its params, with one slot: every attempt at
    those params, a retried grid cell or a fixed configuration's next attempt, measures the
    same thing. With one, the configuration is the repeat group (:func:`group_key`) and each
    repeat value is a slot.

    :param int position: The trial's draw position; a grid cell's is ignored, because only
        seeded random keys its groups by position.
    :param Mapping[str, object] params: Recorded params, or a grid cell.
    :param RepeatAxis | None axis: Configured repeat axis, or ``None`` without repeats.
    :return tuple[str, str] | None: ``(configuration, slot)``, or ``None`` for params that
        never recorded the repeat key.
    """
    if axis is None:
        key = json.dumps(dict(params), sort_keys=True)
        return key, key
    if axis.key not in params:
        return None
    return group_key(position, params, axis), json.dumps(params[axis.key])


def configuration_slots(
    trials: Sequence[FrozenTrial], axis: RepeatAxis | None
) -> dict[int, tuple[str, str]]:
    """Key each trial by the configuration it measures and the slot it fills in it.

    :param Sequence[FrozenTrial] trials: Every trial of one phase study.
    :param RepeatAxis | None axis: Configured repeat axis, or ``None`` without repeats.
    :return dict[int, tuple[str, str]]: :func:`configuration_slot` keys by trial number,
        leaving out trials that never recorded the repeat key.
    """
    from phasesweep.engine.optuna import _draw_positions

    positions = _draw_positions(trials)
    slots: dict[int, tuple[str, str]] = {}
    for trial in trials:
        keys = configuration_slot(positions[trial.number], trial.params, axis)
        if keys is not None:
            slots[trial.number] = keys
    return slots


def reduce_values(values: Sequence[float], reduce: ReduceName) -> float:
    """Combine member metrics into the value a group ranks by.

    :param Sequence[float] values: Member metrics in ascending trial-number order.
    :param ReduceName reduce: The configured reducer.
    :return float: Their mean or median.
    """
    if reduce == "mean":
        return statistics.fmean(values)
    return float(statistics.median(values))


def spread(values: Sequence[float]) -> RepeatSpread:
    """Summarize member metrics with their count, mean, sample SD, and range.

    :param Sequence[float] values: At least two member metrics, in ascending trial-number order.
    :return RepeatSpread: The statistics.
    """
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def ranked_group(
    members: Sequence[tuple[int, float]],
    params: Mapping[str, object],
    reduce: ReduceName,
) -> RankedGroup:
    """Build a ranked group from its members' trial numbers and metrics.

    :param Sequence[tuple[int, float]] members: ``(trial_number, metric)`` pairs.
    :param Mapping[str, object] params: The configuration's params without the repeat key.
    :param ReduceName reduce: The configured reducer.
    :return RankedGroup: The group with its aggregate and spread.
    """
    ordered = sorted(members)
    values = [value for _, value in ordered]
    return RankedGroup(
        numbers=tuple(number for number, _ in ordered),
        params=dict(params),
        reduce=reduce,
        aggregate=reduce_values(values, reduce),
        spread=spread(values),
    )


def t_critical(df: int) -> float:
    """Return the two-sided 5% critical value of Student's t.

    :param int df: Degrees of freedom, at least 1.
    :raises ValueError: ``df`` is below 1, which no ranked group of two or more members gives.
    :return float: The tabulated value for 1 to 30 degrees of freedom; above, the normal value
        ``z`` plus the first correction, ``z + (z**3 + z) / (4 * df)``, which tends to ``z``.
    """
    if df < 1:
        raise ValueError(f"Student's t needs at least one degree of freedom, not {df}")
    if df <= len(_T_CRITICAL):
        return _T_CRITICAL[df - 1]
    z = _NORMAL_CRITICAL
    return z + (z**3 + z) / (4 * df)


def noise_band(groups: Sequence[RankedGroup]) -> NoiseBand | None:
    """Pool the run-to-run spread of every configuration one selection ranked.

    The band compares group means: a median's sampling spread depends on the distribution
    of the member metrics, which two or three seeds cannot show, so groups ranked by their
    median get no band. Groups with equal params are slots of one configuration and count
    its seeds once (:class:`NoiseBand`); every complete group holds one member per repeat value.

    :param Sequence[RankedGroup] groups: Every complete group of the ranked population.
    :raises ValueError: ``groups`` is empty.
    :return NoiseBand | None: The pooled spread, or ``None`` for groups ranked by median.
    """
    if not groups:
        raise ValueError("a noise band needs at least one ranked group")
    if any(group.reduce != "mean" for group in groups):
        return None
    configurations: dict[str, list[RankedGroup]] = {}
    for group in groups:
        key = json.dumps(dict(group.params), sort_keys=True)
        configurations.setdefault(key, []).append(group)
    df = 0
    pooled = 0.0
    for slots in configurations.values():
        weight = slots[0].spread["n"] - 1
        df += weight
        pooled += weight * statistics.fmean(slot.spread["sd"] ** 2 for slot in slots)
    return NoiseBand(pooled_sd=math.sqrt(pooled / df), df=df)


class TieGroupComparison(TypedDict):
    """One configuration compared with the selected repeat group.

    ``combined_se`` and ``threshold`` are ``None`` for groups ranked by median, which have no
    noise band and tie only exactly, at ``gap`` 0.
    """

    trial_number: int
    params: JsonObject
    gap: float
    combined_se: float | None
    threshold: float | None


def tie_group_comparisons(
    winner: RankedGroup, groups: Sequence[RankedGroup]
) -> list[TieGroupComparison]:
    """Describe the other configurations that tie the winner: within its noise band, or exactly.

    The selection advisory, the persisted confound tie check and the reads all take the tie set
    from here, so a recorded ``within_noise`` always names groups this returns.

    :param RankedGroup winner: Selected repeat group.
    :param Sequence[RankedGroup] groups: Every group of the same ranked population, which the
        band pools (:func:`noise_band`).
    :return list[TieGroupComparison]: Parameters, objective gap, standard error of the difference
        and threshold for each overlap; for groups ranked by median, which have no band, each
        group whose median equals the winner's, without the two band fields.
    """
    band = noise_band(groups)
    if band is None:
        return [
            {
                "trial_number": group.representative,
                "params": json_object(group.params),
                "gap": 0.0,
                "combined_se": None,
                "threshold": None,
            }
            for group in groups
            if dict(group.params) != dict(winner.params) and group.aggregate == winner.aggregate
        ]
    return [
        {
            "trial_number": group.representative,
            "params": json_object(group.params),
            "gap": abs(group.aggregate - winner.aggregate),
            "combined_se": band.standard_error(winner, group),
            "threshold": band.threshold(winner, group),
        }
        for group in groups
        if dict(group.params) != dict(winner.params) and band.within(winner, group)
    ]


def observed_means(members: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Average each report-only value over the members that recorded it.

    :param Sequence[Mapping[str, float]] members: Each member's observed values.
    :return dict[str, float]: Mean value by observation name, sorted by name.
    """
    names = sorted({name for observed in members for name in observed})
    return {
        name: statistics.fmean(observed[name] for observed in members if name in observed)
        for name in names
    }


def _finite_number(value: object, *, label: str) -> float:
    """Validate a finite JSON number.

    :param object value: Parsed value.
    :param str label: Field name for the diagnostic.
    :raises ValueError: The value is not representable as a finite float.
    :return float: The value as a float.
    """
    try:
        if not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"repeats {label} is not a finite number")


def _repeat_value(value: object) -> RepeatValue:
    """Validate one recorded repeat value.

    :param object value: Parsed value.
    :raises ValueError: The value is not a JSON scalar, or is a non-finite float.
    :return RepeatValue: The value.
    """
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("repeats member repeat value is not a finite JSON scalar")


def _validate_member(data: object) -> RepeatMember:
    """Validate one member record of a ``repeats`` block.

    :param object data: Parsed member record.
    :raises ValueError: A key is missing or extra, or a field is malformed.
    :return RepeatMember: The member, rebuilt from plain values.
    """
    if not isinstance(data, Mapping) or set(data) != set(_MEMBER_KEYS):
        raise ValueError(f"repeats member must have exactly {', '.join(_MEMBER_KEYS)}")
    number = data["trial_number"]
    if type(number) is not int or number < 0:
        raise ValueError("repeats member trial_number is not a trial number")
    constraints = data["constraints"]
    if not isinstance(constraints, Mapping):
        raise ValueError("repeats member constraints is not a mapping")
    try:
        provenance = json_object(data["objective_provenance"])
        trainer_input = json_object(data["trainer_input"])
        observed = _validate_observed_block(data["observed"])
    except ValueError as exc:
        raise ValueError(f"repeats member {number} is malformed: {exc}") from exc
    return {
        "trial_number": number,
        "repeat": _repeat_value(data["repeat"]),
        "metric": _finite_number(data["metric"], label="member metric"),
        "generation_id": nonempty_text(data["generation_id"], label="repeats member generation_id"),
        "attempt_id": nonempty_text(data["attempt_id"], label="repeats member attempt_id"),
        "trial_dir": _valid_trial_dir_name(data["trial_dir"], label="repeats member trial_dir"),
        "objective_provenance": provenance,
        "trainer_input": trainer_input,
        "constraints": {
            nonempty_text(name, label="repeats member constraint name"): _finite_number(
                value, label="member constraint value"
            )
            for name, value in constraints.items()
        },
        "observed": observed,
    }


def _representative_fields(member: RepeatMember) -> dict[str, object]:
    """Return the scalar winner fields that describe a group's highest-numbered member.

    :param RepeatMember member: The group's last member.
    :return dict[str, object]: Winner field name to the value the member requires.
    """
    return {
        "trial_number": member["trial_number"],
        "generation_id": member["generation_id"],
        "attempt_id": member["attempt_id"],
        "trial_dir": member["trial_dir"],
        "objective_provenance": member["objective_provenance"],
        "trainer_input": member["trainer_input"],
        "constraints": member["constraints"],
    }


def _validate_spread(data: object) -> RepeatSpread:
    """Validate a recorded ``spread`` mapping.

    :param object data: Parsed spread.
    :raises ValueError: A key is missing or extra, or a value is malformed.
    :return RepeatSpread: The spread, rebuilt from plain values.
    """
    if not isinstance(data, Mapping) or set(data) != set(_SPREAD_KEYS):
        raise ValueError(f"repeats spread must have exactly {', '.join(_SPREAD_KEYS)}")
    count = data["n"]
    if type(count) is not int:
        raise ValueError("repeats spread n is not an integer")
    return {
        "n": count,
        "mean": _finite_number(data["mean"], label="spread mean"),
        "sd": _finite_number(data["sd"], label="spread sd"),
        "min": _finite_number(data["min"], label="spread min"),
        "max": _finite_number(data["max"], label="spread max"),
    }


def _validate_repeats_block(
    payload: Mapping[str, object],
    *,
    metric_value: float,
    ranked_groups: Sequence[Sequence[int]] | None,
) -> RepeatsRecord | None:
    """Validate a repeat-group record against its winner and ranked confound population.

    Scalar identity fields must match the highest-numbered member. Recompute the
    aggregate metric, spread, and observations, and require membership in the
    confound block's ranked groups.

    :param Mapping[str, object] payload: Decoded winner payload holding ``repeats``.
    :param float metric_value: The winner's published metric value.
    :param Sequence[Sequence[int]] | None ranked_groups: ``ranked_groups`` of the
        winner's validated confound block.
    :raises ValueError: The block is absent or malformed, its members are not
        ascending with distinct repeat values, the last member disagrees with
        the scalar winner fields, a recomputed value differs from the recorded
        one, the repeat key appears in the winner's params or overrides, or the
        block and the confound block disagree on whether and which group ranked.
    :return RepeatsRecord | None: The validated block, or ``None`` for a phase
        without repeats.
    """
    if "repeats" not in payload:
        raise ValueError("repeats block is missing")
    data = payload["repeats"]
    if data is None:
        if ranked_groups is not None:
            raise ValueError("repeats block is null though the confound block ranked repeat groups")
        return None
    if not isinstance(data, Mapping) or set(data) != _REPEATS_KEYS:
        raise ValueError("repeats block must have exactly key, reduce, spread and members")
    key = nonempty_text(data["key"], label="repeats key")
    reduce = data["reduce"]
    if reduce not in REDUCERS:
        raise ValueError(f"repeats reduce is not one of {', '.join(REDUCERS)}")
    raw_members = data["members"]
    if not isinstance(raw_members, list) or len(raw_members) < 2:
        raise ValueError("repeats members is not a list of at least two trials")
    members = [_validate_member(member) for member in raw_members]
    numbers = [member["trial_number"] for member in members]
    if numbers != sorted(set(numbers)):
        raise ValueError("repeats members are not ascending and distinct")
    if ranked_groups is None or numbers not in [list(group) for group in ranked_groups]:
        raise ValueError("repeats members are not one of the confound block's ranked groups")
    for index, member in enumerate(members):
        if any(member["repeat"] == earlier["repeat"] for earlier in members[:index]):
            raise ValueError("repeats members repeat a repeat value")
    for field, value in _representative_fields(members[-1]).items():
        if payload.get(field) != value:
            raise ValueError(f"repeats last member disagrees with the winner's {field}")
    values = [member["metric"] for member in members]
    if reduce_values(values, reduce) != metric_value:
        raise ValueError(f"repeats {reduce} of the member metrics differs from the winner's metric")
    recomputed = spread(values)
    if _validate_spread(data["spread"]) != recomputed:
        raise ValueError("repeats spread differs from what its members recompute to")
    if payload.get("observed") != observed_means([member["observed"] for member in members]):
        raise ValueError("repeats observed means differ from the winner's observed values")
    for field in ("params", "effective_overrides"):
        block = payload.get(field)
        if isinstance(block, Mapping) and key in block:
            raise ValueError(f"repeats key {key!r} appears in the winner's {field}")
    return {"key": key, "reduce": reduce, "spread": recomputed, "members": members}


def _scalar_identity(value: RepeatValue) -> tuple[type, RepeatValue]:
    """Return a repeat value paired with its type, so ``1``, ``1.0`` and ``True`` stay distinct.

    :param RepeatValue value: One repeat value.
    :return tuple[type, RepeatValue]: The value's type and the value.
    """
    return (type(value), value)


def _check_repeats_axis(record: RepeatsRecord | None, configured: Repeats | None) -> None:
    """Match a validated group to its configured repeat key, reducer, and values.

    Require every configured repeat value exactly once.

    :param RepeatsRecord | None record: The block :func:`_validate_repeats_block` returned.
    :param Repeats | None configured: The phase's configured ``repeats``, or ``None``.
    :raises ValueError: The winner has a block and the phase configures none, or the
        reverse, or the block's key, reducer, member count or repeat values differ
        from the configured ones.
    """
    if record is None and configured is None:
        return
    if configured is None:
        raise ValueError("the winner records repeats but the phase configures none")
    if record is None:
        raise ValueError("the winner records no repeats but the phase configures them")
    if record["key"] != configured.key:
        raise ValueError(
            f"repeats key {record['key']!r} is not the configured repeats.key {configured.key!r}"
        )
    if record["reduce"] != configured.reduce:
        raise ValueError(
            f"repeats reduce {record['reduce']!r} is not the configured "
            f"repeats.reduce {configured.reduce!r}"
        )
    recorded = [_scalar_identity(member["repeat"]) for member in record["members"]]
    if len(recorded) != len(configured.values):
        raise ValueError(
            f"repeats has {len(recorded)} members but repeats.values configures "
            f"{len(configured.values)}"
        )
    if Counter(recorded) != Counter(_scalar_identity(value) for value in configured.values):
        raise ValueError("repeats member values are not the configured repeats.values")


def _repeats_summary(record: RepeatsRecord) -> RepeatsSummary:
    """Project a validated block onto the enums and numbers agents may see.

    The repeat key and its values are config-authored, so the projection keeps
    only the reducer, the spread, and the member trial numbers.

    :param RepeatsRecord record: A validated ``repeats`` block.
    :return RepeatsSummary: The string-free summary.
    """
    return {
        "reduce": record["reduce"],
        **record["spread"],
        "member_trials": [member["trial_number"] for member in record["members"]],
    }


def evidence_members(source: EvidenceSource) -> list[EvidenceMember]:
    """List the trials whose evidence backs a winner's published result.

    One path for every winner: a phase without repeats yields its single
    scalar source trial, and a repeats phase yields every member of the group.

    :param EvidenceSource source: A selected trial or a winner.
    :raises ValueError: A winner without repeats carries no execution identity
        or provenance, which only the never-persisted dry-run placeholder lacks.
    :return list[EvidenceMember]: The members in ascending trial-number order.
    """
    record = source.repeats
    if record is not None:
        return [
            EvidenceMember(
                trial_number=member["trial_number"],
                generation_id=member["generation_id"],
                attempt_id=member["attempt_id"],
                trial_dir=member["trial_dir"],
                metric=member["metric"],
                objective_provenance=member["objective_provenance"],
                trainer_input=member["trainer_input"],
                constraints=member["constraints"],
            )
            for member in record["members"]
        ]
    generation_id, attempt_id = source.generation_id, source.attempt_id
    provenance, trainer_input = source.objective_provenance, source.trainer_input
    trial_dir = source.trial_dir
    if (
        generation_id is None
        or attempt_id is None
        or trial_dir is None
        or provenance is None
        or trainer_input is None
    ):
        raise ValueError("a winner without execution identity has no evidence to verify")
    return [
        EvidenceMember(
            trial_number=source.trial_number,
            generation_id=generation_id,
            attempt_id=attempt_id,
            trial_dir=trial_dir,
            metric=source.metric,
            objective_provenance=provenance,
            trainer_input=trainer_input,
            constraints=source.constraints,
        )
    ]
