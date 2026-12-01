"""Repeat groups: how a repeats phase groups, reduces, and records its trials."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict, get_args

from optuna.trial import TrialState

from phasesweep.engine.paths import _parse_trial_dir_name
from phasesweep.engine.state import (
    PhaseIdentityRecord,
    _unreplaced_attempts,
    _validate_observed_block,
)
from phasesweep.runtime.json import JsonObject, float_or_none, json_object, nonempty_text

if TYPE_CHECKING:
    from optuna.trial import FrozenTrial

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
    """The repeat axis of one phase, with ``slot_size`` the repeat count for seeded random only."""

    key: str
    values: tuple[RepeatValue, ...]
    reduce: ReduceName
    slot_size: int | None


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
    """Run-to-run spread pooled across ranked configurations, assuming similar noise at each."""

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


def recorded_repeat_axis(record: PhaseIdentityRecord) -> RepeatAxis | None:
    """Return the repeat axis a study recorded, whatever the config's phase says now.

    :param PhaseIdentityRecord record: The study's identity record.
    :raises pydantic.ValidationError: The record holds an invalid sampler or repeats block.
    :return RepeatAxis | None: The recorded axis, or ``None`` without repeats.
    """
    from phasesweep.config.search import Repeats, Sampler

    phase = record["payload"].get("phase")
    if not isinstance(phase, dict) or phase.get("repeats") is None:
        return None
    sampler = Sampler.model_validate(phase.get("sampler"))
    return repeat_axis(Repeats.model_validate(phase["repeats"]), sampler.type)


def repeat_axis(repeats: Repeats | None, sampler_type: str) -> RepeatAxis | None:
    """Build a phase's repeat axis from its repeats block and the sampler that draws it.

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

    Seeded random adds the configuration slot to the key so two slots that drew the same params
    stay separate groups.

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
    """Choose one representative attempt per draw for repeat ranking and reporting.

    A measurement recovered by a re-read stands over a later retry that did not measure.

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


def configuration_slots(
    trials: Sequence[FrozenTrial], axis: RepeatAxis | None
) -> dict[int, tuple[str, str]]:
    """Key each trial by the configuration it measures and the slot it fills in it.

    :param Sequence[FrozenTrial] trials: Every trial of one phase study.
    :param RepeatAxis | None axis: Configured repeat axis, or ``None`` without repeats.
    :return dict[int, tuple[str, str]]: ``(configuration, slot)`` by trial number.
    """
    from phasesweep.engine.optuna import _draw_positions

    positions = _draw_positions(trials)
    slots: dict[int, tuple[str, str]] = {}
    for trial in trials:
        if axis is None:
            key = json.dumps(dict(trial.params), sort_keys=True)
            slots[trial.number] = key, key
        elif axis.key in trial.params:
            configuration = group_key(positions[trial.number], trial.params, axis)
            slots[trial.number] = configuration, json.dumps(trial.params[axis.key])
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
    :raises ValueError: ``df`` is below 1.
    :return float: The tabulated value up to 30 degrees of freedom, a normal approximation above.
    """
    if df < 1:
        raise ValueError(f"Student's t needs at least one degree of freedom, not {df}")
    if df <= len(_T_CRITICAL):
        return _T_CRITICAL[df - 1]
    z = _NORMAL_CRITICAL
    return z + (z**3 + z) / (4 * df)


def noise_band(groups: Sequence[RankedGroup]) -> NoiseBand | None:
    """Pool the run-to-run spread of every configuration one selection ranked.

    Groups ranked by median get no band, since a median's spread needs more seeds than a group has.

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
    """One configuration compared with the selected repeat group, without a band for medians."""

    trial_number: int
    params: JsonObject
    gap: float
    combined_se: float | None
    threshold: float | None


def tie_group_comparisons(
    winner: RankedGroup, groups: Sequence[RankedGroup]
) -> list[TieGroupComparison]:
    """Describe the other configurations that tie the winner: within its noise band, or exactly.

    :param RankedGroup winner: Selected repeat group.
    :param Sequence[RankedGroup] groups: Every group of the same ranked population.
    :return list[TieGroupComparison]: One comparison per tied group; band fields are ``None``
        for groups ranked by median.
    """
    band = noise_band(groups)
    return [
        {
            "trial_number": group.representative,
            "params": json_object(group.params),
            "gap": abs(group.aggregate - winner.aggregate),
            "combined_se": None if band is None else band.standard_error(winner, group),
            "threshold": None if band is None else band.threshold(winner, group),
        }
        for group in groups
        if dict(group.params) != dict(winner.params)
        and (group.aggregate == winner.aggregate if band is None else band.within(winner, group))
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
    number = float_or_none(value)
    if number is None or not math.isfinite(number):
        raise ValueError(f"repeats {label} is not a finite number")
    return number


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
    repeat = data["repeat"]
    if not (
        repeat is None
        or isinstance(repeat, str | bool | int)
        or (isinstance(repeat, float) and math.isfinite(repeat))
    ):
        raise ValueError("repeats member repeat value is not a finite JSON scalar")
    try:
        provenance = json_object(data["objective_provenance"])
        trainer_input = json_object(data["trainer_input"])
        observed = _validate_observed_block(data["observed"])
    except ValueError as exc:
        raise ValueError(f"repeats member {number} is malformed: {exc}") from exc
    return {
        "trial_number": number,
        "repeat": repeat,
        "metric": _finite_number(data["metric"], label="member metric"),
        "generation_id": nonempty_text(data["generation_id"], label="repeats member generation_id"),
        "attempt_id": nonempty_text(data["attempt_id"], label="repeats member attempt_id"),
        "trial_dir": _parse_trial_dir_name(data["trial_dir"], label="repeats member trial_dir")[0],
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


def _validate_repeats_block(
    payload: Mapping[str, object],
    *,
    metric_value: float,
    ranked_groups: Sequence[Sequence[int]] | None,
) -> RepeatsRecord | None:
    """Validate a repeat-group record against its winner and ranked confound population.

    :param Mapping[str, object] payload: Decoded winner payload holding ``repeats``.
    :param float metric_value: The winner's published metric value.
    :param Sequence[Sequence[int]] | None ranked_groups: The confound block's ``ranked_groups``.
    :raises ValueError: The block is missing, malformed, or inconsistent with the winner.
    :return RepeatsRecord | None: The validated block, or ``None`` without repeats.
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
    last: Mapping[str, object] = members[-1]
    for field in _MEMBER_KEYS:
        if field not in ("repeat", "metric", "observed") and payload.get(field) != last[field]:
            raise ValueError(f"repeats last member disagrees with the winner's {field}")
    values = [member["metric"] for member in members]
    if reduce_values(values, reduce) != metric_value:
        raise ValueError(f"repeats {reduce} of the member metrics differs from the winner's metric")
    recomputed = spread(values)
    if data["spread"] != recomputed:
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

    :param RepeatsRecord | None record: The validated block.
    :param Repeats | None configured: The phase's configured ``repeats``.
    :raises ValueError: The record and the configuration disagree on repeats.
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

    The repeat key and its values are config-authored, so they stay out of the projection.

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

    :param EvidenceSource source: A selected trial or a winner.
    :raises ValueError: A winner without repeats lacks execution identity or provenance.
    :return list[EvidenceMember]: The members, in ascending trial-number order.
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
