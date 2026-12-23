"""Advisory confound verdicts over a phase's ranked population.

Verdicts are frozen at selection, so readers validate the block's shape and never re-judge one.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Literal, NamedTuple, TypeAlias, TypedDict, get_args

import optuna

from phasesweep.engine.code_state import (
    CodeState,
    CodeStateGroup,
    checked_code_state,
    code_states_text,
    group_code_states,
    trial_code_state,
)
from phasesweep.engine.fingerprints import capped_listing
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.repeats import (
    NoiseBand,
    RankedGroup,
    RepeatAxis,
    configuration_key,
    configuration_slots,
    noise_band,
    tie_group_comparisons,
)
from phasesweep.engine.state import _unreplaced_attempts
from phasesweep.errors import STORAGE_NULL_KEEPS_NOTHING
from phasesweep.evidence.models import (
    POSITIONED_EXTRACTOR_KINDS,
    best_value_position_reason,
    no_position_reason,
)
from phasesweep.formats import CONFOUND_SCHEMA_VERSION
from phasesweep.runtime.json import json_path, number_or_none, versioned_object
from phasesweep.runtime.terminal import (
    numbered,
    objective_text,
    param_facts,
    param_text,
    plural,
)

ConfoundVerdict = Literal["ok", "heterogeneous", "n/a"]
"""Outcome of one check; ``n/a`` means *not checked*, never *clean*."""

CONFOUND_VERDICTS: tuple[ConfoundVerdict, ...] = get_args(ConfoundVerdict)

CheckedVerdict = Literal["ok", "heterogeneous"]
"""The verdict of a check that ran."""

ConfoundCheck = Literal["evaluation_point", "survivorship", "tie", "code_revision"]
"""One comparability dimension, in the order every surface reports them."""

CONFOUND_CHECKS: tuple[ConfoundCheck, ...] = get_args(ConfoundCheck)


class PositionGroup(TypedDict):
    """Ranked trials whose objectives were measured at one evaluation position."""

    value: int | float
    trials: list[int]


class EvaluationDetail(TypedDict):
    """Every ranked objective's position on the one axis they declared, ascending."""

    axis: str
    values: list[PositionGroup]


class SurvivorshipDetail(TypedDict):
    """How the configurations the phase tried ended.

    ``failed_trials`` holds each failed configuration's latest failed attempt.
    """

    ranked: int
    infeasible: int
    failed: int
    failed_trials: list[int]


class TieDetail(TypedDict):
    """Units that tied the winner exactly, repeat groups within noise of it, and repeated runs.

    The three noise fields are ``None`` when no band was judged: single trials, or median ranking.
    ``repeated_configurations`` counts the configurations more than one ranked trial measured
    in a phase without repeats, and is ``None`` in a repeats phase. The four fields after it
    are ``None`` unless the winner's configuration or the runner-up's is one of them: the two
    trials of that configuration whose values differ most, that difference, the best trial of
    the best configuration other than the winner's, and the winner's lead over it.
    """

    tied_trials: list[int]
    within_noise: list[int] | None
    pooled_sd: float | None
    df: int | None
    repeated_configurations: int | None
    widest_repeat: list[int] | None
    widest_difference: float | None
    runner_up: int | None
    lead: float | None


class _RepeatSpread(NamedTuple):
    """How far apart runs of the winner's or the runner-up's configuration scored, beside the winner's lead."""

    pair: list[int]
    difference: float
    runner_up: int
    lead: float


class CodeRevisionDetail(TypedDict):
    """Every code state that may have trained a ranked trial, ordered by its first ranked trial."""

    states: list[CodeStateGroup]


class NotChecked(TypedDict):
    """A check that could not run, and why."""

    verdict: Literal["n/a"]
    reason: str


class EvaluationChecked(TypedDict):
    """A checked ``evaluation_point`` record."""

    verdict: CheckedVerdict
    detail: EvaluationDetail


class SurvivorshipCheck(TypedDict):
    """The ``survivorship`` record, which always runs."""

    verdict: CheckedVerdict
    detail: SurvivorshipDetail


class TieChecked(TypedDict):
    """A checked ``tie`` record."""

    verdict: CheckedVerdict
    detail: TieDetail


class CodeRevisionChecked(TypedDict):
    """A checked ``code_revision`` record."""

    verdict: CheckedVerdict
    detail: CodeRevisionDetail


EvaluationCheck: TypeAlias = EvaluationChecked | NotChecked
TieCheck: TypeAlias = TieChecked | NotChecked
CodeRevisionCheck: TypeAlias = CodeRevisionChecked | NotChecked

_ONE_RANKED = "only one configuration was ranked"


class ConfoundChecks(TypedDict):
    """The four check records, keyed by check name."""

    evaluation_point: EvaluationCheck
    survivorship: SurvivorshipCheck
    tie: TieCheck
    code_revision: CodeRevisionCheck


class ConfoundBlock(TypedDict):
    """The ``confound`` block a phase winner carries."""

    schema_version: int
    ranked_trials: list[int]
    ranked_groups: list[list[int]] | None
    checks: ConfoundChecks


SlotState: TypeAlias = Literal["measured", "infeasible", "pending"] | int
"""How one slot of a configuration ended: measured inside the bounds, measured outside them,
still waiting for an attempt, or failed, as the number of its latest failed attempt."""

# Evaluation positions within this fraction of the furthest one count as one
# point: a fixed-token batch-size sweep stops each trial within a batch of its
# budget, while a truncated trial falls short by far more.
_POSITION_TOLERANCE = 0.01
# Trials, configurations or generations a log line spells out before counting the rest.
_LOGGED_VALUES = 5


def _assess_population(
    trials: Sequence[optuna.trial.FrozenTrial],
    ranked: Sequence[optuna.trial.FrozenTrial],
    winner: optuna.trial.FrozenTrial,
    *,
    provenance: Mapping[int, Mapping[str, object]],
    code_sources: Mapping[int, Sequence[CodeState | None]],
    axis: RepeatAxis | None = None,
    groups: Sequence[RankedGroup] | None = None,
    incomplete_group: Collection[int] = (),
    best_value_select: str | None = None,
) -> ConfoundBlock:
    """Classify the population one winner selection compared.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Sequence[optuna.trial.FrozenTrial] ranked: Trials selection ranked.
    :param optuna.trial.FrozenTrial winner: The selected trial, one of ``ranked``.
    :param Mapping[int, Mapping[str, object]] provenance: Validated objective provenance by
        trial number, for ranked trials whose record could be read.
    :param Mapping[int, Sequence[CodeState | None]] code_sources: Code states of the earlier
        attempts that may have trained in each ranked trial's directory, ``None`` for one that
        recorded none.
    :param RepeatAxis | None axis: The phase's repeat axis, or ``None`` without repeats.
    :param Sequence[RankedGroup] | None groups: The complete ranked repeat groups, or ``None``.
    :param Collection[int] incomplete_group: Feasible trials whose repeat group was incomplete.
    :param str | None best_value_select: The MLflow selector when the objective is the best value
        of its history, defaults to None.
    :return ConfoundBlock: The ``confound`` block persisted on the winner.
    """
    ordered = sorted(ranked, key=lambda trial: trial.number)
    ordered_groups = None if groups is None else sorted(groups, key=lambda group: group.numbers)
    return {
        "schema_version": CONFOUND_SCHEMA_VERSION,
        "ranked_trials": [trial.number for trial in ordered],
        "ranked_groups": (
            None if ordered_groups is None else [list(group.numbers) for group in ordered_groups]
        ),
        "checks": {
            "evaluation_point": _evaluation_point(
                ordered, provenance, best_value_select=best_value_select
            ),
            "survivorship": _survivorship(
                trials,
                {trial.number for trial in ordered},
                feasible={trial.number for trial in ordered} | set(incomplete_group),
                axis=axis,
            ),
            "tie": _tie(ordered, winner, ordered_groups),
            "code_revision": _code_revision_check(ordered, sources=code_sources),
        },
    }


def _evaluation_point(
    ranked: Sequence[optuna.trial.FrozenTrial],
    provenance: Mapping[int, Mapping[str, object]],
    *,
    best_value_select: str | None,
) -> EvaluationCheck:
    """Compare ranked objectives on their declared training-progress axis.

    An MLflow ``select: min`` or ``max`` objective is not checked: its step is where the best
    value fell, not how far the trial trained.

    :param Sequence[optuna.trial.FrozenTrial] ranked: Ranked trials by number.
    :param Mapping[int, Mapping[str, object]] provenance: Their readable objective provenance.
    :param str | None best_value_select: The MLflow selector when the objective is the best value
        of its history.
    :return EvaluationCheck: The check record.
    """
    if len(ranked) < 2:
        return _not_checked(_ONE_RANKED)
    if best_value_select is not None:
        return _not_checked(best_value_position_reason(best_value_select))
    unreadable = [str(trial.number) for trial in ranked if trial.number not in provenance]
    if unreadable:
        return _not_checked(
            f"trial(s) {', '.join(unreadable)} have unreadable objective provenance"
        )
    kinds = sorted({str(json_path(provenance[t.number], "extractor", "kind")) for t in ranked})
    if len(kinds) != 1 or kinds[0] not in POSITIONED_EXTRACTOR_KINDS:
        return _not_checked(no_position_reason(kinds))
    progress = {
        trial.number: json_path(provenance[trial.number], "source", "evaluation", "progress")
        for trial in ranked
    }
    axes = sorted({str(json_path(record, "axis")) for record in progress.values()})
    if len(axes) != 1:
        return _not_checked(f"ranked objectives declare different axes ({', '.join(axes)})")
    by_value: dict[int | float, list[int]] = {}
    unknown: list[str] = []
    for number, record in progress.items():
        value = number_or_none(json_path(record, "value"), nonnegative=True)
        if value is None:
            unknown.append(str(number))
        else:
            by_value.setdefault(value, []).append(number)
    if unknown:
        return _not_checked(
            f"trial(s) {', '.join(unknown)} recorded no {axes[0]} position for their objective"
        )
    values: list[PositionGroup] = [
        {"value": value, "trials": by_value[value]} for value in sorted(by_value)
    ]
    flagged = values[0]["value"] < (1 - _POSITION_TOLERANCE) * values[-1]["value"]
    return {
        "verdict": "heterogeneous" if flagged else "ok",
        "detail": {"axis": axes[0], "values": values},
    }


def _survivorship(
    trials: Sequence[optuna.trial.FrozenTrial],
    ranked: Collection[int],
    *,
    feasible: Collection[int],
    axis: RepeatAxis | None,
) -> SurvivorshipCheck:
    """Account for every configuration the phase tried, and flag any left without a result.

    Infeasible configurations never flag, since the experiment's own bounds and constraints
    define what may win.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the study.
    :param Collection[int] ranked: Numbers of the ranked trials.
    :param Collection[int] feasible: Numbers of trials measured inside every bound.
    :param RepeatAxis | None axis: The phase's repeat axis, or ``None`` without repeats.
    :return SurvivorshipCheck: The check record.
    """
    waiting = {trial.number for trial in _unreplaced_attempts(trials, interrupted=True)}
    by_number = {trial.number: trial for trial in trials}
    slots: dict[str, dict[str, list[optuna.trial.FrozenTrial]]] = {}
    for number, (configuration, slot) in configuration_slots(trials, axis).items():
        slots.setdefault(configuration, {}).setdefault(slot, []).append(by_number[number])
    counts = {"ranked": 0, "infeasible": 0}
    failed: list[int] = []
    for by_slot in slots.values():
        states = [
            _slot_state(attempts, feasible=feasible, waiting=waiting)
            for attempts in by_slot.values()
        ]
        failures = [state for state in states if isinstance(state, int)]
        if any(trial.number in ranked for attempts in by_slot.values() for trial in attempts):
            counts["ranked"] += 1
        elif "infeasible" in states:
            counts["infeasible"] += 1
        elif failures:
            failed.append(max(failures))
    return {
        "verdict": "heterogeneous" if failed else "ok",
        "detail": {
            "ranked": counts["ranked"],
            "infeasible": counts["infeasible"],
            "failed": len(failed),
            "failed_trials": sorted(failed),
        },
    }


def _slot_state(
    attempts: Sequence[optuna.trial.FrozenTrial],
    *,
    feasible: Collection[int],
    waiting: Collection[int],
) -> SlotState:
    """Say how the attempts at one slot of a configuration ended.

    :param Sequence[optuna.trial.FrozenTrial] attempts: Every attempt at the slot, at least one.
    :param Collection[int] feasible: Numbers of the trials measured inside every bound.
    :param Collection[int] waiting: Numbers of the interrupted trials no rerun names yet.
    :return SlotState: ``measured``, ``infeasible`` or ``pending``, else the latest failed
        attempt's number.
    """
    states = {trial.number: _trial_run_state(trial) for trial in attempts}
    measured = [number for number, state in states.items() if state == "COMPLETE"]
    if measured:
        return "measured" if any(number in feasible for number in measured) else "infeasible"
    # A retry only queued when the winner is selected never ran, so the failure before it stands.
    if any(state == "RUNNING" or number in waiting for number, state in states.items()):
        return "pending"
    failures = [number for number, state in states.items() if state == "FAIL"]
    return max(failures) if failures else "pending"


def _tie(
    ranked: Sequence[optuna.trial.FrozenTrial],
    winner: optuna.trial.FrozenTrial,
    groups: Sequence[RankedGroup] | None,
) -> TieCheck:
    """Check whether another configuration ties the winner exactly or, by group mean, within noise.

    A group ranked by median has no noise band, so without an exact tie its check is ``n/a``.
    Without repeats, a second run of the winner's configuration or of the runner-up's shows how
    far runs of one configuration differ there, and a winner's lead no larger than that also
    flags the check.

    :param Sequence[optuna.trial.FrozenTrial] ranked: Ranked trials by number.
    :param optuna.trial.FrozenTrial winner: The selected trial, or the winning group's last member.
    :param Sequence[RankedGroup] | None groups: Ranked repeat groups, or ``None`` without repeats.
    :return TieCheck: The check record.
    """
    units: dict[int, tuple[dict[str, object], float | None]] = (
        {trial.number: (dict(trial.params), trial.value) for trial in ranked}
        if groups is None
        else {group.representative: (dict(group.params), group.aggregate) for group in groups}
    )
    params, value = units[winner.number]
    if all(other == params for other, _ in units.values()):
        return _not_checked(_ONE_RANKED)
    tied = sorted(n for n, (other, score) in units.items() if other != params and score == value)
    if groups is None:
        repeated, spread = _repeat_spread(ranked, winner)
        within = spread is not None and spread.lead <= spread.difference
        return {
            "verdict": "heterogeneous" if tied or within else "ok",
            "detail": _tie_detail(tied, repeated=repeated, spread=spread),
        }
    band = noise_band(groups)
    if band is None:
        if not tied:
            return _not_checked(
                "reduce: median has no noise band, and no group matched the winner's median exactly"
            )
        return {"verdict": "heterogeneous", "detail": _tie_detail(tied)}
    best = next(group for group in groups if group.representative == winner.number)
    noisy = sorted(each["trial_number"] for each in tie_group_comparisons(best, groups))
    return {
        "verdict": "heterogeneous" if noisy else "ok",
        "detail": _tie_detail(tied, within_noise=noisy, band=band),
    }


def _tie_detail(
    tied: list[int],
    *,
    within_noise: list[int] | None = None,
    band: NoiseBand | None = None,
    repeated: int | None = None,
    spread: _RepeatSpread | None = None,
) -> TieDetail:
    """Assemble tie evidence, leaving null the fields that do not apply to the phase.

    :param list[int] tied: Units that matched the winner's value exactly with other params.
    :param list[int] | None within_noise: Groups within the noise band, defaults to None.
    :param NoiseBand | None band: The pooled noise band, defaults to None.
    :param int | None repeated: Configurations measured more than once, defaults to None for a
        repeats phase.
    :param _RepeatSpread | None spread: The widest repeated-run difference and the winner's
        lead, defaults to None.
    :return TieDetail: The evidence.
    """
    return {
        "tied_trials": tied,
        "within_noise": within_noise,
        "pooled_sd": None if band is None else band.pooled_sd,
        "df": None if band is None else band.df,
        "repeated_configurations": repeated,
        "widest_repeat": None if spread is None else spread.pair,
        "widest_difference": None if spread is None else spread.difference,
        "runner_up": None if spread is None else spread.runner_up,
        "lead": None if spread is None else spread.lead,
    }


def _repeat_spread(
    ranked: Sequence[optuna.trial.FrozenTrial], winner: optuna.trial.FrozenTrial
) -> tuple[int, _RepeatSpread | None]:
    """Count the configurations measured more than once, and compare the winner's lead with how far apart runs of one of the two leading configurations scored.

    The noise that could reorder the two leaders is the noise at their scores, and any other
    configuration can scatter far more, as one near divergence does. So the spread is that of
    the winner's own configuration when it ran more than once, else of the runner-up's.
    Each configuration scores by its best run. The winner is the best ranked run, so every
    other run lies on one side of it and the best other configuration is the run closest to
    it, whichever direction the metric has.

    :param Sequence[optuna.trial.FrozenTrial] ranked: Ranked trials of a phase without repeats.
    :param optuna.trial.FrozenTrial winner: The selected trial, one of ``ranked``.
    :raises ValueError: A ranked trial has no value.
    :return tuple[int, _RepeatSpread | None]: The count, then the spread and the lead, or
        ``None`` when neither leader was measured twice or the winner's configuration is the
        only one.
    """
    configurations: dict[str, list[tuple[float, int]]] = {}
    for trial in ranked:
        configurations.setdefault(configuration_key(trial.params), []).append(
            (_ranked_score(trial), trial.number)
        )
    own = configuration_key(winner.params)
    best = _ranked_score(winner)
    repeated = sum(len(runs) > 1 for runs in configurations.values())
    others = [
        (abs(score - best), number, configuration)
        for configuration, runs in configurations.items()
        if configuration != own
        for score, number in runs
    ]
    if not others:
        return repeated, None
    lead, runner_up, second = min(others)
    leaders = (configurations[own], configurations[second])
    measured = next((sorted(runs) for runs in leaders if len(runs) > 1), None)
    if measured is None:
        return repeated, None
    (low, first), *_, (high, last) = measured
    return repeated, _RepeatSpread(sorted((first, last)), high - low, runner_up, lead)


def _ranked_score(trial: optuna.trial.FrozenTrial) -> float:
    """Return the value a ranked trial was ranked by.

    :param optuna.trial.FrozenTrial trial: A ranked trial.
    :raises ValueError: The trial has no value, which selection never ranks.
    :return float: Its value.
    """
    if trial.value is None:
        raise ValueError(f"ranked trial {trial.number} has no value")
    return trial.value


def _code_revision_check(
    ranked: Sequence[optuna.trial.FrozenTrial],
    *,
    sources: Mapping[int, Sequence[CodeState | None]],
) -> CodeRevisionCheck:
    """Compare the code states the ranked trials, and the attempts before them, launched under.

    The states leave out the sweep config, so commits that differ only in it are one state.
    More than one recorded state flags the check. With one state, a ranked trial
    without its own launch state makes the check inconclusive. Missing states on earlier
    attempts do not count against the ranked trials.

    :param Sequence[optuna.trial.FrozenTrial] ranked: Ranked trials by number.
    :param Mapping[int, Sequence[CodeState | None]] sources: Code states of the earlier attempts
        that may have trained in each ranked trial's directory.
    :return CodeRevisionCheck: The check record.
    """
    if len(ranked) < 2:
        return _not_checked(_ONE_RANKED)
    launches = [(trial.number, trial_code_state(trial)) for trial in ranked]
    states = group_code_states(
        (number, state)
        for number, launch_state in launches
        for state in (*sources.get(number, ()), launch_state)
        if state is not None
    )
    if not states:
        return _not_checked("no ranked trial recorded a code state")
    if len(states) > 1:
        return {"verdict": "heterogeneous", "detail": {"states": states}}
    missing = [number for number, state in launches if state is None]
    if missing:
        return _not_checked(f"no code state recorded for {numbered('ranked trial', missing)}")
    return {"verdict": "ok", "detail": {"states": states}}


def _not_checked(reason: str) -> NotChecked:
    """Return the record of a check that could not run.

    :param str reason: Why the population could not be checked.
    :return NotChecked: The check record.
    """
    return {"verdict": "n/a", "reason": reason}


def _validate_confound_block(data: object, *, winner_trial: int) -> ConfoundBlock:
    """Validate the shape of a persisted ``confound`` block and return a plain copy.

    Verdicts are read as recorded: the winner file's manifest hash already catches an edited
    block, so none is re-judged against its evidence.

    :param object data: Parsed ``confound`` value from a ``winner.yaml``.
    :param int winner_trial: Trial number of the winner the block sits on.
    :raises ValueError: The block is absent, has another schema version or other keys, does
        not rank the winner, or a check record or its evidence is malformed.
    :return ConfoundBlock: The validated block, rebuilt from plain values.
    """
    data = versioned_object(data, record="confound block", version=CONFOUND_SCHEMA_VERSION)
    if set(data) != {"schema_version", "ranked_trials", "ranked_groups", "checks"}:
        raise ValueError("confound block has unexpected keys")
    ranked = _trial_numbers(data["ranked_trials"], label="ranked_trials")
    if winner_trial not in ranked:
        raise ValueError(
            f"confound ranked_trials does not include the winner, trial {winner_trial}"
        )
    checks = data["checks"]
    if not isinstance(checks, Mapping) or set(checks) != set(CONFOUND_CHECKS):
        raise ValueError(f"confound checks must be exactly {', '.join(CONFOUND_CHECKS)}")
    survivorship = _checked_record("survivorship", checks["survivorship"])
    if isinstance(survivorship, str):
        raise ValueError("confound check 'survivorship' always runs and cannot be n/a")
    evaluation = _checked_record("evaluation_point", checks["evaluation_point"])
    tie = _checked_record("tie", checks["tie"])
    revision = _checked_record("code_revision", checks["code_revision"])
    return {
        "schema_version": CONFOUND_SCHEMA_VERSION,
        "ranked_trials": ranked,
        "ranked_groups": _validate_ranked_groups(data["ranked_groups"]),
        "checks": {
            "evaluation_point": (
                _not_checked(evaluation)
                if isinstance(evaluation, str)
                else {
                    "verdict": evaluation[0],
                    "detail": _validate_evaluation_detail(evaluation[1]),
                }
            ),
            "survivorship": {
                "verdict": survivorship[0],
                "detail": _validate_survivorship_detail(survivorship[1]),
            },
            "tie": (
                _not_checked(tie)
                if isinstance(tie, str)
                else {"verdict": tie[0], "detail": _validate_tie_detail(tie[1])}
            ),
            "code_revision": (
                _not_checked(revision)
                if isinstance(revision, str)
                else {
                    "verdict": revision[0],
                    "detail": _validate_code_revision_detail(revision[1]),
                }
            ),
        },
    }


def _validate_ranked_groups(value: object) -> list[list[int]] | None:
    """Validate the shape of the ranked repeat groups.

    :param object value: Parsed ``ranked_groups``.
    :raises ValueError: The value is neither ``None`` nor a nonempty list of lists of at
        least two ascending trial numbers.
    :return list[list[int]] | None: The groups, or ``None`` for a phase without repeats.
    """
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("confound ranked_groups is neither null nor a list of groups")
    groups = [_trial_numbers(group, label="ranked_groups member list") for group in value]
    if any(len(group) < 2 for group in groups):
        raise ValueError("confound ranked_groups has a group of fewer than two trials")
    return groups


def _checked_record(name: ConfoundCheck, check: object) -> tuple[CheckedVerdict, object] | str:
    """Validate one check record's verdict and split a checked one into verdict and evidence.

    :param ConfoundCheck name: Check the record belongs to.
    :param object check: Parsed record.
    :raises ValueError: The verdict is unknown, an ``n/a`` record lacks a nonempty reason or has
        extra keys, or a checked record carries no evidence.
    :return tuple[CheckedVerdict, object] | str: The verdict and unvalidated evidence, or the
        reason of an ``n/a`` record.
    """
    verdict = check.get("verdict") if isinstance(check, Mapping) else None
    if not isinstance(check, Mapping) or verdict not in CONFOUND_VERDICTS:
        raise ValueError(f"confound check {name!r} has no valid verdict")
    if verdict == "n/a":
        reason = check.get("reason")
        if set(check) != {"verdict", "reason"} or not isinstance(reason, str) or not reason:
            raise ValueError(f"confound check {name!r} is n/a without a reason")
        return reason
    if set(check) != {"verdict", "detail"}:
        raise ValueError(f"confound check {name!r} has no evidence")
    return ("ok" if verdict == "ok" else "heterogeneous"), check["detail"]


def _validate_evaluation_detail(detail: object) -> EvaluationDetail:
    """Validate evaluation-point evidence: the axis and its position groups.

    :param object detail: Parsed evidence.
    :raises ValueError: The axis is missing, or a group is malformed.
    :return EvaluationDetail: The validated evidence.
    """
    if not isinstance(detail, Mapping) or set(detail) != {"axis", "values"}:
        raise ValueError("confound evaluation_point evidence must name its axis and values")
    axis, groups = detail["axis"], detail["values"]
    if not isinstance(axis, str) or not axis:
        raise ValueError("confound evaluation_point axis is not a nonempty string")
    if not isinstance(groups, list) or not groups:
        raise ValueError("confound evaluation_point has no value groups")
    parsed: list[PositionGroup] = []
    for group in groups:
        if not isinstance(group, Mapping) or set(group) != {"value", "trials"}:
            raise ValueError("confound evaluation_point value group is malformed")
        value = number_or_none(group["value"], nonnegative=True)
        trials = _trial_numbers(group["trials"], label="evaluation_point trials")
        if value is None or not trials:
            raise ValueError("confound evaluation_point value group is malformed")
        if parsed and not parsed[-1]["value"] < value:
            raise ValueError("confound evaluation_point values are not ascending and distinct")
        parsed.append({"value": value, "trials": trials})
    return {"axis": axis, "values": parsed}


def _validate_survivorship_detail(detail: object) -> SurvivorshipDetail:
    """Validate survivorship evidence: the counts and the failed configurations' trials.

    :param object detail: Parsed evidence.
    :raises ValueError: A field is missing or extra, a count is not a non-negative int, or
        ``failed_trials`` is not a list of trial numbers.
    :return SurvivorshipDetail: The validated evidence.
    """
    fields = set(SurvivorshipDetail.__annotations__)
    if not isinstance(detail, Mapping) or set(detail) != fields:
        raise ValueError(f"confound survivorship evidence must hold {', '.join(sorted(fields))}")
    return {
        "ranked": _count(detail["ranked"], label="ranked"),
        "infeasible": _count(detail["infeasible"], label="infeasible"),
        "failed": _count(detail["failed"], label="failed"),
        "failed_trials": _trial_numbers(
            detail["failed_trials"], label="survivorship failed_trials"
        ),
    }


def _count(value: object, *, label: str) -> int:
    """Validate one survivorship count.

    :param object value: Parsed count.
    :param str label: Count name for the diagnostic.
    :raises ValueError: The value is not a non-negative int.
    :return int: The count.
    """
    if type(value) is not int or value < 0:
        raise ValueError(f"confound survivorship {label} is not a non-negative count")
    return value


def _validate_tie_detail(detail: object) -> TieDetail:
    """Validate tie evidence: exact ties, groups within noise, the band and repeated runs.

    :param object detail: Parsed evidence.
    :raises ValueError: A field is missing or extra, a list is malformed, ``pooled_sd`` is
        not null or a finite non-negative number, ``df`` is not null or a positive int, or the
        repeated-run fields are not all null or all set beside a positive count.
    :return TieDetail: The validated evidence.
    """
    fields = set(TieDetail.__annotations__)
    if not isinstance(detail, Mapping) or set(detail) != fields:
        raise ValueError(f"confound tie evidence must hold {', '.join(sorted(fields))}")
    noisy, pooled_sd, df = detail["within_noise"], detail["pooled_sd"], detail["df"]
    sd = number_or_none(pooled_sd, nonnegative=True)
    if pooled_sd is not None and sd is None:
        raise ValueError("confound tie pooled_sd is not a finite non-negative number")
    if df is not None and (type(df) is not int or df < 1):
        raise ValueError("confound tie df is not a positive count")
    repeated = detail["repeated_configurations"]
    if repeated is not None and (type(repeated) is not int or repeated < 0):
        raise ValueError("confound tie repeated_configurations is not a non-negative count")
    spread = _validate_repeat_spread(detail, configurations=repeated)
    return {
        "tied_trials": _trial_numbers(detail["tied_trials"], label="tie tied_trials"),
        "within_noise": (
            None if noisy is None else _trial_numbers(noisy, label="tie within_noise")
        ),
        "pooled_sd": None if sd is None else float(sd),
        "df": df,
        "repeated_configurations": repeated,
        "widest_repeat": None if spread is None else spread.pair,
        "widest_difference": None if spread is None else spread.difference,
        "runner_up": None if spread is None else spread.runner_up,
        "lead": None if spread is None else spread.lead,
    }


def _validate_repeat_spread(
    detail: Mapping[str, object], *, configurations: int | None
) -> _RepeatSpread | None:
    """Validate the repeated-run fields of tie evidence.

    :param Mapping[str, object] detail: Parsed tie evidence.
    :param int | None configurations: The validated ``repeated_configurations``.
    :raises ValueError: The fields are set without a positive count or only some are set, the
        pair is not two ascending distinct trial numbers, or a number is not finite and
        non-negative.
    :return _RepeatSpread | None: The fields, or ``None`` when they are null.
    """
    names = ("widest_repeat", "widest_difference", "runner_up", "lead")
    if all(detail[name] is None for name in names):
        return None
    if not configurations:
        raise ValueError(
            "confound tie repeated-run fields are set without a repeated configuration"
        )
    pair = _trial_numbers(detail["widest_repeat"], label="tie widest_repeat")
    difference = number_or_none(detail["widest_difference"], nonnegative=True)
    lead = number_or_none(detail["lead"], nonnegative=True)
    runner_up = detail["runner_up"]
    if len(pair) != 2 or difference is None or lead is None:
        raise ValueError("confound tie repeated-run fields are malformed")
    if type(runner_up) is not int or runner_up < 0:
        raise ValueError("confound tie runner_up is not a trial number")
    return _RepeatSpread(pair, float(difference), runner_up, float(lead))


def _validate_code_revision_detail(detail: object) -> CodeRevisionDetail:
    """Validate code-revision evidence: each distinct code state and the ranked trials under it.

    :param object detail: Parsed evidence.
    :raises ValueError: The states are missing, malformed or not distinct.
    :return CodeRevisionDetail: The validated evidence.
    """
    if not isinstance(detail, Mapping) or set(detail) != {"states"}:
        raise ValueError("confound code_revision evidence must hold states")
    entries = detail["states"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("confound code_revision has no states")
    states: list[CodeStateGroup] = []
    for entry in entries:
        if not isinstance(entry, dict) or "trials" not in entry:
            raise ValueError("confound code_revision state is malformed")
        try:
            state = checked_code_state({k: v for k, v in entry.items() if k != "trials"})
        except ValueError as exc:
            raise ValueError(f"confound code_revision state is malformed: {exc}") from exc
        trials = _trial_numbers(entry["trials"], label="code_revision trials")
        if not trials:
            raise ValueError("confound code_revision state has no trials")
        states.append(
            {
                "commit": state["commit"],
                "tree": state["tree"],
                "diff": state["diff"],
                "trials": trials,
            }
        )
    if len({(state["tree"], state["diff"]) for state in states}) != len(states):
        raise ValueError("confound code_revision states are not distinct")
    return {"states": states}


def _trial_numbers(value: object, *, label: str) -> list[int]:
    """Validate a list of distinct trial numbers in ascending order.

    :param object value: Parsed list.
    :param str label: Field name for the diagnostic.
    :raises ValueError: The value is not such a list.
    :return list[int]: The trial numbers.
    """
    if not isinstance(value, list):
        raise ValueError(f"confound {label} is not a list of trial numbers")
    numbers: list[int] = []
    for number in value:
        if type(number) is not int or number < 0:
            raise ValueError(f"confound {label} is not a list of trial numbers")
        numbers.append(number)
    if numbers != sorted(set(numbers)):
        raise ValueError(f"confound {label} is not ascending and distinct")
    return numbers


def _flagged_checks(block: ConfoundBlock) -> list[ConfoundCheck]:
    """Return the checks whose verdict is ``heterogeneous``, in report order.

    :param ConfoundBlock block: A validated or freshly assessed block.
    :return list[ConfoundCheck]: Flagged check names.
    """
    return [name for name in CONFOUND_CHECKS if block["checks"][name]["verdict"] == "heterogeneous"]


def _describe_flagged(
    block: ConfoundBlock,
    *,
    winner_trial: int,
    trials: Sequence[optuna.trial.FrozenTrial] = (),
    groups: Sequence[RankedGroup] | None = None,
) -> list[str]:
    """Describe each flagged check with the numbers behind it, for operator logs.

    :param ConfoundBlock block: A freshly assessed block.
    :param int winner_trial: The selected trial, one of the block's ranked trials.
    :param Sequence[optuna.trial.FrozenTrial] trials: The assessed study's trials, whose params
        name the failed configurations and whose values a lead within repeated runs states,
        defaults to none.
    :param Sequence[RankedGroup] | None groups: The ranked repeat groups, which a repeats
        phase's flagged tie needs, defaults to None.
    :raises ValueError: A repeats phase's tie flags groups within noise without ``groups``, or
        a lead within repeated runs is flagged without the trials that measured them.
    :return list[str]: One sentence per flagged check, led by its name, without a final period.
    """
    checks = block["checks"]
    lines: list[str] = []
    evaluation = checks["evaluation_point"]
    if evaluation["verdict"] == "heterogeneous":
        lines.append(_describe_evaluation_point(evaluation["detail"], winner_trial=winner_trial))
    survivorship = checks["survivorship"]
    if survivorship["verdict"] == "heterogeneous":
        lines.append(
            _describe_survivorship(
                survivorship["detail"],
                trial_params={trial.number: trial.params for trial in trials},
            )
        )
    tie = checks["tie"]
    if tie["verdict"] == "heterogeneous":
        detail = tie["detail"]
        if block["ranked_groups"] is None:
            lines.append(_describe_single_tie(detail, trials=trials))
        else:
            lines.append(_describe_group_tie(detail, winner_trial=winner_trial, groups=groups))
    revision = checks["code_revision"]
    if revision["verdict"] == "heterogeneous":
        lines.append(_describe_code_revision(revision["detail"]))
    return lines


def _describe_evaluation_point(detail: EvaluationDetail, *, winner_trial: int) -> str:
    """Say where the winner was measured and which ranked trials fell short of the furthest.

    :param EvaluationDetail detail: Flagged evaluation-point evidence.
    :param int winner_trial: The selected trial, one of the ranked trials the evidence places.
    :return str: The warning sentence.
    """
    axis, groups = detail["axis"], detail["values"]
    furthest = groups[-1]["value"]
    position = {number: group["value"] for group in groups for number in group["trials"]}
    short = [
        f"trial {number} at {param_text(value)}"
        for number, value in sorted(position.items())
        if value < (1 - _POSITION_TOLERANCE) * furthest
    ]
    return (
        f"evaluation_point: the winner, trial {winner_trial}, was measured at {axis} "
        f"{param_text(position[winner_trial])}; {plural(len(short), 'ranked trial')} fell more "
        f"than {_POSITION_TOLERANCE:.0%} short of the furthest, {param_text(furthest)}: "
        f"{capped_listing(short, limit=_LOGGED_VALUES)}"
    )


def _describe_code_revision(detail: CodeRevisionDetail) -> str:
    """Say which code states the ranked trials ran under, and which trials under each.

    :param CodeRevisionDetail detail: Flagged code-revision evidence.
    :return str: The warning sentence.
    """
    states = detail["states"]
    return (
        f"code_revision: ranked trials ran under {plural(len(states), 'code state')}: "
        f"{code_states_text(states)}"
    )


def _describe_survivorship(
    detail: SurvivorshipDetail,
    *,
    trial_params: Mapping[int, Mapping[str, object]],
) -> str:
    """Say which configurations have no result, so the winner was chosen among the rest.

    :param SurvivorshipDetail detail: Flagged survivorship evidence.
    :param Mapping[int, Mapping[str, object]] trial_params: Recorded params by trial number.
    :return str: The warning sentence.
    """
    missing = detail["failed"]
    total = detail["ranked"] + detail["infeasible"] + missing
    entries = [
        " ".join([f"trial {number}", *param_facts(trial_params.get(number, {})), "failed"])
        for number in detail["failed_trials"]
    ]
    return (
        f"survivorship: {missing} of {plural(total, 'configuration')} "
        f"{'has' if missing == 1 else 'have'} no result ({capped_listing(entries, limit=_LOGGED_VALUES)})"
    )


def _evaluation_point_remedy(kind: str, *, axis: str = "step") -> str:
    """Say how a phase that searches training length compares relative completion instead.

    Every branch is for that phase only: when the positions differ for another reason, the
    trainer is what to fix.

    :param str kind: Objective extractor kind.
    :param str axis: Recorded evaluation axis, defaults to ``step``.
    :return str: Trainer reporting and evaluation-axis instructions.
    """
    if axis == "schedule_fraction":
        return (
            "A schedule_fraction below 1 is a trial that stopped before its planned steps; its "
            "trial log says why."
        )
    if kind == "wandb":
        return (
            "For a phase that searches training length, log schedule_fraction=actual_steps / "
            "planned_steps with the objective in one wandb.log() call and set "
            "metric.extractor.evaluation_axis to schedule_fraction."
        )
    if kind == "mlflow":
        return (
            "For a phase that searches training length, log the objective under a separate "
            "metric key at step=int(10000 * actual_steps / planned_steps) and set "
            "metric.extractor.metric_key to it with select: last."
        )
    return (
        "For a phase that searches training length, report "
        'progress={"schedule_fraction": actual_steps / planned_steps} through report_objective '
        "and set metric.extractor.evaluation_axis to schedule_fraction."
    )


def _survivorship_remedy(*, persistent: bool, dependents: Sequence[str]) -> str:
    """Say how to give the failed configurations a result, for every sampler.

    The summary holds no phase config or trials, so it names a raised ``n_trials``, the one
    step that is true for every sampler.

    :param bool persistent: Whether the display config keeps its trials between runs.
    :param Sequence[str] dependents: Phases that inherit the phase being topped up.
    :return str: The step.
    """
    if not persistent:
        return f"Fix the failure and rerun; {STORAGE_NULL_KEEPS_NOTHING}."
    step = (
        "Fix the failure, then raise the phase's n_trials and rerun: a grid, a fixed "
        "configuration and seeded random repeats retry their failed attempts, and another "
        "sampler draws new configurations."
    )
    if dependents:
        step += (
            " Dependent studies keep their trials if their inherited values still match. "
            "If those values change, the run keeps the top-up and names the phase that "
            "needs a new study."
        )
    return step


def _describe_single_tie(detail: TieDetail, *, trials: Sequence[optuna.trial.FrozenTrial]) -> str:
    """Describe a flagged tie between single trials: an exact match, or a lead within repeats.

    An exact tie is a lead of zero, so it is the one stated when both hold.

    :param TieDetail detail: Flagged tie evidence of a phase without repeats.
    :param Sequence[optuna.trial.FrozenTrial] trials: The assessed study's trials.
    :raises ValueError: The lead is flagged without the trials that measured the widest pair.
    :return str: The warning fragment.
    """
    pair, difference = detail["widest_repeat"], detail["widest_difference"]
    runner_up, lead = detail["runner_up"], detail["lead"]
    if detail["tied_trials"] or pair is None or difference is None:
        return (
            f"tie: {numbered('trial', detail['tied_trials'])} matched the winner's value "
            "exactly with different params"
        )
    values = {trial.number: trial.value for trial in trials}
    first, second = (values.get(number) for number in pair)
    if first is None or second is None or runner_up is None or lead is None:
        raise ValueError("a lead within repeated runs is described from the study's trials")
    return (
        f"tie: trials {pair[0]} and {pair[1]} ran one configuration and scored "
        f"{objective_text(first)} and {objective_text(second)}, {objective_text(difference)} "
        f"apart, at least the winner's {objective_text(lead)} lead over the best other "
        f"configuration, trial {runner_up}"
    )


def _describe_group_tie(
    detail: TieDetail, *, winner_trial: int, groups: Sequence[RankedGroup] | None
) -> str:
    """Describe a flagged tie between repeat groups, each named by its last member.

    :param TieDetail detail: Flagged tie evidence of a repeats phase.
    :param int winner_trial: The winning group's last member.
    :param Sequence[RankedGroup] | None groups: The ranked repeat groups.
    :raises ValueError: Groups within noise are flagged without ``groups``.
    :return str: The warning fragment.
    """
    noisy, pooled_sd, df = detail["within_noise"], detail["pooled_sd"], detail["df"]
    if noisy is None or pooled_sd is None or df is None:
        return (
            f"tie: {numbered('group', detail['tied_trials'])} matched the winner's median exactly"
        )
    if groups is None:
        raise ValueError("a tie within noise is described from its ranked repeat groups")
    best = next(group for group in groups if group.representative == winner_trial)
    gaps = {each["trial_number"]: each for each in tie_group_comparisons(best, groups)}
    # Complete groups all hold one member per repeat value, so every pair shares a threshold.
    threshold = gaps[noisy[0]]["threshold"] or 0.0
    listed = capped_listing(
        [f"group {number} at gap {objective_text(gaps[number]['gap'])}" for number in noisy],
        limit=_LOGGED_VALUES,
    )
    # Slot groups of one configuration add n - 1 to df once, so df / (n - 1) counts configurations.
    configurations = df // (best.spread["n"] - 1)
    return (
        f"tie: {len(noisy)} {'group is' if len(noisy) == 1 else 'groups are'} within noise of "
        f"the winner, threshold {objective_text(threshold)} (sd {objective_text(pooled_sd)} "
        f"pooled over {plural(configurations, 'configuration')}, df {df}): {listed}"
    )


def _tie_remedy(detail: TieDetail) -> str | None:
    """Say what a flagged tie leaves undecided and what settling it would cost.

    Neither remedy leads with seeds: rerunning only the finalists is the one case a repeat
    earns its run, and its price is stated as the new value it displaces.

    :param TieDetail detail: Evidence of a flagged tie.
    :return str | None: The remedy, or ``None`` for an exact tie between median groups, which
        no noise was judged for.
    """
    # Repeats that agree exactly leave only exact ties within noise, which more seeds cannot settle.
    if detail["within_noise"] and detail["pooled_sd"]:
        return (
            "Another configuration's mean is within the noise band of the winner's, so the "
            "order of the leading configurations is within noise; the band assumes the noise is "
            "similar across configurations. Read the choice from the trend across neighboring "
            "values; if it is flat, any of them will do. If the choice decides something "
            "expensive, run just those finalists in a new phase with more repeats; each of its "
            "trials could have tried a new value near them instead."
        )
    if detail["repeated_configurations"] is None and not detail["within_noise"]:
        return None
    if detail["tied_trials"]:
        return (
            "The tied configurations scored identically, so draw order chose the winner; "
            "compare more distinct values around them."
        )
    return (
        "Two runs of the winner's or the runner-up's configuration differed by at least the "
        "winner's lead, so the order of the leading configurations is within noise; this assumes "
        "similar noise among them. Read the choice from the trend across neighboring values; if it is flat, "
        "any of them will do. If the choice decides something expensive, run just those "
        "finalists in a new phase with repeats; each of its trials could have tried a new value "
        "near them instead."
    )


def _confound_summary(
    block: ConfoundBlock,
    *,
    winner_trial: int,
    extractor_kind: str,
    persistent: bool,
    dependents: Sequence[str] = (),
) -> dict[str, object]:
    """Project a validated block onto the enums and numbers agents may see.

    :param ConfoundBlock block: A validated confound block.
    :param int winner_trial: Trial number of the winner the block belongs to.
    :param str extractor_kind: Objective reader that recorded the winner's provenance.
    :param bool persistent: Whether the display config keeps its trials between runs, which
        decides the survivorship remedy.
    :param Sequence[str] dependents: Phases that inherit this one in the display config.
    :return dict[str, object]: The summary, one entry per check plus the ``flagged`` check names.
    """
    checks = block["checks"]
    evaluation = checks["evaluation_point"]
    if evaluation["verdict"] == "n/a":
        groups: list[PositionGroup] | None = None
        axis: str | None = None
    else:
        groups, axis = evaluation["detail"]["values"], evaluation["detail"]["axis"]
    tie = checks["tie"]
    tie_detail = None if tie["verdict"] == "n/a" else tie["detail"]
    survivorship = checks["survivorship"]
    revision = checks["code_revision"]
    states = None if revision["verdict"] == "n/a" else revision["detail"]["states"]
    return {
        "flagged": list(_flagged_checks(block)),
        "evaluation_point": {
            "verdict": evaluation["verdict"],
            "axis": axis,
            "remedy": (
                _evaluation_point_remedy(extractor_kind, axis=axis or "step")
                if evaluation["verdict"] == "heterogeneous"
                else None
            ),
            "distinct_values": None if groups is None else len(groups),
            "winner_value": (
                None
                if groups is None
                else next(
                    (group["value"] for group in groups if winner_trial in group["trials"]),
                    None,
                )
            ),
        },
        "survivorship": {
            "verdict": survivorship["verdict"],
            "remedy": (
                _survivorship_remedy(persistent=persistent, dependents=dependents)
                if survivorship["verdict"] == "heterogeneous"
                else None
            ),
            **survivorship["detail"],
        },
        "tie": {
            "verdict": tie["verdict"],
            "remedy": (
                _tie_remedy(tie_detail)
                if tie_detail is not None and tie["verdict"] == "heterogeneous"
                else None
            ),
            "tied_trials": None if tie_detail is None else len(tie_detail["tied_trials"]),
            "within_noise": (
                None
                if tie_detail is None or tie_detail["within_noise"] is None
                else len(tie_detail["within_noise"])
            ),
            "pooled_sd": None if tie_detail is None else tie_detail["pooled_sd"],
            "df": None if tie_detail is None else tie_detail["df"],
            "repeated_configurations": (
                None if tie_detail is None else tie_detail["repeated_configurations"]
            ),
            "widest_difference": None if tie_detail is None else tie_detail["widest_difference"],
            "lead": None if tie_detail is None else tie_detail["lead"],
        },
        "code_revision": {
            "verdict": revision["verdict"],
            "remedy": (
                f"Ranked trials ran under {plural(len(states), 'code state')}: "
                f"{code_states_text(states)}. If the difference can move the objective, set a new "
                "`experiment` name to train every trial under one version."
                if states is not None and revision["verdict"] == "heterogeneous"
                else None
            ),
            "states": None if states is None else len(states),
            "uncommitted": (
                None if states is None else sum(state["diff"] is not None for state in states)
            ),
        },
    }
