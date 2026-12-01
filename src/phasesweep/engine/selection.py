"""Winner selection."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import math
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, SearchParam
from phasesweep.engine.bounds import trial_bound_violations
from phasesweep.engine.confound import (
    ConfoundBlock,
    RevisionRead,
    _assess_population,
    _describe_flagged,
)
from phasesweep.engine.errors import TrialEvidenceMissingError, WinnerIntegrityError
from phasesweep.engine.evidence import (
    _selection_candidate_identity,
    _trial_objective_provenance,
)
from phasesweep.engine.growth import STANDALONE_PHASE
from phasesweep.engine.ledger import phase_studies_for
from phasesweep.engine.optuna import (
    _draw_positions,
    _grid_axis_kind,
    _trial_count_state,
    _trial_run_state,
)
from phasesweep.engine.paths import (
    TRIALS_CSV_FILENAME,
    _experiment_dir,
    _trials_csv_path,
)
from phasesweep.engine.provenance import _load_generation_code_revision
from phasesweep.engine.repeats import (
    RankedGroup,
    RepeatAxis,
    RepeatsRecord,
    group_key,
    noise_band,
    observed_means,
    ranked_group,
    repeat_axis,
    standing_repeat_attempts,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FINISHED_TRIAL_STATES,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    METRIC_EXTRACTOR_LABEL,
    OBSERVED_PREFIX,
    RERUN_OF_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_DIR_ATTR,
    _failure_reason_starts,
    _recorded_trial_dir,
    _validate_observed_block,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _PhasePolicyState,
    _raised_target_step,
    _recovery_action,
    _recovery_advice,
    _standing_abort,
)
from phasesweep.engine.trial_dirs import (
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.errors import (
    REJUDGE_BOUNDS_STEP,
    STORAGE_NULL_KEEPS_NOTHING,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    as_sentence,
    timeout_step,
    unreadable_objective_step,
)
from phasesweep.evidence.models import MlflowExtractor
from phasesweep.runtime.json import JsonObject, float_or_none, json_text_map
from phasesweep.runtime.process import TIMEOUT_REASON_PREFIX
from phasesweep.runtime.terminal import (
    display_path,
    objective_text,
    param_text,
    plural,
)

log = logging.getLogger("phasesweep.engine.selection")


def _no_feasible_remedy(
    experiment: Experiment, trials: Sequence[optuna.trial.FrozenTrial], phase: Phase | None
) -> str:
    """Name the failed-trial retry or infeasible-bound remedy for the recorded population.

    :param Experiment experiment: Config whose storage controls trial retention.
    :param Sequence[optuna.trial.FrozenTrial] trials: Recorded phase attempts.
    :param Phase | None phase: Phase supplying its trials.csv and accepted trial budget, if known.
    :return str: Operator steps appropriate to failures, bounds, and storage.
    """
    evidence = (
        f"Inspect the phase's {TRIALS_CSV_FILENAME}."
        if phase is None
        else f"Inspect {display_path(_trials_csv_path(experiment, phase.name))}."
    )
    unreadable = any(_failure_reason_starts(t, f"{METRIC_EXTRACTOR_LABEL}: ") for t in trials)
    if not experiment.persistent:
        if unreadable:
            return f"{evidence} {unreadable_objective_step(persistent=False)}"
        return f"{evidence} Fix the failure, or the metric bounds or constraints, then rerun."
    infeasible = any(_trial_count_state(trial, experiment) == "INFEASIBLE" for trial in trials)
    if infeasible:
        return f"{evidence} {REJUDGE_BOUNDS_STEP}"
    fix = "Fix the failure"
    step: str | None = "raise the phase's n_trials and rerun."
    if phase is not None:
        step = _raised_target_step(phase, trials)
        if any(_failure_reason_starts(t, TIMEOUT_REASON_PREFIX) for t in trials):
            fix = f"{timeout_step(phase.name)} and fix any other failure"
    then = (
        f"{fix}, then {step}"
        if step is not None
        else f"{fix}; every configuration was measured, so no larger n_trials retries one."
    )
    if unreadable:
        # Corrected metric settings re-read every finished trial, so the retry is the
        # alternative for a trainer-side failure, not a step after the correction.
        then = (
            f"{unreadable_objective_step(persistent=True)} Otherwise, {then[0].lower()}{then[1:]}"
        )
    return f"{evidence} {then}"


@dataclass
class SelectedTrial:
    """The best feasible trial from a completed phase.

    Does not include effective_overrides — the orchestrator adds those.
    """

    trial_number: int
    params: JsonObject
    metric: float
    generation_id: str
    attempt_id: str
    # Name of the trial directory inside its phase that the attempt ran in.
    trial_dir: str
    # Frozen evidence provenance recorded when the trial's objective was
    # extracted.
    objective_provenance: JsonObject
    # Digest of the trainer environment this trial ran under.
    trainer_env_digest: str
    # Versioned identity of the exact generated input consumed by the trainer.
    trainer_input: JsonObject
    # Advisory verdicts on the population this selection ranked.
    confound: ConfoundBlock
    # The tracked environment mapping behind ``trainer_env_digest``, or ``None`` when the
    # trial recorded none. Only the ledger trial holds it; winner.yaml keeps the digest.
    trainer_env: dict[str, str] | None = None
    constraints: dict[str, float] = field(default_factory=dict)
    gates: list[JsonObject] = field(default_factory=list)
    # Report-only values the selected trial recorded, by observation name; for
    # a repeats phase, the mean over the members that recorded each name.
    observed: dict[str, float] = field(default_factory=dict)
    # The winning repeat group, or ``None`` for a phase without repeats. With
    # repeats, the scalar fields describe the group's highest-numbered member,
    # ``params`` omits the repeat key, and ``metric`` is the reduced value.
    repeats: RepeatsRecord | None = None


class NoFeasibleTrialError(PhaseSweepError):
    """Raised when no trial in a completed phase satisfies all constraints.

    Its subclasses name why the phase holds no winner.
    """

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class PhaseTrialsFailedError(NoFeasibleTrialError):
    """A counted trial failed, so the phase holds no winner."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class PhaseTrialsInfeasibleError(NoFeasibleTrialError):
    """Only infeasible trials kept the phase from a winner."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class ReplayWithoutFeasibleTrialError(NoFeasibleTrialError):
    """The run launched no trial and the recorded trials it replayed hold no feasible one."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class PhaseAbortRefusedError(PhaseSweepError):
    """Raised when a phase's recorded abort or failure streak stops a run before it launches a trial."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


def _phase_refusal(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    policy_state: _PhasePolicyState,
) -> PhaseAbortRefusedError | None:
    """Return the refusal a run would raise for the phase's recorded abort or failure streak.

    :param Experiment experiment: Config whose bounds judge the recorded trials.
    :param Phase phase: The phase being judged.
    :param optuna.Study study: The phase's study.
    :param _PhasePolicyState policy_state: The study's replayed failure-policy state.
    :return PhaseAbortRefusedError | None: The refusal, or ``None`` when the phase may run.
    """
    abort, retired = _standing_abort(phase, study, policy_state)
    if abort is None or retired:
        return None
    advice = _recovery_advice(experiment, phase, study, abort)
    if policy_state.abort is None:
        # A replayed streak meets the current limit, so only a raised n_trials retires it.
        return PhaseAbortRefusedError(
            f"Phase {phase.name!r} has {abort['consecutive_failures']} consecutive "
            f"failed/infeasible trials, which meets "
            f"max_consecutive_failures={phase.max_consecutive_failures}.",
            action=OperatorAction.FIX_CONFIG,
            remediation=advice,
        )
    return PhaseAbortRefusedError(
        f"Phase {phase.name!r} previously aborted at its accepted "
        f"n_trials={abort['trial_target']}: {as_sentence(abort['cause'])}",
        action=_recovery_action(study, abort),
        remediation=advice,
    )


@dataclass(frozen=True)
class _GroupRanking:
    """The complete repeat groups of one phase study and what selection left out."""

    axis: RepeatAxis
    groups: list[RankedGroup]
    #: Each complete group's members with the values they rank by, by the group's last member.
    members: dict[int, list[tuple[optuna.trial.FrozenTrial, float]]]
    incomplete_group: list[int]
    incomplete_groups: int


def select_winner(
    study: optuna.Study,
    experiment: Experiment,
    *,
    phase_name: str | None = None,
    emit_advisories: bool = True,
) -> SelectedTrial:
    """Select the best feasible COMPLETE trial, or complete repeat group, and assess its confounds.

    Units rank by their value, or a group by its reduced value, toward the goal; an exact tie
    goes to the unit with the lowest draw position.

    :param optuna.Study study: Study of the phase whose winner is selected.
    :param Experiment experiment: Parsed experiment, supplying the goal, bounds and constraints.
    :param str | None phase_name: The phase, which supplies the repeat axis, the advisories and
        the no-winner remedy's retry step; ``None`` selects without them.
    :param bool emit_advisories: Whether to log the confound, edge and cost advisories.
    :raises NoFeasibleTrialError: No trial is COMPLETE within every bound, or with repeats no
        group is complete; the message names the metric bounds and the best value seen.
    :raises TrialEvidenceMissingError: A winning trial's gate results, objective provenance or
        observed values are missing or malformed.
    :return SelectedTrial: The winning trial or group, with the population's confound block.
    """
    phase = next((phase for phase in experiment.phases if phase.name == phase_name), None)
    repeats = None if phase is None else repeat_axis(phase.repeats, phase.sampler.type)
    trials = study.get_trials(deepcopy=False)
    ranking = None if repeats is None else _rank_groups(trials, experiment, repeats)
    scored = (
        [(t, value) for t in trials if (value := _ranked_value(t, experiment)) is not None]
        if ranking is None
        else [pair for group in ranking.groups for pair in ranking.members[group.representative]]
    )
    if not scored:
        message = "No completed trials in phase."
        if ranking is not None:
            size, incomplete = len(ranking.axis.values), ranking.incomplete_groups
            message = (
                f"No complete repeat group: a configuration ranks only when all {size} trials "
                f"(one per repeats.values of {ranking.axis.key!r}) are COMPLETE, feasible and "
                f"within bounds; {plural(incomplete, 'group')} "
                f"{'was' if incomplete == 1 else 'were'} incomplete."
            )
        failed = any(_trial_run_state(trial) == "FAIL" for trial in trials)
        raise (PhaseTrialsFailedError if failed else PhaseTrialsInfeasibleError)(
            message + _metric_bounds_note(trials, experiment),
            remediation=_no_feasible_remedy(experiment, trials, phase),
        )

    survivors = [trial for trial, _ in scored]
    positions = _draw_positions(trials)
    sign = 1.0 if experiment.metric.goal == "minimize" else -1.0
    winning: RankedGroup | None = None
    record: RepeatsRecord | None = None
    if ranking is None:
        best, metric = min(scored, key=lambda pair: (sign * pair[1], positions[pair[0].number]))
    else:
        winning = min(
            ranking.groups,
            key=lambda group: (sign * group.aggregate, min(positions[n] for n in group.numbers)),
        )
        members = ranking.members[winning.representative]
        best, metric = members[-1][0], winning.aggregate
        record = _repeats_record(members, winning, ranking.axis, experiment)

    gates: object = []
    if (raw_gates := best.user_attrs.get(GATES_ATTR)) is not None:
        try:
            gates = json.loads(raw_gates) if isinstance(raw_gates, str) else None
        except json.JSONDecodeError:
            gates = None
    if not isinstance(gates, list) or any(
        not isinstance(item, dict) or type(item.get("passed")) is not bool for item in gates
    ):
        raise TrialEvidenceMissingError(
            f"Winning trial {best.number} has malformed {GATES_ATTR!r} evidence."
        )

    objective_provenance = _trial_objective_provenance(best)
    provenance = {best.number: objective_provenance}
    # Only the winner's record backs the published result. The others feed the
    # advisory evaluation_point check, which reports one it cannot read
    # instead of failing selection over a trial that lost.
    for t in survivors:
        if t is not best:
            with contextlib.suppress(TrialEvidenceMissingError):
                provenance[t.number] = _trial_objective_provenance(t)
    groups = None if ranking is None else ranking.groups
    extractor = experiment.metric.extractor
    confound = _assess_population(
        trials,
        survivors,
        best,
        provenance=provenance,
        read_revision=functools.partial(_read_code_revision, _experiment_dir(experiment)),
        revision_sources=_ranked_revision_sources(study, trials, survivors),
        axis=repeats,
        groups=groups,
        incomplete_group=() if ranking is None else ranking.incomplete_group,
        best_value_select=(
            extractor.select
            if isinstance(extractor, MlflowExtractor) and extractor.select in ("min", "max")
            else None
        ),
    )
    flagged = _describe_flagged(confound, winner_trial=best.number, trials=trials, groups=groups)
    if flagged and emit_advisories:
        log.warning("[%s] %s", phase_name or study.study_name, "; ".join(flagged))
    if phase is not None and emit_advisories:
        params = best.params if winning is None else winning.params
        edge = _edge_advisory(phase, trials, params, persistent=experiment.persistent)
        cost = (
            None
            if winning is None or groups is None
            else _cost_advisory(phase, winning, groups, goal=experiment.metric.goal)
        )
        for advisory in (edge, cost):
            if advisory is not None:
                log.warning("[%s] %s", phase.name, advisory)

    return SelectedTrial(
        trial_number=best.number,
        params={
            name: value
            for name, value in best.params.items()
            if record is None or name != record["key"]
        },
        metric=metric,
        constraints={
            c.name: float(best.user_attrs[constraint_attr(c.name)]) for c in experiment.constraints
        },
        gates=gates,
        generation_id=str(best.user_attrs[GENERATION_ID_ATTR]),
        attempt_id=str(best.user_attrs[ATTEMPT_ID_ATTR]),
        trial_dir=Path(str(best.user_attrs[TRIAL_DIR_ATTR])).name,
        objective_provenance=objective_provenance,
        # Allocation writes both before the trainer can run, so every
        # completed trial carries them.
        trainer_env_digest=str(best.user_attrs[TRAINER_ENV_DIGEST_ATTR]),
        trainer_env=json_text_map(best.user_attrs.get(TRAINER_ENV_ATTR)),
        trainer_input=dict(best.user_attrs[TRAINER_INPUT_ATTR]),
        confound=confound,
        observed=(
            _observed_values(best, subject=f"Winning trial {best.number}")
            if record is None
            else observed_means([member["observed"] for member in record["members"]])
        ),
        repeats=record,
    )


def _cost_advisory(
    phase: Phase,
    winner: RankedGroup,
    groups: Sequence[RankedGroup],
    *,
    goal: typing.Literal["minimize", "maximize"],
) -> str | None:
    """Describe a cheaper configuration within one standard error of the winner's mean.

    The standard error is the phase's pooled run-to-run sd over the square root of the
    winner's group size, from the same noise band the tie check uses
    (:func:`phasesweep.engine.repeats.noise_band`), so a phase has one noise estimate.

    :param Phase phase: Phase declaring a numeric sampled cost key and mean repeats.
    :param RankedGroup winner: Configuration selected by the objective.
    :param Sequence[RankedGroup] groups: Complete feasible configuration groups.
    :param typing.Literal["minimize", "maximize"] goal: Objective direction for breaking cost ties.
    :raises ValueError: The groups rank by median, which the cost-key validator refuses.
    :return str | None: Advisory text, or ``None`` without a cheaper eligible group or cost key.
    """
    key = phase.cost_key
    if key is None:
        return None
    band = noise_band(groups)
    if band is None:
        raise ValueError(f"cost_key {key!r} needs repeats with reduce: mean.")
    winner_se = band.pooled_sd / math.sqrt(winner.spread["n"])
    eligible = [group for group in groups if abs(group.aggregate - winner.aggregate) <= winner_se]

    def cost(group: RankedGroup) -> float:
        """Read the numeric parameter guaranteed by the phase's cost-key validator.

        :param RankedGroup group: Configuration group.
        :return float: Its declared cost.
        """
        value = group.params[key]
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"cost_key {key!r} is not numeric in group {group.representative}.")
        return float(value)

    sign = 1.0 if goal == "minimize" else -1.0
    cheapest = min(eligible, key=lambda group: (cost(group), sign * group.aggregate, group.numbers))
    if cost(cheapest) < cost(winner):
        # The params carry the cheaper cost, so the winner's one value says by how much.
        return (
            f"cost advisory: "
            f"{' '.join(f'{name}={param_text(value)}' for name, value in cheapest.params.items())}"
            " is cheaper than the "
            f"winner's {key}={param_text(winner.params[key])}, with a mean within one standard "
            f"error of the winner's (gap {objective_text(abs(cheapest.aggregate - winner.aggregate))}"
            f", standard error {objective_text(winner_se)}); the selected winner is unchanged"
        )
    return None


def _configured_end(param: SearchParam, value: float, *, upper: bool) -> tuple[float, bool] | None:
    """Return a numeric parameter's configured end on one side, and whether ``value`` sits on it.

    A stepped range sits on its end within half a step of it.

    :param SearchParam param: A searched parameter.
    :param float value: The winner's value.
    :param bool upper: Whether the end is the highest value rather than the lowest.
    :return tuple[float, bool] | None: The end and whether ``value`` is at it, or ``None`` for
        categorical choices that are not all numbers.
    """
    if isinstance(param, CategoricalParam):
        choices = [float_or_none(choice) for choice in param.choices]
        numbers = [choice for choice in choices if choice is not None]
        if len(numbers) != len(choices):
            return None
        end = max(numbers) if upper else min(numbers)
        return end, value == end
    end = float(param.high if upper else param.low)
    return end, abs(end - value) <= (param.step or 0) / 2


def _edge_advisory(
    phase: Phase,
    trials: Sequence[optuna.trial.FrozenTrial],
    params: Mapping[str, object],
    *,
    persistent: bool,
) -> str | None:
    """Say which searched numeric parameters no finished trial tried beyond the winner's value.

    A best value is located only once worse values lie on both sides of it. Every sampler gets
    the one rule, stated in terms of what was tried: a numeric parameter (an int or float range,
    or all-numeric categorical choices) with at least three distinct values across the trials
    that finished, COMPLETE, INFEASIBLE or FAIL, whose winning value is the lowest or highest of
    them. A failed or infeasible trial beyond the winner counts as tried, and an interrupted one
    tried nothing. Choices containing booleans or strings have no numeric order. The repeat
    axis is not searched.

    :param Phase phase: Configured search space.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :param Mapping[str, object] params: The winning configuration's params; for a repeats
        phase, the winning group's.
    :param bool persistent: Whether subsequent runs can keep the finished trials.
    :return str | None: One clause per such parameter, naming the values tried and whether the
        winner sits on the configured end, then how to search past each configured end
        reached; ``None`` when no parameter qualifies.
    """
    finished = [trial for trial in trials if _trial_run_state(trial) in FINISHED_TRIAL_STATES]
    clauses: list[str] = []
    remedies: dict[str, None] = {}
    for name, param in phase.search_space.items():
        value = float_or_none(params.get(name))
        tried = sorted(
            {
                number
                for trial in finished
                if (number := float_or_none(trial.params.get(name))) is not None
            }
        )
        if value is None or len(tried) < 3 or value not in (tried[0], tried[-1]):
            continue
        upper = value == tried[-1]
        configured = _configured_end(param, value, upper=upper)
        if configured is None:
            continue
        end, at_end = configured
        place = (
            f"at the configured {'upper' if upper else 'lower'} bound"
            if at_end
            else f"configured range extends to {param_text(end)}"
        )
        clauses.append(
            f"{'above' if upper else 'below'} the winner's {name}={param_text(params.get(name))} "
            f"(tried {param_text(tried[0])}..{param_text(tried[-1])}, {place})"
        )
        if at_end:
            remedies[_edge_remedy(phase, param, persistent=persistent)] = None
    if not clauses:
        return None
    return "; ".join(["no trial ran " + " or ".join(clauses), *remedies])


def _edge_remedy(phase: Phase, param: SearchParam, *, persistent: bool) -> str:
    """Say how to search beyond the configured end the winner sits on.

    A persistent grid's int or float axis and a range under random or TPE can grow in place.
    An axis Optuna records as categorical or a CMA-ES range needs a separate phase to keep
    the earlier trials. An in-memory run can change its original phase and starts over.

    :param Phase phase: The phase whose winner sits on the end.
    :param SearchParam param: The parameter at its configured end.
    :param bool persistent: Whether subsequent runs can keep the finished trials.
    :return str: The remedy clause.
    """
    sampler = phase.sampler.type
    if not persistent:
        target = " and raise n_trials to the new grid size" if sampler == "grid" else ""
        return (
            f"extend search_space beyond the bound{target} and rerun; {STORAGE_NULL_KEEPS_NOTHING}"
        )
    kept = "; the study keeps its finished trials"
    if sampler == "grid" and _grid_axis_kind(param) != "categorical":
        return f"add values beyond the bound to search_space and raise n_trials to cover the enlarged grid{kept}"
    if sampler == "cmaes":
        return "add a seeded random or TPE phase over the wider range, " + STANDALONE_PHASE.format(
            phase=phase.name
        )
    if isinstance(param, CategoricalParam):
        return "add a phase over values beyond the bound, " + STANDALONE_PHASE.format(
            phase=phase.name
        )
    return f"widen the range in search_space and raise n_trials{kept}"


def _rank_groups(
    trials: Sequence[optuna.trial.FrozenTrial],
    experiment: Experiment,
    axis: RepeatAxis,
) -> _GroupRanking:
    """Group a repeats phase's trials by configuration and keep the complete groups.

    A group is complete when it holds one ranked trial (:func:`_ranked_value`) per repeat value.
    Each draw stands in its group through its latest measurement, including one recovered by
    re-reading an attempt before an unsuccessful retry.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Experiment experiment: Parsed experiment; supplies the eligibility bounds.
    :param RepeatAxis axis: The phase's repeat axis.
    :return _GroupRanking: The complete groups with their members, the eligible trials left in
        incomplete groups, and how many groups were incomplete.
    """
    by_key: dict[str, list[optuna.trial.FrozenTrial]] = {}
    draw_positions = _draw_positions(trials)
    for trial in standing_repeat_attempts(trials):
        if axis.key in trial.params:
            key = group_key(draw_positions[trial.number], trial.params, axis)
            by_key.setdefault(key, []).append(trial)
    groups: list[RankedGroup] = []
    members: dict[int, list[tuple[optuna.trial.FrozenTrial, float]]] = {}
    for found in by_key.values():
        scored = [
            (t, value)
            for t in sorted(found, key=lambda t: t.number)
            if (value := _ranked_value(t, experiment)) is not None
        ]
        # Repeat values are distinct, so one member per value is as many members as values,
        # each value matched.
        if len(scored) == len(found) == len(axis.values) and all(
            any(t.params[axis.key] == value for t in found) for value in axis.values
        ):
            group = ranked_group(
                [(t.number, value) for t, value in scored],
                {name: value for name, value in scored[-1][0].params.items() if name != axis.key},
                axis.reduce,
            )
            groups.append(group)
            members[group.representative] = scored
    ranked = {number for group in groups for number in group.numbers}
    return _GroupRanking(
        axis=axis,
        groups=groups,
        members=members,
        incomplete_group=[
            t.number
            for t in trials
            if t.number not in ranked and _ranked_value(t, experiment) is not None
        ],
        incomplete_groups=len(by_key) - len(groups),
    )


def _repeats_record(
    members: Sequence[tuple[optuna.trial.FrozenTrial, float]],
    group: RankedGroup,
    axis: RepeatAxis,
    experiment: Experiment,
) -> RepeatsRecord:
    """Build the winner's ``repeats`` block from the winning group's members.

    :param Sequence[tuple[optuna.trial.FrozenTrial, float]] members: The group's trials with
        their values, ascending.
    :param RankedGroup group: The winning group.
    :param RepeatAxis axis: The phase's repeat axis.
    :param Experiment experiment: Parsed experiment; names the constraints each member recorded.
    :raises TrialEvidenceMissingError: A member's objective provenance or observed values
        cannot be read.
    :return RepeatsRecord: Key, reducer, spread, and every member's evidence identity.
    """
    return {
        "key": axis.key,
        "reduce": axis.reduce,
        "spread": group.spread,
        "members": [
            {
                "trial_number": t.number,
                "repeat": t.params[axis.key],
                "metric": value,
                "generation_id": str(t.user_attrs[GENERATION_ID_ATTR]),
                "attempt_id": str(t.user_attrs[ATTEMPT_ID_ATTR]),
                "trial_dir": Path(str(t.user_attrs[TRIAL_DIR_ATTR])).name,
                "objective_provenance": _trial_objective_provenance(t),
                "trainer_input": dict(t.user_attrs[TRAINER_INPUT_ATTR]),
                "constraints": {
                    c.name: float(t.user_attrs[constraint_attr(c.name)])
                    for c in experiment.constraints
                },
                "observed": _observed_values(
                    t, subject=f"Trial {t.number} of the winning repeat group"
                ),
            }
            for t, value in members
        ],
    }


def _observed_values(trial: optuna.trial.FrozenTrial, *, subject: str) -> dict[str, float]:
    """Read the report-only values one trial recorded, from its own attributes.

    The values come from the trial, not the current config, so a later edit to
    ``observe`` cannot change what an already-run trial reports.

    :param optuna.trial.FrozenTrial trial: The selected trial, or a member of the winning group.
    :param str subject: How an error names ``trial``, such as ``"Winning trial 3"``.
    :raises TrialEvidenceMissingError: A recorded value is not a finite number.
    :return dict[str, float]: Observed value by observation name, sorted by name.
    """
    recorded = {
        key.removeprefix(OBSERVED_PREFIX): value
        for key, value in sorted(trial.user_attrs.items())
        if key.startswith(OBSERVED_PREFIX) and value is not None
    }
    try:
        return _validate_observed_block(recorded)
    except ValueError as exc:
        raise TrialEvidenceMissingError(
            f"{subject} has a malformed {OBSERVED_PREFIX!r} value: {exc}."
        ) from exc


def _ranked_revision_sources(
    study: optuna.Study,
    trials: Sequence[optuna.trial.FrozenTrial],
    ranked: Sequence[optuna.trial.FrozenTrial],
) -> dict[int, list[str]]:
    """Find the earlier generations that may have trained in each ranked trial's directory.

    The physical launch order includes sibling reading studies that reused the same
    directory and excludes launches after the ranked attempt.

    :param optuna.Study study: The study that ranks the trials.
    :param Sequence[optuna.trial.FrozenTrial] trials: The phase's full trial history.
    :param Sequence[optuna.trial.FrozenTrial] ranked: The trials eligible for selection.
    :return dict[int, list[str]]: Possible contributing generations per ranked trial, oldest first.
    """
    sources: dict[int, list[str]] = {}
    reruns = [trial for trial in ranked if RERUN_OF_ATTR in trial.user_attrs]
    if len(ranked) < 2 or not reruns:
        return sources
    by_number = {trial.number: trial for trial in trials}
    attempts = producing_attempts(phase_studies_for(study))
    launches = directory_launches(attempts)
    for trial in reruns:
        # A malformed ancestor must not turn a code revision advisory into a refusal.
        with contextlib.suppress(ProcessCleanupUncertainError, ValueError):
            directory = _recorded_trial_dir(trial)
            attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
            if directory is None or not isinstance(attempt_id, str):
                continue
            earlier = directory_history(
                launches,
                directory,
                by_number,
                trial,
                attempts,
                attempt_id=attempt_id,
            ).earlier
            if earlier:
                sources[trial.number] = [generation for generation, _ in earlier]
    return sources


def _read_code_revision(artifact_root: Path, generation_id: str) -> RevisionRead:
    """Read the trainer revision one generation recorded, never raising.

    :param Path artifact_root: The experiment's artifact root.
    :param str generation_id: The generation.
    :return RevisionRead: The revision, ``unknown`` when it recorded none, or ``unreadable`` when
        its record is missing or invalid.
    """
    try:
        revision = _load_generation_code_revision(artifact_root, generation_id)
    except WinnerIntegrityError:
        return "unreadable"
    return "unknown" if revision is None else revision


def _ranked_value(trial: optuna.trial.FrozenTrial, experiment: Experiment) -> float | None:
    """Return the value a trial ranks by, if it is a selection candidate within every bound.

    :param optuna.trial.FrozenTrial trial: Persisted trial to classify.
    :param Experiment experiment: Parsed experiment; supplies the metric and constraint bounds.
    :return float | None: The trial's value, or ``None`` when it cannot win.
    """
    if _selection_candidate_identity(trial) is None or trial_bound_violations(trial, experiment):
        return None
    return trial.value


def _metric_bounds_note(trials: Sequence[optuna.trial.FrozenTrial], experiment: Experiment) -> str:
    """Name the metric's viability bounds and the best value seen, for an empty ranking.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Experiment experiment: Parsed experiment; supplies the bounds and the goal.
    :return str: Text naming each set bound, then either the best finite value among the
        trials Optuna holds COMPLETE, infeasible ones included, with its trial number or that
        none has one; empty when the metric has no bounds.
    """
    metric = experiment.metric
    named = [
        f"metric.{label}={value!r}"
        for label, value in (("min", metric.min), ("max", metric.max))
        if value is not None
    ]
    if not named:
        return ""
    sign = 1.0 if metric.goal == "minimize" else -1.0
    seen = [
        (sign * value, t.number, value)
        for t in trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and (value := t.value) is not None
        and math.isfinite(value)
    ]
    note = f" Metric bounds: {', '.join(named)}."
    if not seen:
        return note + " No COMPLETE or INFEASIBLE trial recorded a finite metric value."
    _, number, best = min(seen)
    return note + (
        f" The best value among COMPLETE and INFEASIBLE trials with a finite value is "
        f"{best!r} (trial {number})."
    )
