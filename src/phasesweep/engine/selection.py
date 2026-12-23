"""Winner selection."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import typing
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    SearchParam,
    grid_cardinality,
    inheritance_cell,
)
from phasesweep.engine.artifacts import _warn_environment_drift
from phasesweep.engine.bounds import trial_bound_violations
from phasesweep.engine.code_state import CodeState, trial_code_state
from phasesweep.engine.confound import _assess_population, _describe_flagged
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    StudySchemaMismatchError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.evidence import (
    _selection_candidate_identity,
    _trial_objective_provenance,
    _verify_winner_evidence,
)
from phasesweep.engine.growth import STANDALONE_PHASE
from phasesweep.engine.inherited_measurement import measured_inheritance
from phasesweep.engine.launch_environment import _trainer_finished
from phasesweep.engine.ledger import phase_studies_for, producer_studies_for
from phasesweep.engine.optuna import (
    _draw_positions,
    _grid_axis_kind,
    _trial_count_state,
    _trial_run_state,
    _trial_target,
    _untried_draws,
    taken_rows,
)
from phasesweep.engine.paths import (
    TRIALS_CSV_FILENAME,
    _experiment_dir,
    _trial_dir_reference,
    _trials_csv_path,
)
from phasesweep.engine.repeats import (
    RankedGroup,
    RepeatAxis,
    RepeatsRecord,
    group_labels_for,
    noise_band,
    observed_means,
    ranked_group,
    repeat_axis,
    standing_repeat_attempts,
    study_repeat_axis,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    METRIC_EXTRACTOR_LABEL,
    OBSERVED_PREFIX,
    RERUN_OF_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    Winner,
    _failure_reason_starts,
    _finished_trials,
    _recorded_trial_dir,
    _required_trial_dir,
    _validate_observed_block,
    _winning_trials,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _AcceptedPartialDecision,
    _at_accepted_partial_target,
    _failed_draws,
    _failure_advice,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _PhasePolicyState,
    _raise_answer,
    _raised_target_step,
    _recovery_action,
    _recovery_advice,
    _standing_abort,
    _tripped_streak,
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
    ProcessCleanupUncertainError,
    as_sentence,
    unreadable_objective_step,
)
from phasesweep.evidence.models import MlflowExtractor
from phasesweep.runtime.json import (
    canonical_json_sha256,
    json_map,
    number_or_none,
)
from phasesweep.runtime.terminal import (
    PhaseWarning,
    display_path,
    objective_text,
    param_facts,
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
    :param Phase | None phase: Phase supplying its trials.csv and trial budget, if known.
    :return str: Operator steps for the failures, bounds and storage.
    """
    evidence = (
        f"Inspect the phase's {TRIALS_CSV_FILENAME}."
        if phase is None
        else f"Inspect {display_path(_trials_csv_path(experiment, phase.name))}."
    )
    if not experiment.persistent:
        if any(_failure_reason_starts(t, f"{METRIC_EXTRACTOR_LABEL}: ") for t in trials):
            return f"{evidence} {unreadable_objective_step(persistent=False)}"
        return f"{evidence} Fix the failure, or the metric bounds or constraints, then rerun."
    infeasible = [t for t in trials if _trial_count_state(t, experiment) == "INFEASIBLE"]
    if infeasible:
        step = None
        if phase is not None:
            # A failed draw may still pass the bounds, unless a member outside them rules out its group.
            groups = group_labels_for(trials, repeat_axis(phase.repeats, phase.sampler.type))
            ruled_out = {groups.get(trial.number) for trial in infeasible} - {None}
            if any(groups.get(t.number) not in ruled_out for t in _failed_draws(trials)):
                step = _raised_target_step(phase, trials)
        return f"{evidence} {REJUDGE_BOUNDS_STEP}{'' if step is None else f' Otherwise, {step}'}"
    advice = (
        _failure_advice(trials, None, "raise the phase's n_trials and rerun.")
        if phase is None
        else _failure_advice(trials, phase.name, _raised_target_step(phase, trials))
    )
    return f"{evidence} {advice}"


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
    if abort is None or retired or retries_ended(study, experiment, phase):
        return None
    advice = _recovery_advice(experiment, phase, study, abort)
    trials = study.get_trials(deepcopy=False)
    answer = _raise_answer(phase, trials, abort)
    policy = abort["policy"]
    assert isinstance(policy, str)  # an abort, recorded or replayed, names its policy
    if policy_state.abort is None:
        # A replayed streak meets the current limit and awaits no cleanup: a config change retires it.
        return PhaseAbortRefusedError(
            f"Phase {phase.name!r} has {abort['consecutive_failures']} consecutive "
            f"failed/infeasible trials, which meets "
            f"max_consecutive_failures={phase.max_consecutive_failures}.",
            action=OperatorAction.FIX_CONFIG,
            remediation=advice,
            phase=phase.name,
            abort_policy=policy,
            retiring_raise=answer.retiring_raise,
            exhausted_target=answer.exhausted_target,
            raised_n_trials=answer.raised_n_trials,
        )
    return PhaseAbortRefusedError(
        f"Phase {phase.name!r} previously aborted at its accepted "
        f"n_trials={abort['trial_target']}: {as_sentence(abort['cause'])}",
        action=_recovery_action(study, abort),
        remediation=advice,
        phase=phase.name,
        abort_policy=policy,
        retiring_raise=answer.retiring_raise,
        exhausted_target=answer.exhausted_target,
        raised_n_trials=answer.raised_n_trials,
    )


@dataclass(frozen=True)
class _GroupRanking:
    """The complete repeat groups of one phase study and what selection left out."""

    axis: RepeatAxis
    groups: list[RankedGroup]
    #: Each complete group's members with the values they rank by, by the group's last member.
    members: dict[int, list[tuple[optuna.trial.FrozenTrial, float]]]
    standing: dict[int, list[optuna.trial.FrozenTrial]]
    incomplete_group: list[int]


@dataclass(frozen=True)
class StudyRanking:
    """One phase study ranked as recorded: the winning trial or group, and what it left out."""

    trials: list[optuna.trial.FrozenTrial]
    #: The study's repeat groups, complete and not, or ``None`` when it has no repeat axis.
    groups: _GroupRanking | None
    #: Every trial, or complete-group member, that ranks, with the value it ranks by.
    scored: list[tuple[optuna.trial.FrozenTrial, float]]
    #: The winning trial, or the winning group's members ascending; empty when nothing ranks.
    members: list[tuple[optuna.trial.FrozenTrial, float]]
    #: The winning group, when the phase has repeats and one ranks.
    group: RankedGroup | None


def rank_study(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase | None,
) -> StudyRanking:
    """Rank a study's feasible COMPLETE trials, or its complete repeat groups, and pick the best.

    Nothing ranks while a result taken from a parent is all the study has (:func:`_only_taken_is_left`). An exact tie in the signed value goes to the lowest draw position. A study with a
    recorded identity ranks its own repeat groups, so a sibling's new config cannot regroup it.

    :param optuna.Study study: Study of the phase being ranked.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase | None phase: Phase supplying the repeat axis of a study without a record, or
        ``None`` to rank single trials.
    :return StudyRanking: The ranking, whose ``members`` is empty when nothing ranks.
    """
    trials = study.get_trials(deepcopy=False)
    axis = None if phase is None else study_repeat_axis(study, phase)
    groups = None if axis is None else _rank_groups(trials, experiment, axis)
    scored = (
        [(t, value) for t in trials if (value := _ranked_value(t, experiment)) is not None]
        if groups is None
        else [pair for group in groups.groups for pair in groups.members[group.representative]]
    )
    if not scored or _only_taken_is_left(trials, taken_rows(study)):
        return StudyRanking(trials, groups, [], [], None)
    positions = _draw_positions(trials)
    sign = 1.0 if experiment.metric.goal == "minimize" else -1.0
    if groups is None:
        best = min(scored, key=lambda pair: (sign * pair[1], positions[pair[0].number]))
        return StudyRanking(trials, groups, scored, [best], None)
    winning = min(
        groups.groups,
        key=lambda group: (sign * group.aggregate, min(positions[n] for n in group.numbers)),
    )
    return StudyRanking(trials, groups, scored, groups.members[winning.representative], winning)


def _only_taken_is_left(trials: Sequence[optuna.trial.FrozenTrial], taken: Container[int]) -> bool:
    """Say whether a phase launched trials, none of whose trainers finished, beside a taken result.

    A phase that trains the configuration it inherits learns from it whether the trainer still works. One that takes that result does not, so it needs another trial whose trainer finished before later phases build on it.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :param Container[int] taken: The numbers of its trials taken from a parent's winner.
    :return bool: Whether the taken result is all the phase has to select from.
    """
    finished = _finished_trials(trials)
    own = [trial for trial in finished if trial.number not in taken]
    return 0 < len(own) < len(finished) and not any(map(_trainer_finished, own))


def has_partial_result(study: optuna.Study, experiment: Experiment, phase: Phase) -> bool:
    """Say whether a phase cut short of its target has a result of its own to accept.

    A result taken from a parent's winner is none: accepted alone, it would end the phase's search before any of its trials measured anything.

    :param optuna.Study study: The phase's study, live or an in-memory copy.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :return bool: Whether a trial the phase trained ranks, in a complete group under repeats.
    """
    taken = taken_rows(study)
    return any(
        trial.number not in taken for trial, _ in rank_study(study, experiment, phase).scored
    )


def accepted_partial(
    study: optuna.Study, experiment: Experiment, phase: Phase
) -> _AcceptedPartialDecision | None:
    """Return the accepted partial result that ends the phase short of its target, if one does.

    It stands for what the phase measured, so it ends nothing once a changed bound or gate leaves no result of its own (:func:`has_partial_result`): the phase then trains the rest of its target.

    :param optuna.Study study: The phase's study, live or an in-memory copy.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: Phase whose target and opt-in are judged.
    :return _AcceptedPartialDecision | None: The decision, or ``None`` when the phase continues.
    """
    decision = _load_accepted_partial_decision(study)
    if not _at_accepted_partial_target(decision, phase):
        return None
    return decision if has_partial_result(study, experiment, phase) else None


def retries_ended(study: optuna.Study, experiment: Experiment, phase: Phase) -> bool:
    """Say whether a failure streak only ended a phase's retries, so the phase is complete.

    The failure limit saves the training a broken phase would waste. Once every draw was tried
    and a trial can win, only retries are left to save: withholding the winner would help nothing. The abort is recorded as any other and judged here, so a corrected
    bound, a later success or a config that retires it needs no rule of its own.

    :param optuna.Study study: The phase's study, live or an in-memory copy.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :return bool: Whether the phase stops at the limit with a result that stands.
    """
    abort, retired = _standing_abort(phase, study, _load_phase_policy_state(study, experiment))
    return (
        abort is not None
        and not retired
        and _tripped_streak(abort) is not None
        and not _untried_draws(phase, study.get_trials(deepcopy=False))
        and bool(rank_study(study, experiment, phase).members)
    )


def effective_target(study: optuna.Study | None, experiment: Experiment, phase: Phase) -> int:
    """Return the finished trials that complete a phase, once the failure limit ended its retries too.

    A report reads it for a damaged study as well, whose failure streak then ends nothing.

    :param optuna.Study | None study: The phase's study, live or an in-memory copy, or ``None``
        before it has one.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :return int: The finished count once the retries ended, else :func:`_trial_target`.
    """
    if study is None:
        return _trial_target(phase, ())
    trials = study.get_trials(deepcopy=False)
    with contextlib.suppress(StudySchemaMismatchError):
        if retries_ended(study, experiment, phase):
            return len(_finished_trials(trials))
    return _trial_target(phase, trials)


def trials_left(study: optuna.Study, experiment: Experiment, phase: Phase) -> int:
    """Count the finished trials a recorded phase still needs: none once it is over, however it ended.

    :param optuna.Study study: The phase's study, live or an in-memory copy.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :return int: The trials up to :func:`effective_target`, or 0 for an accepted partial result.
    """
    if accepted_partial(study, experiment, phase) is not None:
        return 0
    finished = len(_finished_trials(study.get_trials(deepcopy=False)))
    return max(0, effective_target(study, experiment, phase) - finished)


def select_winner(
    study: optuna.Study,
    experiment: Experiment,
    *,
    phase_name: str | None = None,
    inherited: Mapping[str, Winner] | None = None,
    emit_advisories: bool = True,
    verify_evidence: bool = False,
) -> Winner:
    """Materialize the winner :func:`rank_study` picks, with its evidence and confounds.

    :param optuna.Study study: Study of the phase whose winner is selected.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param str | None phase_name: Phase supplying repeat axis, advisories and retry step, or
        ``None`` for none of them.
    :param Mapping[str, Winner] | None inherited: The phase's parents' winners, for the
        inherited-configuration advisory, defaults to None.
    :param bool emit_advisories: Whether to log the confound, edge, cost and inherited-configuration advisories.
    :param bool verify_evidence: Whether to verify the selected files and warn on environment drift.
    :raises NoFeasibleTrialError: No COMPLETE trial within every bound, or no complete group.
    :raises TrialEvidenceMissingError: A winning trial's gates, provenance or observed values
        are missing or malformed.
    :return Winner: The winning trial or group before composing inherited overrides.
    """
    phase = next((phase for phase in experiment.phases if phase.name == phase_name), None)
    ranking = rank_study(study, experiment, phase)
    trials, ranked, winning = ranking.trials, ranking.groups, ranking.group
    if not ranking.members:
        message = "No completed trials in phase."
        if _only_taken_is_left(trials, taken_rows(study)):
            message = "Every trial this phase trained failed; only its parent's result is left."
        elif ranked is not None:
            size, incomplete = len(ranked.axis.values), len(ranked.standing) - len(ranked.groups)
            message = (
                f"No complete repeat group: a configuration ranks only when all {size} trials "
                f"(one per repeats.values of {ranked.axis.key!r}) are COMPLETE, feasible and "
                f"within bounds; {plural(incomplete, 'group')} "
                f"{'was' if incomplete == 1 else 'were'} incomplete."
            )
        failed = any(_trial_run_state(trial) == "FAIL" for trial in trials)
        answer = None if phase is None else _raise_answer(phase, trials, None)
        raise (PhaseTrialsFailedError if failed else PhaseTrialsInfeasibleError)(
            message + _metric_bounds_note(trials, experiment),
            remediation=_no_feasible_remedy(experiment, trials, phase),
            phase=phase_name,
            exhausted_target=None if answer is None else answer.exhausted_target,
            raised_n_trials=(
                answer.raised_n_trials if answer is not None and experiment.persistent else None
            ),
        )

    survivors = [trial for trial, _ in ranking.scored]
    best, metric = ranking.members[-1]
    record: RepeatsRecord | None = None
    if ranked is not None and winning is not None:
        metric = winning.aggregate
        record = _repeats_record(ranking.members, winning, ranked.axis, experiment)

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
    groups = None if ranked is None else ranked.groups
    extractor = experiment.metric.extractor
    confound = _assess_population(
        trials,
        survivors,
        best,
        provenance=provenance,
        code_sources=_ranked_code_sources(study, trials, survivors, _experiment_dir(experiment)),
        axis=None if ranked is None else ranked.axis,
        groups=groups,
        incomplete_group=() if ranked is None else ranked.incomplete_group,
        best_value_select=(
            extractor.select
            if isinstance(extractor, MlflowExtractor) and extractor.select in ("min", "max")
            else None
        ),
    )
    flagged = _describe_flagged(confound, winner_trial=best.number, trials=trials, groups=groups)
    if flagged and emit_advisories:
        log.warning(PhaseWarning(phase_name or study.study_name, "; ".join(flagged)))
    environment_digest = str(best.user_attrs[TRAINER_ENV_DIGEST_ATTR])
    trial_dir = _trial_dir_reference(_required_trial_dir(best))
    winner = Winner(
        trial_number=best.number,
        params={
            name: value
            for name, value in best.params.items()
            if record is None or name != record["key"]
        },
        effective_overrides={},
        metric=metric,
        constraints={
            c.name: float(best.user_attrs[constraint_attr(c.name)]) for c in experiment.constraints
        },
        gates=gates,
        generation_id=str(best.user_attrs[GENERATION_ID_ATTR]),
        attempt_id=str(best.user_attrs[ATTEMPT_ID_ATTR]),
        trial_dir=trial_dir,
        objective_provenance=objective_provenance,
        trainer_env_digest=environment_digest,
        trainer_input=dict(best.user_attrs[TRAINER_INPUT_ATTR]),
        confound=confound,
        observed=(
            _observed_values(best, subject=f"Winning trial {best.number}")
            if record is None
            else observed_means([member["observed"] for member in record["members"]])
        ),
        repeats=record,
    )
    if phase is not None and emit_advisories:
        edge = _edge_advisory(phase, trials, winner.params, persistent=experiment.persistent)
        cost = (
            None
            if winning is None or groups is None
            else _cost_advisory(phase, winning, groups, goal=experiment.metric.goal)
        )
        short = len(_finished_trials(trials)) < effective_target(study, experiment, phase)
        start = _inherited_advisory(experiment, phase, winner, inherited or {}, short=short)
        facts = []
        for advisory in (edge, cost, start):
            if advisory is not None:
                log.warning(PhaseWarning(phase.name, advisory.text))
                facts.append(advisory.fact)
        winner.advisory_facts = tuple(facts)
    if verify_evidence:
        assert phase is not None
        _verify_winner_evidence(experiment, phase, winner)
        _warn_environment_drift(
            experiment,
            phase.name,
            environment_digest,
            json_map(best.user_attrs.get(TRAINER_ENV_ATTR), str),
        )
    return winner


@dataclass(frozen=True)
class Advisory:
    """What a selection found about its winner, and the clauses that follow the finding.

    ``show-winners`` and MCP results carry :attr:`text`; the run summary names only the fact.
    """

    fact: str
    #: The clauses after the fact: the remedies, or the note that the winner is unchanged.
    rest: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """Join the fact to the clauses after it with ``; ``.

        :return str: The whole advisory.
        """
        return "; ".join([self.fact, *self.rest])


def _cost_advisory(
    phase: Phase,
    winner: RankedGroup,
    groups: Sequence[RankedGroup],
    *,
    goal: typing.Literal["minimize", "maximize"],
) -> Advisory | None:
    """Describe a cheaper configuration within one standard error of the winner's mean.

    The standard error uses the tie check's :func:`phasesweep.engine.repeats.noise_band`.

    :param Phase phase: Phase declaring a numeric sampled cost key and mean repeats.
    :param RankedGroup winner: Configuration selected by the objective.
    :param Sequence[RankedGroup] groups: Complete feasible configuration groups.
    :param typing.Literal["minimize", "maximize"] goal: Objective direction for breaking cost ties.
    :raises ValueError: The groups rank by median, which the cost-key validator refuses.
    :return Advisory | None: The advisory, or ``None`` without a cheaper group or a cost key.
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
        """Read the numeric cost parameter the cost-key validator guarantees.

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
        return Advisory(
            f"cost advisory: "
            f"{' '.join(param_facts(cheapest.params))}"
            " is cheaper than the "
            f"winner's {key}={param_text(winner.params[key])}, with a mean within one standard "
            f"error of the winner's (gap {objective_text(abs(cheapest.aggregate - winner.aggregate))}"
            f", standard error {objective_text(winner_se)})",
            ("the selected winner is unchanged",),
        )
    return None


def _configured_end(param: SearchParam, value: float, *, upper: bool) -> tuple[float, bool] | None:
    """Return a numeric parameter's configured end on one side, and whether ``value`` sits on it.

    A stepped range sits on its end within half a step of it.

    :param SearchParam param: A searched parameter.
    :param float value: The winner's value.
    :param bool upper: Whether the end is the highest value rather than the lowest.
    :return tuple[float, bool] | None: The end and whether ``value`` is at it, or ``None`` for
        non-numeric categorical choices.
    """
    if isinstance(param, CategoricalParam):
        choices = [number_or_none(choice) for choice in param.choices]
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
) -> Advisory | None:
    """Say which searched numeric parameters no finished trial tried beyond the winner's value.

    A parameter qualifies when its winning value is the lowest or highest of at least three
    distinct values across finished trials, and a failed or infeasible trial counts as tried.

    :param Phase phase: Configured search space.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :param Mapping[str, object] params: The winning params, the winning group's for repeats.
    :param bool persistent: Whether subsequent runs can keep the finished trials.
    :return Advisory | None: One clause per qualifying parameter as the fact, then the remedy for
        each configured end reached, or ``None`` when none qualifies.
    """
    finished = _finished_trials(trials)
    clauses: list[str] = []
    remedies: dict[str, None] = {}
    for name, param in phase.search_space.items():
        value = number_or_none(params.get(name))
        tried = sorted(
            {
                number
                for trial in finished
                if (number := number_or_none(trial.params.get(name))) is not None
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
        if at_end and not upper and value == 0:
            # Weight decay, dropout and the like stop at 0, which only the operator knows.
            place += "; ignore if no value below 0 is valid"
        clauses.append(
            f"{'above' if upper else 'below'} the winner's {name}={param_text(params.get(name))} "
            f"(tried {param_text(tried[0])}..{param_text(tried[-1])}, {place})"
        )
        if at_end:
            remedies[_search_further(phase, [name], persistent=persistent, beyond=True)] = None
    if not clauses:
        return None
    return Advisory("no trial ran " + " or ".join(clauses), tuple(remedies))


def _search_further(phase: Phase, grow: Sequence[str], *, persistent: bool, beyond: bool) -> str:
    """Say how to search further in a phase, with new values for the searched keys in ``grow``.

    The edge and inherited-configuration advisories both take their remedy from here, so they agree on what a study accepts in place: a raised ``n_trials``, new values on a grid's int or float axis, or a wider range for another sampler. Optuna refuses new choices for a categorical axis and a new range under CMA-ES, which take a phase of their own.

    :param Phase phase: The phase to search further.
    :param Sequence[str] grow: Searched keys that need values ``search_space`` lacks; empty when more trials over the same space are enough.
    :param bool persistent: Whether subsequent runs can keep the finished trials.
    :param bool beyond: Whether the new values lie beyond a configured bound.
    :return str: The remedy clause.
    """
    grid = phase.sampler.type == "grid"
    where = " beyond the bound" if beyond else ""
    if not persistent:
        if not grow:
            return f"raise n_trials and rerun; {STORAGE_NULL_KEEPS_NOTHING}"
        target = " and raise n_trials to the new grid size" if grid else ""
        return f"extend search_space{where}{target} and rerun; {STORAGE_NULL_KEEPS_NOTHING}"
    if not grow:
        return "raise n_trials to search further"
    standalone = STANDALONE_PHASE.format(phase=phase.name)
    if phase.sampler.type == "cmaes":
        return f"add a seeded random or TPE phase over the wider range, {standalone}"
    in_place = [
        name
        for name in grow
        if (grid and _grid_axis_kind(phase.search_space[name]) != "categorical")
        or (not grid and not isinstance(phase.search_space[name], CategoricalParam))
    ]
    choices = [name for name in grow if name not in in_place]
    # Name the keys only when the two ways split them.
    split = bool(in_place and choices)
    remedies = []
    if in_place:
        keys = f" of {', '.join(in_place)}" if split else ""
        remedies.append(
            f"add values{keys}{where} to search_space and raise n_trials to cover the enlarged grid"
            if grid
            else "widen the range in search_space and raise n_trials"
        )
    if choices:
        keys = f" of {', '.join(choices)}" if split else ""
        values = "values beyond the bound" if beyond else "other values"
        remedies.append(f"add a phase over {values}{keys}, {standalone}")
    return "; or ".join(remedies)


def _inherited_advisory(
    experiment: Experiment,
    phase: Phase,
    winner: Winner,
    inherited: Mapping[str, Winner],
    *,
    short: bool,
) -> Advisory | None:
    """Say when a phase's winner is no better than the configuration it inherited, as a parent measured it.

    The parent is the one :func:`phasesweep.engine.inherited_measurement.measured_inheritance` finds among finished measurements under the same recorded trainer environment. A searched key no config layer sets ran at the trainer's own default in the parent, which is the phase's starting point for it too, so it is named instead of valued. Without such a parent, or with a fixed override that changes the input, there is nothing to compare and nothing is said. Only identical sets of attempts represent the same measurement. A stop between repeat members can leave a child with some members from an earlier parent winner even when the last member matches.

    :param Experiment experiment: The winner's producing config.
    :param Phase phase: The phase whose winner is judged.
    :param Winner winner: The selected trial or repeat group.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :param bool short: Whether an accepted timeout ended the phase short of its target.
    :return Advisory | None: The advisory, or ``None`` when the winner is better or no parent measured the configuration.
    """
    if winner.trainer_env_digest is None:
        return None
    found = measured_inheritance(
        experiment,
        phase,
        inherited,
        environment=lambda parent: parent.trainer_env_digest == winner.trainer_env_digest,
    )
    if found is None:
        return None
    parent, measured, baselines, defaults, _cells = found
    metric, params = winner.metric, inheritance_cell(phase, winner.params)
    sign = 1.0 if experiment.metric.goal == "minimize" else -1.0
    if sign * metric < sign * measured.metric:
        return None
    # A whole grid has tried every value it holds, so searching further needs new ones; a
    # partial grid still has cells for a raised n_trials.
    whole_grid = phase.sampler.type == "grid" and phase.n_trials >= grid_cardinality(phase)
    grow = list(phase.search_space) if whole_grid else []
    name = experiment.metric.name
    # A winner at the inherited values is the parent's configuration measured again, so the
    # parent's winner is no alternative to it. Values match by the canonical JSON that decides
    # whether a search space contains a baseline (`space_contains`), under which a boolean and
    # the integer 1 differ as they do on the trainer's wire. A trainer's own default is not
    # known here, so a winner is never called the same configuration over one.
    same = not defaults and all(
        key in params and canonical_json_sha256(params[key]) == canonical_json_sha256(value)
        for key, value in baselines.items()
    )

    def attempts(source: Winner) -> set[str | None]:
        """Name the attempts a winner stands on.

        :param Winner source: The phase's winner or its parent's.
        :return set[str | None]: One attempt, or one per repeat member.
        """
        return set(_winning_trials(source.trial_number, source.attempt_id, source.repeats).values())

    taken = winner.attempt_id is not None and attempts(winner) == attempts(measured)
    outcome = None if winner.confound is None else winner.confound["checks"]["survivorship"]
    ended = None if outcome is None else outcome["detail"]
    if (
        ended is not None
        and (taken or same)
        and ended["failed"]
        and (ended["ranked"], ended["infeasible"]) == (1, 0)
    ):
        # The comparison says nothing about the new values when none of them measured anything.
        opening = (
            f"no new configuration was measured, {plural(ended['failed'], 'configuration')} failed"
        )
        further = (
            "fix the failure, then raise n_trials and rerun"
            if experiment.persistent
            else f"fix the failure and rerun; {STORAGE_NULL_KEEPS_NOTHING}"
        )
    else:
        opening = "no trial beat the configuration it inherited"
        further = (
            "remove allow_incomplete_on_timeout and rerun to finish the phase"
            if short and experiment.persistent
            else _search_further(phase, grow, persistent=experiment.persistent, beyond=False)
        )
    remedies = [further]
    if not same and experiment.phases_inheriting(phase.name):
        remedies.append(f"or point later phases' `inherits` at `{parent}`")
    where = [
        *([f"at {' '.join(param_facts(baselines))}"] if baselines else []),
        *([f"with {', '.join(defaults)} left to the trainer's defaults"] if defaults else []),
    ]

    if taken:
        return Advisory(
            f"{opening}: the winner, {name} "
            f"{objective_text(metric)}, is {parent} winner trial {measured.trial_number}, "
            + " ".join(["taken", *where, "instead of training it again"]),
            tuple(remedies),
        )
    return Advisory(
        f"{opening}: winner {name} {objective_text(metric)}"
        f"{' is that configuration measured again' if same else ''}, "
        f"{parent} winner trial {measured.trial_number} measured "
        f"{objective_text(measured.metric)} {', '.join(where)}",
        tuple(remedies),
    )


def _rank_groups(
    trials: Sequence[optuna.trial.FrozenTrial],
    experiment: Experiment,
    axis: RepeatAxis,
) -> _GroupRanking:
    """Group a repeats phase's trials by configuration and keep the complete groups.

    A group is complete when it holds one ranked trial (:func:`_ranked_value`) per repeat value.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Experiment experiment: Parsed experiment supplying the eligibility bounds.
    :param RepeatAxis axis: The phase's repeat axis.
    :return _GroupRanking: Every group's standing trials, the complete groups, and the eligible
        trials in incomplete groups.
    """
    labels = group_labels_for(trials, axis)
    standing: dict[int, list[optuna.trial.FrozenTrial]] = {}
    for trial in standing_repeat_attempts(trials):
        if (label := labels.get(trial.number)) is not None:
            standing.setdefault(label, []).append(trial)
    groups: list[RankedGroup] = []
    members: dict[int, list[tuple[optuna.trial.FrozenTrial, float]]] = {}
    for found in standing.values():
        found.sort(key=lambda trial: trial.number)
        scored = [(t, value) for t in found if (value := _ranked_value(t, experiment)) is not None]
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
        standing=standing,
        incomplete_group=[
            t.number
            for t in trials
            if t.number not in ranked and _ranked_value(t, experiment) is not None
        ],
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
    :param Experiment experiment: Parsed experiment naming the constraints each member recorded.
    :raises TrialEvidenceMissingError: A member's provenance or observed values are unreadable.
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
                "trial_dir": _trial_dir_reference(_required_trial_dir(t)),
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

    The values come from the trial, not the current config, so editing ``observe`` cannot
    change what a run trial reports.

    :param optuna.trial.FrozenTrial trial: The selected trial, or a winning-group member.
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


def _ranked_code_sources(
    study: optuna.Study,
    trials: Sequence[optuna.trial.FrozenTrial],
    ranked: Sequence[optuna.trial.FrozenTrial],
    root: Path,
) -> dict[int, list[CodeState | None]]:
    """Find the code states of earlier attempts that may have trained in each ranked trial's directory.

    :param optuna.Study study: The study that ranks the trials.
    :param Sequence[optuna.trial.FrozenTrial] trials: The phase's full trial history.
    :param Sequence[optuna.trial.FrozenTrial] ranked: The trials eligible for selection.
    :param Path root: The artifact root where the tree is now.
    :return dict[int, list[CodeState | None]]: Each earlier attempt's recorded state per ranked
        trial, oldest first, ``None`` for an attempt that recorded none.
    """
    sources: dict[int, list[CodeState | None]] = {}
    # A row taken from a parent's winner carries no link to the attempts before it; its producer does.
    taken = taken_rows(study)
    reruns = [
        trial for trial in ranked if RERUN_OF_ATTR in trial.user_attrs or trial.number in taken
    ]
    if len(ranked) < 2 or not reruns:
        return sources
    by_number = {trial.number: trial for trial in trials}
    attempts = producing_attempts(producer_studies_for(phase_studies_for(study)), root=root)
    launches = directory_launches(attempts, root)
    for trial in reruns:
        # A malformed ancestor must not turn a code revision advisory into a refusal.
        with contextlib.suppress(ProcessCleanupUncertainError, ValueError):
            directory = _recorded_trial_dir(trial, root)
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
                sources[trial.number] = [
                    trial_code_state(attempts[identity].trial) if identity in attempts else None
                    for _, identity in earlier
                ]
    return sources


def _ranked_value(trial: optuna.trial.FrozenTrial, experiment: Experiment) -> float | None:
    """Return the value a trial ranks by, if it is a selection candidate within every bound.

    :param optuna.trial.FrozenTrial trial: Persisted trial to classify.
    :param Experiment experiment: Parsed experiment supplying the metric and constraint bounds.
    :return float | None: The trial's value, or ``None`` when it cannot win.
    """
    if _selection_candidate_identity(trial) is None or trial_bound_violations(trial, experiment):
        return None
    return trial.value


def _metric_bounds_note(trials: Sequence[optuna.trial.FrozenTrial], experiment: Experiment) -> str:
    """Name the metric's viability bounds and the best value seen, for an empty ranking.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Experiment experiment: Parsed experiment supplying the bounds and the goal.
    :return str: Each set bound and the best finite COMPLETE value with its trial number, or
        empty when the metric has no bounds.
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
