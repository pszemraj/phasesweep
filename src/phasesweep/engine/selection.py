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
    draws_whole_space,
    space_size,
)
from phasesweep.engine.artifacts import _warn_environment_drift
from phasesweep.engine.bounds import trial_bound_violations
from phasesweep.engine.code_state import CodeState, trial_code_state
from phasesweep.engine.confound import _assess_population, _describe_flagged
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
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
from phasesweep.engine.launch_environment import _trainer_finished
from phasesweep.engine.ledger import experiment_studies_for
from phasesweep.engine.optuna import (
    DrawHistory,
    TrialBudget,
    _draw_positions,
    _trial_count_state,
    _trial_run_state,
    borrowed_rows,
    taken_rows,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _trial_dir_reference,
)
from phasesweep.engine.repeats import (
    RankedGroup,
    RepeatAxis,
    RepeatsRecord,
    configuration_slots,
    group_labels_for,
    noise_band,
    observed_means,
    ranked_group,
    standing_repeat_attempts,
    study_repeat_axis,
)
from phasesweep.engine.state import (
    ASSUMED_ATTR,
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    OBSERVED_PREFIX,
    RERUN_OF_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    Winner,
    _finished_trials,
    _recorded_trial_dir,
    _required_trial_dir,
    _validate_observed_block,
    _winning_trials,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _AcceptedPartialDecision,
    _allocated_generations,
    _at_accepted_partial_target,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _PhasePolicyState,
    _standing_abort,
    _tripped_streak,
    stopped_on_an_error,
    with_next_launch,
)
from phasesweep.engine.trainings import measured_start
from phasesweep.engine.trial_dirs import (
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.errors import ProcessCleanupUncertainError, as_sentence
from phasesweep.evidence.models import MlflowExtractor
from phasesweep.runtime.json import (
    canonical_json_sha256,
    json_map,
    number_or_none,
)
from phasesweep.runtime.terminal import (
    PhaseWarning,
    objective_text,
    param_facts,
    param_text,
    plural,
)

log = logging.getLogger("phasesweep.engine.selection")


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
    if abort is None or retired or retries_ended(study, experiment, phase, standing_abort=abort):
        return None
    trials = study.get_trials(deepcopy=False)
    ended_by = trials[policy_state.streak[-1]].user_attrs.get(GENERATION_ID_ATTR)
    if policy_state.abort is None or ended_by not in _allocated_generations(study):
        # Only the current limit or bounds make this streak an abort, or a kept trial ended it: no
        # earlier run stopped on it.
        lead = "launches no trial"
    else:
        finished = sum(ASSUMED_ATTR not in row.user_attrs for row in _finished_trials(trials))
        stopped_at = phase.model_copy(update={"n_trials": abort["trial_target"]})
        requested = DrawHistory(trials).requested(stopped_at)
        lead = f"stopped in an earlier run after {finished} of {requested} trials"

    def stopped(cause: object) -> str:
        """Say what stops the phase and what launches it again.

        :param object cause: Why it stops.
        :return str: The refusal's text.
        """
        text = f"Phase {phase.name!r} {lead}: {as_sentence(cause)}"
        return with_next_launch(text, experiment, phase, study, abort)

    return PhaseAbortRefusedError(
        stopped(abort["cause"]),
        path_free=(
            None
            if abort["policy"] in ("max_consecutive_failures", "unsafe_process_cleanup")
            else stopped(stopped_on_an_error(policy_state.streak[-1]))
        ),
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

    Nothing ranks while the one configuration a phase took is all the study has (:func:`_only_taken_is_left`). An exact tie in the signed value goes to the lowest draw position. A study with a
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
    if not scored or _only_taken_is_left(study, phase):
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


def _only_taken_is_left(study: optuna.Study, phase: Phase | None) -> bool:
    """Say whether a phase launched trials, none of whose trainers finished, for values that still have no result, beside one taken configuration.

    A phase that trains the configuration it inherits learns from it whether the trainer still works. One that takes that result does not, so it needs another trial whose trainer finished before later phases build on it. Results of several configurations are a search, which a new value that crashes does not undo. A phase of one configuration has no other trial to learn from, so the taken result is its winner.

    :param optuna.Study study: The phase's study.
    :param Phase | None phase: The phase, or ``None`` for a study of no configured phase.
    :return bool: Whether the taken result is all the phase has to select from.
    """
    if phase is not None and space_size(phase.search_space) == 1:
        return False
    taken = borrowed_rows(study)
    draws = DrawHistory(study.get_trials(deepcopy=False))
    finished = draws.finished
    own = [trial for trial in finished if trial.number not in taken]
    return (
        len(own) < len(finished)
        and any(draws.positions[trial.number] not in draws.measured for trial in own)
        and not any(map(_trainer_finished, own))
        and not _took_a_search(finished, taken, study_repeat_axis(study, phase))
    )


def _took_a_search(
    trials: Sequence[optuna.trial.FrozenTrial], taken: Container[int], axis: RepeatAxis | None
) -> bool:
    """Say whether the measurements a phase took cover at least two complete configurations.

    :param Sequence[optuna.trial.FrozenTrial] trials: Finished trials, or only those that rank for a partial result.
    :param Container[int] taken: The numbers of its trials taken from another phase.
    :param RepeatAxis | None axis: The study's repeat axis, if any.
    :return bool: Whether those measurements establish a comparison.
    """
    measured = [
        row
        for row in trials
        if row.number in taken and row.state == optuna.trial.TrialState.COMPLETE
    ]
    groups: dict[str, set[str]] = {}
    for key, member in configuration_slots(measured, axis).values():
        groups.setdefault(key, set()).add(member)
    size = 1 if axis is None else len(axis.values)
    return sum(len(members) == size for members in groups.values()) > 1


def has_partial_result(study: optuna.Study, experiment: Experiment, phase: Phase) -> bool:
    """Say whether a phase cut short of its target has a result of its search to accept.

    The result of the one configuration a phase took is none: accepted alone, it would end the phase's search before any of its trials measured anything.

    :param optuna.Study study: The phase's study, live or an in-memory copy.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :return bool: Whether a trial the phase trained ranks, or several configurations it took do, in complete groups under repeats.
    """
    taken = borrowed_rows(study)
    scored = [trial for trial, _ in rank_study(study, experiment, phase).scored]
    return any(trial.number not in taken for trial in scored) or _took_a_search(
        scored, taken, study_repeat_axis(study, phase)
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


def retries_ended(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase,
    *,
    draws: DrawHistory | None = None,
    standing_abort: Mapping[str, object] | None = None,
) -> bool:
    """Say whether a failure streak only ended a phase's retries, so the phase is complete.

    The failure limit saves the training a broken phase would waste. Once every draw was tried
    and a trial can win, only retries are left to save: withholding the winner would help nothing. The abort is recorded as any other and judged here, so a corrected
    bound, a later success or a config that retires it needs no rule of its own.

    :param optuna.Study study: The phase's study, live or an in-memory copy.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :param DrawHistory | None draws: Existing draw history, read if needed and omitted.
    :param Mapping[str, object] | None standing_abort: An abort already judged to stand on these
        trials. When omitted, replay the study's failure policy.
    :return bool: Whether the phase stops at the limit with a result that stands.
    """
    if standing_abort is None:
        standing_abort, retired = _standing_abort(
            phase, study, _load_phase_policy_state(study, experiment)
        )
        if standing_abort is None or retired:
            return False
    if _tripped_streak(standing_abort) is None:
        return False
    if draws is None:
        draws = DrawHistory(study.get_trials(deepcopy=False))
    return not draws.untried(phase) and bool(rank_study(study, experiment, phase).members)


def effective_budget(
    study: optuna.Study | None,
    experiment: Experiment,
    phase: Phase,
    *,
    draws: DrawHistory | None = None,
    for_launch: bool = False,
) -> TrialBudget:
    """Return the target and remaining slots for reporting or launch.

    A report reads it for a damaged study as well, whose failure streak then ends nothing.

    :param optuna.Study | None study: The phase's study, live or an in-memory copy, or ``None``
        before it has one.
    :param Experiment experiment: Parsed experiment supplying goal, bounds and constraints.
    :param Phase phase: The phase.
    :param DrawHistory | None draws: Draw history of the rows being reported, read if omitted.
    :param bool for_launch: Stop at an accepted partial result. Reports keep the draw target, and preview judges the partial result with the winner.
    :return TrialBudget: Target and unspent slots, zero slots if a partial result stands or the failure limit ends retries.
    """
    if for_launch and study is not None and accepted_partial(study, experiment, phase) is not None:
        return TrialBudget(phase.n_trials, 0)
    if draws is None:
        draws = DrawHistory(() if study is None else study.get_trials(deepcopy=False))
    if study is not None:
        with contextlib.suppress(StudySchemaMismatchError):
            if retries_ended(study, experiment, phase, draws=draws):
                return TrialBudget(len(draws.finished), 0)
    return draws.budget(phase)


def no_winner_error(
    ranking: StudyRanking, study: optuna.Study, experiment: Experiment, phase_name: str | None
) -> NoFeasibleTrialError:
    """Say why a phase has no winner and what launches it again.

    :param StudyRanking ranking: The study's ranking, which selected no trial.
    :param optuna.Study study: The phase's study.
    :param Experiment experiment: Config whose bounds judged the trials.
    :param str | None phase_name: The phase, or ``None`` for a study of no configured phase.
    :return NoFeasibleTrialError: The failure a run raises and ``status`` reports.
    """
    phase = next((phase for phase in experiment.phases if phase.name == phase_name), None)
    trials = ranking.trials
    if _only_taken_is_left(study, phase):
        reason = "every trial it trained failed"
        if phase is not None and space_size(phase.search_space) is not None:
            # A raise trains them again, which never ends for a value that cannot run.
            reason += "; without their values it goes on with the result it took"
    else:
        reason = _no_winner_reason(trials, experiment, ranking.groups)
    text = f"Phase {phase_name or study.study_name!r} has no winner: {reason}."
    failed = any(_trial_run_state(trial) == "FAIL" for trial in trials)
    return (PhaseTrialsFailedError if failed else PhaseTrialsInfeasibleError)(
        text if phase is None else with_next_launch(text, experiment, phase, study, None)
    )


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
        raise no_winner_error(ranking, study, experiment, phase_name)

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
        raise TrialEvidenceMissingError(f"Trial {best.number}: its recorded evidence is damaged.")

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
    if emit_advisories:
        flagged = _describe_flagged(
            confound, winner_trial=best.number, trials=trials, groups=groups
        )
        if flagged:
            text = "; ".join(flagged)
            if (
                phase is not None
                and experiment.persistent
                and confound["checks"]["survivorship"]["verdict"] == "heterogeneous"
                # A raise in a partial or continuous search can draw other values instead.
                and draws_whole_space(phase)
                and accepted_partial(study, experiment, phase) is None
            ):
                text = with_next_launch(f"{text}.", experiment, phase, study, None)
            log.warning(PhaseWarning(phase_name or study.study_name, text))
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
            _observed_values(best)
            if record is None
            else observed_means([member["observed"] for member in record["members"]])
        ),
        repeats=record,
    )
    if phase is not None and emit_advisories:
        edge = _edge_advisory(phase, trials, winner.params)
        cost = (
            None
            if winning is None or groups is None
            else _cost_advisory(phase, winning, groups, goal=experiment.metric.goal)
        )
        start = _inherited_advisory(experiment, phase, winner, inherited or {})
        facts = tuple(fact for fact in (edge, cost, start) if fact is not None)
        for fact in facts:
            log.warning(PhaseWarning(phase.name, fact))
        winner.advisory_facts = facts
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


def _cost_advisory(
    phase: Phase,
    winner: RankedGroup,
    groups: Sequence[RankedGroup],
    *,
    goal: typing.Literal["minimize", "maximize"],
) -> str | None:
    """Describe a cheaper configuration within one standard error of the winner's mean.

    The standard error uses the tie check's :func:`phasesweep.engine.repeats.noise_band`.

    :param Phase phase: Phase declaring a numeric sampled cost key and mean repeats.
    :param RankedGroup winner: Configuration selected by the objective.
    :param Sequence[RankedGroup] groups: Complete feasible configuration groups.
    :param typing.Literal["minimize", "maximize"] goal: Objective direction for breaking cost ties.
    :raises ValueError: The groups rank by median, which the cost-key validator refuses.
    :return str | None: The advisory, or ``None`` without a cheaper group or a cost key.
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
        return (
            f"{' '.join(param_facts(cheapest.params))} is cheaper than the winner's "
            f"{key}={param_text(winner.params[key])}, with a mean within one standard error of "
            f"the winner's (gap {objective_text(abs(cheapest.aggregate - winner.aggregate))}, "
            f"standard error {objective_text(winner_se)})"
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
) -> str | None:
    """Say which searched numeric parameters no finished trial tried beyond the winner's value.

    A parameter qualifies when its winning value is the lowest or highest of at least three
    distinct values across finished trials, and a failed or infeasible trial counts as tried. One
    at a configured lower bound of 0 does not: weight decay, dropout and the like stop there.

    :param Phase phase: Configured search space.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the phase's study.
    :param Mapping[str, object] params: The winning params, the winning group's for repeats.
    :return str | None: One clause per qualifying parameter, or ``None`` when none qualifies.
    """
    finished = _finished_trials(trials)
    clauses: list[str] = []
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
        if at_end and not upper and value == 0:
            continue
        place = (
            f"at the configured {'upper' if upper else 'lower'} bound"
            if at_end
            else f"configured range extends to {param_text(end)}"
        )
        clauses.append(
            f"{'above' if upper else 'below'} the winner's {name}={param_text(params.get(name))} "
            f"(tried {param_text(tried[0])}..{param_text(tried[-1])}, {place})"
        )
    return "no trial ran " + " or ".join(clauses) if clauses else None


def _inherited_advisory(
    experiment: Experiment,
    phase: Phase,
    winner: Winner,
    inherited: Mapping[str, Winner],
) -> str | None:
    """Say when a phase's winner is no better than the configuration it inherited, as a parent measured it.

    The parent is the one :func:`phasesweep.engine.trainings.measured_start` finds, under the same recorded trainer environment. A searched key no config layer sets ran at the trainer's own default in the parent, which is the phase's starting point for it too, so it is named instead of valued. Without such a parent, or with a fixed override that changes the input, there is nothing to compare and nothing is said. Only identical sets of attempts represent the same measurement. A stop between repeat members can leave a child with some members from an earlier parent winner even when the last member matches.

    :param Experiment experiment: The winner's producing config.
    :param Phase phase: The phase whose winner is judged.
    :param Winner winner: The selected trial or repeat group.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :return str | None: The advisory, or ``None`` when the winner is better or no parent measured the configuration.
    """
    if winner.trainer_env_digest is None:
        return None
    found = measured_start(experiment, phase, inherited)
    if found is None:
        return None
    parent, baselines, defaults = found
    measured = inherited[parent]
    if measured.trainer_env_digest != winner.trainer_env_digest:
        return None
    metric, params = winner.metric, winner.params
    sign = 1.0 if experiment.metric.goal == "minimize" else -1.0
    if sign * metric < sign * measured.metric:
        return None
    # A winner at the inherited values is the parent's configuration measured again. Values match
    # by exact JSON, under which a boolean and the integer 1 differ as they do on the
    # trainer's wire. A trainer's own default is unknown and cannot establish a match.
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
        return (
            f"no new configuration was measured, {plural(ended['failed'], 'configuration')} failed"
        )
    start = [*param_facts(baselines), *(f"{key} at the trainer's default" for key in defaults)]
    return (
        f"no trial beat the inherited {', '.join(start)} ({experiment.metric.name} "
        f"{objective_text(measured.metric)}, {parent} trial {measured.trial_number})"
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
                "observed": _observed_values(t),
            }
            for t, value in members
        ],
    }


def _observed_values(trial: optuna.trial.FrozenTrial) -> dict[str, float]:
    """Read the report-only values one trial recorded, from its own attributes.

    The values come from the trial, not the current config, so editing ``observe`` cannot
    change what a run trial reports.

    :param optuna.trial.FrozenTrial trial: The selected trial, or a winning-group member.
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
            f"Trial {trial.number}: its recorded evidence is damaged."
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
    # A row taken from another phase carries no link to the attempts before it; its producer does.
    taken = taken_rows(study)
    reruns = [
        trial for trial in ranked if RERUN_OF_ATTR in trial.user_attrs or trial.number in taken
    ]
    if len(ranked) < 2 or not reruns:
        return sources
    by_number = {trial.number: trial for trial in trials}
    attempts = producing_attempts(experiment_studies_for(study), root=root)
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
            )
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


def _no_winner_reason(
    trials: Sequence[optuna.trial.FrozenTrial],
    experiment: Experiment,
    ranked: _GroupRanking | None,
) -> str:
    """Say why no trial of an empty ranking can win, with the counts and any metric bound.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Experiment experiment: Parsed experiment supplying the bounds and the goal.
    :param _GroupRanking | None ranked: The phase's repeat groups, if it has repeats.
    :return str: A clause without a period.
    """
    states = [_trial_count_state(trial, experiment) for trial in _finished_trials(trials)]
    total, failed, outside = len(states), states.count("FAIL"), states.count("INFEASIBLE")
    if failed == total:
        return "its only trial failed" if total == 1 else f"all {total} trials failed"
    bounds = f"outside the metric bounds or constraints{_metric_bounds(trials, experiment)}"
    if outside == total:
        return f"its only result is {bounds}" if total == 1 else f"all {total} results are {bounds}"
    if ranked is not None:
        return (
            f"no repeat group is complete; each needs all {len(ranked.axis.values)} trials inside "
            "the bounds"
        )
    return (
        f"{failed} of {total} trials failed and {outside} "
        f"{'was' if outside == 1 else 'were'} {bounds}"
    )


def _metric_bounds(trials: Sequence[optuna.trial.FrozenTrial], experiment: Experiment) -> str:
    """Name the metric's bounds and the best value measured, or what else rules that trial out.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial in the phase study.
    :param Experiment experiment: Parsed experiment supplying the bounds and the goal.
    :return str: A parenthesis after a space, or empty when no measured value says which bound.
    """
    metric = experiment.metric
    named = [
        f"metric.{label}={value!r}"
        for label, value in (("min", metric.min), ("max", metric.max))
        if value is not None
    ]
    sign = 1.0 if metric.goal == "minimize" else -1.0
    seen = [
        (sign * value, t.number, t)
        for t in trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and (value := t.value) is not None
        and math.isfinite(value)
    ]
    if not seen:
        return f" ({', '.join(named)})" if named else ""
    _, number, best = min(seen)
    assert best.value is not None
    if (metric.min is None or best.value >= metric.min) and (
        metric.max is None or best.value <= metric.max
    ):
        return f" (best trial {number}: {'; '.join(trial_bound_violations(best, experiment))})"
    return f" ({', '.join(named)}; best value {best.value!r}, trial {number})"
