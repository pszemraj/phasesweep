"""What the phases of a dry run will have trained by the time a later phase opens.

A run matches a phase's draws to everything the experiment trained before it (:func:`phasesweep.engine.taking.lend`). A dry run holds the ledger alone, so :class:`PlannedTrainings` adds the trials the phases before it will draw, each with an assumed result, and the configuration each of them will select. A value no phase has selected yet is a mark that equals only itself, so a match that holds whatever is selected is certain. One that needs the selection to turn out right only lowers the fewest launches a phase can need.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field

import optuna

from phasesweep.config.composition import (
    effective_inherited,
    inherited_baselines,
    parent_layer,
    winner_overrides,
)
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    SearchParam,
    configuration_id,
    distinct_trials,
    draws_adaptively,
    draws_whole_space,
    inherited_start,
    sampler_search_space,
)
from phasesweep.engine.adoption_plan import AdoptionPlan
from phasesweep.engine.fingerprints import _draw_identity, _identity_payload
from phasesweep.engine.launch_environment import same_cohort
from phasesweep.engine.optuna import _phase_namespace
from phasesweep.engine.reread import (
    Launch,
    _assumed_verdict,
    assumed_reader,
    kept_attempts,
    mirror_study,
    walk,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    DURATION_ATTR,
    GENERATION_ID_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    Winner,
    _finished_trials,
    _trial_interrupted,
)
from phasesweep.engine.study_policy import _rerun_slots
from phasesweep.engine.taking import (
    Lending,
    lend,
    possible_takes,
    winning_attempts,
)
from phasesweep.engine.trainings import (
    ExperimentAttempt,
    ParentLayer,
    TrainingPool,
    drawn_params,
    may_be_one,
    trained_input,
)
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.runtime.json import JsonObject, JsonValue, canonical_json_sha256, json_object

_COMPLETE = optuna.trial.TrialState.COMPLETE


@dataclass
class PlannedTrainings:
    """The ledger's attempts and what the previewed phases add to them."""

    #: What the ledger holds.
    pool: TrainingPool
    #: Trials the run has whatever its results are.
    certain: list[ExperimentAttempt] = field(default_factory=list)
    #: The trials each phase's winner will stand on, which are among the phase's own under other values.
    selected: list[ExperimentAttempt] = field(default_factory=list)
    #: Trials a phase may finish, depending on its results and the slots it spends.
    chosen: list[ExperimentAttempt] = field(default_factory=list)
    #: The values each previewed phase without a winner hands its children, a mark for each open one.
    exports: dict[str, JsonObject] = field(default_factory=dict)
    #: The searched parameter each mark stands for a value of.
    marks: dict[str, SearchParam] = field(default_factory=dict)
    #: The searched values of each trial that an open phase measured outside the bounds, by phase name.
    ruled_out: dict[str, list[JsonObject]] = field(default_factory=dict)
    #: Whether a phase takes all it may, each draw to come turning out as it needs it, rather than what is certain.
    hopeful: bool = False

    def lend_to(
        self,
        experiment: Experiment,
        phase: Phase,
        winners: Mapping[str, Winner],
        environment: EnvironmentIdentity,
    ) -> tuple[Lending, int]:
        """Find what a phase takes whatever the phases before it select, and how much more it may take.

        :param Experiment experiment: The config.
        :param Phase phase: The phase.
        :param Mapping[str, Winner] winners: Its parents' winners or stand-ins, by phase name.
        :param EnvironmentIdentity environment: The environment of the phase's trials.
        :return tuple[Lending, int]: What it takes, and the most further draws that a selection to come can fill.
        """
        inherited = self._inherited(phase, winners)
        trained = [*self.pool.attempts, *self.certain]
        if self.hopeful:
            trained += [*self.chosen, *self._hoped(phase)]
        lending = lend(
            experiment,
            phase,
            inherited,
            self.pool._replace(attempts=[*trained, *self.selected]),
            environment,
            first=winning_attempts(winners.values()),
        )
        if self.hopeful:
            return lending, 0
        open_draws: set[str] = set()
        if (
            not draws_whole_space(phase)
            and phase.sampler.type != "grid"
            and phase.sampler.seed is None
        ):
            start = inherited_start(phase, inherited_baselines(experiment, phase, inherited))
            first_draw = None if start is None else configuration_id(start)
            certain = []
            for each in lending.attempts:
                draw = configuration_id(json_object(each.owner.trial.params))
                if each.unasked or draw == first_draw:
                    certain.append(each)
                else:
                    open_draws.add(_digest(each.owner.trial.params))
            lending = lending._replace(attempts=certain)
        if not (self.marks or self.chosen):
            return lending, len(open_draws)
        if not draws_whole_space(phase) and self._open_start(experiment, phase, inherited):
            # Which configurations the search draws depends on the one it starts from.
            lending = lending._replace(attempts=())
        payload = _identity_payload(experiment, phase, inherited)
        filled = {_digest(each.owner.trial.params) for each in lending.attempts} | {
            _digest(params)
            for attempt in self.pool.attempts
            if attempt.ran_as(phase)
            and attempt.finished
            and (params := drawn_params(payload, phase, attempt.trained)) is not None
        }
        settled = open_draws - filled
        unsettled = 0
        others = [*trained, *self.chosen]
        for attempt, params in possible_takes(
            experiment, phase, inherited, others, self.pool.lineage, self.marks
        ):
            if (
                _trial_interrupted(attempt.owner.trial)
                or not same_cohort(environment, attempt.owner.trial)
                or _digest(params) in filled
            ):
                continue
            if any(isinstance(value, str) and value in self.marks for value in params.values()):
                unsettled += 1
            else:
                settled.add(_digest(params))
        return lending, len(settled) + unsettled

    def add(
        self,
        experiment: Experiment,
        phase: Phase,
        winners: Mapping[str, Winner],
        winner: Winner,
        environment: EnvironmentIdentity,
        launches: int | None,
        source: optuna.Study | None,
        plan: AdoptionPlan | None,
        lending: Lending,
    ) -> None:
        """Record what a previewed phase will have trained and selected once it ends.

        :param Experiment experiment: The config.
        :param Phase phase: The phase.
        :param Mapping[str, Winner] winners: Its parents' winners or stand-ins, by phase name.
        :param Winner winner: Its winner, or the stand-in for one to come.
        :param EnvironmentIdentity environment: The environment of its trials.
        :param int | None launches: The trials it would launch, or ``None`` when the count is open.
        :param optuna.Study | None source: The addressed study before adoption, if recorded.
        :param AdoptionPlan | None plan: The projected adoption, when the phase takes or keeps trials.
        :param Lending lending: The attempts available to take from other phases.
        """
        inherited = self._inherited(phase, winners)
        payload = _identity_payload(experiment, phase, inherited)
        before_launch = source if plan is None else plan.complete
        name = (
            _phase_namespace(experiment.experiment, phase.name)
            if before_launch is None
            else before_launch.study_name
        )
        record = _draw_identity(experiment, phase, inherited, projecting=before_launch)
        study = mirror_study(experiment, phase, before_launch, study_name=name, record=record)
        # Build the mirror first to preserve seed allocation for unseeded samplers.
        # Only later phases borrow projected trials. A replay with a known winner adds none.
        if phase is experiment.phases[-1] or (launches == 0 and winner.trial_number >= 0):
            return
        value, verdict = _assumed_verdict(experiment, study, _COMPLETE)
        attrs = {
            TRAINER_ENV_DIGEST_ATTR: environment.digest,
            TRAINER_ENV_ATTR: dict(environment.tracked),
            RETURN_CODE_ATTR: 0,
            DURATION_ATTR: 0.0,
            # Only a trial of some generation ranks.
            GENERATION_ID_ATTR: "to come",
            **verdict,
        }

        def attempts(params: JsonObject) -> list[ExperimentAttempt]:
            """Assume a finished trial.

            :param JsonObject params: Its params, marks among them.
            :return list[ExperimentAttempt]: The attempt, or none when the trainer input cannot be composed.
            """
            trained = trained_input(payload, params)
            if trained is None:
                return []
            row = optuna.trial.create_trial(
                value=value, user_attrs={ATTEMPT_ID_ATTR: f"to come: {trained.key}", **attrs}
            )
            row.params = dict(params)
            owner = ProducingAttempt(study, row, {})
            return [ExperimentAttempt(owner, phase.name, trained)]

        members: list[JsonObject] = [{}]
        if phase.repeats is not None:
            members = [{phase.repeats.key: each} for each in phase.repeats.values]
        if winner.trial_number < 0:
            selected = self.leave_open(phase, winners)
            for member in members:
                self.selected.extend(attempts({**selected, **member}))
        if launches == 0:
            return
        finite = distinct_trials(phase) is not None
        if draws_whole_space(phase):
            space = sampler_search_space(phase.search_space, phase.repeats)
            axes = [
                [param.value_at(place) for place in range(param.size() or 1)]
                for param in space.values()
            ]
            trials = study.get_trials(deepcopy=False)
            kept = trials if plan is None else [*trials, *plan.later]
            finished = {configuration_id(row.params): row for row in _finished_trials(kept)}
            fresh: list[JsonObject] = []
            for cell in itertools.product(*axes):
                params: JsonObject = dict(zip(space, cell, strict=True))
                if configuration_id(params) not in finished:
                    fresh.append(params)
            # A full search's fresh cells do not depend on draw order. A retained crash
            # spends a slot, and a retry needs a slot beyond those spent on new cells.
            retries = None if launches is None else launches - len(fresh)
            if retries is None or retries <= 0 or plan is None or not plan.later or plan.unread:
                future = self.certain if retries is not None and retries >= 0 else self.chosen
                for params in fresh:
                    future.extend(attempts(params))
                if retries is None or (retries > 0 and plan is not None and plan.unread):
                    if phase.n_trials > len(finished) + len(fresh):
                        for row in finished.values():
                            if row.state != _COMPLETE:
                                self.chosen.extend(attempts(json_object(row.params)))
                elif retries > 0:
                    # Reruns of interrupted new cells are already covered by the fresh set.
                    owed = (
                        row
                        for row in _rerun_slots(trials, phase)
                        if configuration_id(row.params) in finished
                    )
                    for row in itertools.islice(owed, retries):
                        self.certain.extend(attempts(json_object(row.params)))
                return
            # Walk only when adoption between launches can change which retries get a slot.
        elif (
            launches is None
            or draws_adaptively(phase)
            or (phase.sampler.type == "random" and phase.sampler.seed is None)
            or (finite and self._open_start(experiment, phase, inherited))
        ):
            if finite:
                drawn = self._marked(phase, "drawn")
                for member in members:
                    self.chosen.extend(attempts({**drawn, **member}) * phase.n_trials)
            else:
                # Even when the next new draw is unknown, a rerun has recorded inputs.
                future = self.chosen if launches is None else self.certain
                reruns = _rerun_slots(study.get_trials(deepcopy=False), phase)
                for row in reruns[:launches]:
                    future.extend(attempts(json_object(row.params)))
            return
        pool = (
            [] if plan is None else kept_attempts(experiment, phase, study, plan.siblings, lending)
        )
        slots = walk(
            experiment,
            phase,
            study,
            pool,
            assumed_reader(experiment, _COMPLETE),
            through_launches=True,
            through_target=True,
        )
        draws = (step for step in slots if isinstance(step, Launch))
        for launch in itertools.islice(draws, launches):
            trial = launch.slot.rerun
            if trial is None:
                assert launch.asked is not None
                trial = study.get_trials(deepcopy=False)[launch.asked]
            self.certain.extend(attempts(json_object(trial.params)))

    def _hoped(self, phase: Phase) -> list[ExperimentAttempt]:
        """Let the draws yet to come train what the phase trained without a measurement, as many as they can.

        :param Phase phase: The phase.
        :return list[ExperimentAttempt]: The draws, each at such an input.
        """
        attempts = self.pool.attempts
        measured = {each.trained.key for each in attempts if each.owner.trial.state == _COMPLETE}
        lost = {
            each.trained.key: each.trained
            for each in attempts
            if each.ran_as(phase) and each.trained.key not in measured
        }
        hoped = []
        for attempt in (*self.certain, *self.chosen):
            for key, trained in lost.items():
                if may_be_one(attempt.trained, trained, self.marks):
                    row = copy.copy(attempt.owner.trial)
                    row.user_attrs = {**row.user_attrs, ATTEMPT_ID_ATTR: f"to come: {key}"}
                    owner = attempt.owner._replace(trial=row)
                    hoped.append(attempt._replace(owner=owner, trained=lost.pop(key)))
                    break
        return hoped

    def leave_open(self, phase: Phase, winners: Mapping[str, Winner]) -> JsonObject:
        """Let a phase that has yet to select its winner hand its children marks.

        :param Phase phase: The phase.
        :param Mapping[str, Winner] winners: Its parents' winners or stand-ins, by phase name.
        :return JsonObject: The mark of each searched key.
        """
        selected = self._marked(phase, "selected")
        fixed: JsonObject = dict(phase.fixed_overrides)
        self.exports[phase.name] = winner_overrides(
            phase, self._inherited(phase, winners), fixed, selected
        )
        return selected

    def layer(self, phase: Phase, winners: Mapping[str, Winner]) -> ParentLayer:
        """Compose the parent values that reach a phase's trainer, open ones as marks.

        :param Phase phase: The phase.
        :param Mapping[str, Winner] winners: Its parents' winners or stand-ins, by phase name.
        :return ParentLayer: The values, and what the marks among them stand for.
        """
        values = effective_inherited(phase, self._inherited(phase, winners))
        texts = {value for value in values.values() if isinstance(value, str)}
        marks = {mark: self.marks[mark] for mark in texts & self.marks.keys()}
        ruled_out = [each for mark in marks for each in self.ruled_out.get(mark, ())]
        return ParentLayer(values, marks, ruled_out)

    def _inherited(self, phase: Phase, winners: Mapping[str, Winner]) -> dict[str, JsonValue]:
        """Compose a phase's parent layer with a mark for each value yet to be selected.

        :param Phase phase: The phase.
        :param Mapping[str, Winner] winners: Its parents' winners or stand-ins, by phase name.
        :return dict[str, JsonValue]: The layer.
        """
        return parent_layer(
            phase,
            {
                name: self.exports.get(name, winner.effective_overrides)
                for name, winner in winners.items()
            },
        )

    def _open_start(
        self, experiment: Experiment, phase: Phase, inherited: Mapping[str, JsonValue]
    ) -> bool:
        """Say whether the configuration a phase inherits, which its search draws first, is yet to be selected.

        :param Experiment experiment: The config.
        :param Phase phase: The phase.
        :param Mapping[str, JsonValue] inherited: Its parent layer, marks among the values.
        :return bool: Whether a searched key starts from a mark.
        """
        return any(
            isinstance(value, str) and value in self.marks
            for value in inherited_baselines(experiment, phase, inherited).values()
        )

    def _marked(self, phase: Phase, how: str) -> JsonObject:
        """Mark a phase's searched values as open until the run settles them.

        :param Phase phase: The phase that settles them.
        :param str how: ``selected`` or ``drawn``.
        :return JsonObject: A mark of its own for each searched key.
        """
        marked = {key: f"<{key} {how} by {phase.name}>" for key in phase.search_space}
        self.marks.update((marked[key], param) for key, param in phase.search_space.items())
        return dict(marked)


def _digest(params: Mapping[str, object]) -> str:
    """Identify params as a trial records them.

    :param Mapping[str, object] params: The params.
    :return str: Their digest.
    """
    return canonical_json_sha256(json_object(dict(params)))
