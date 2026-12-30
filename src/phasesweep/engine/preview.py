"""Read-only dry-run planning from captured ledger studies."""

from __future__ import annotations

import contextlib
import itertools
import logging
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import NamedTuple

import optuna

import phasesweep.engine.resume as resume_ops
from phasesweep.config.composition import (
    effective_inherited,
    parent_layer,
    trial_overrides,
    winner_overrides,
)
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    _placeholder_values_for,
    conditional_retries,
    distinct_trials,
    draws_whole_space,
)
from phasesweep.engine.adoption_plan import AdoptionPlan, plan_adoption
from phasesweep.engine.artifact_roots import (
    _check_artifact_root_binding,
    _check_published_phase_studies,
    _check_study_artifact_root,
    refuse_copy_sharing_original,
)
from phasesweep.engine.cleanup import (
    left_trials,
    project_left_trials,
    project_stale_trials,
    stale_running_notice,
    unread_result_refusal,
    work_is_left,
)
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    ReplayWithoutFeasibleTrialError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.evidence import _validate_selection_evidence
from phasesweep.engine.fingerprints import (
    StudyAddress,
    _inherited_override_payload,
    _judge_study,
    _phase_fingerprint,
    _recorded_inheritance,
    _verify_recorded_identity,
    reading_settings,
)
from phasesweep.engine.guards import _checked_studies, _raise_collected_errors
from phasesweep.engine.launch_environment import (
    _launch_preflight,
    checkpoint_from_elsewhere,
    same_cohort,
    warn_unset_listed,
)
from phasesweep.engine.ledger import (
    experiment_studies_for,
    open_preview_study,
    read_every_phase_study,
    validate_ledger,
)
from phasesweep.engine.lineage import StudyLineage
from phasesweep.engine.optuna import (
    DrawHistory,
    _phase_namespace,
    _study_phase,
    _suggest_all,
    _trial_count_state,
    study_named,
)
from phasesweep.engine.paths import _experiment_dir, _phase_dir
from phasesweep.engine.planned import PlannedTrainings
from phasesweep.engine.reread import (
    needs_results,
    reusable_studies,
    study_start_note,
)
from phasesweep.engine.resume import (
    _judge_recorded_phase,
    _PhaseResume,
    _replay_met_target,
    _winner_completion,
)
from phasesweep.engine.selection import (
    accepted_partial,
    effective_budget,
    rank_study,
)
from phasesweep.engine.state import (
    ASSUMED_ATTR,
    ATTEMPT_ID_ATTR,
    Winner,
    _finished_trials,
    _recorded_identity,
)
from phasesweep.engine.study_policy import (
    _awaits_cleanup_recovery,
    _load_phase_policy_state,
    _pending_reruns,
    _reached_study_refusals,
    _validate_study_direction,
    validate_adopted_environment,
)
from phasesweep.engine.taking import NOTHING_LENT, Lending, counted_takes, draws_by_result, lend
from phasesweep.engine.trainings import NO_PARENT, ParentLayer, TrainingPool, training_pool
from phasesweep.engine.trial import EnvironmentIdentity, _environment_identity
from phasesweep.errors import PhaseSweepError
from phasesweep.plan_report import PhaseOutlook
from phasesweep.run_report import nothing_to_run_clauses, rerun_clause
from phasesweep.runtime.commands import render_command
from phasesweep.runtime.console import WarningHold
from phasesweep.runtime.gpu import GpuPool
from phasesweep.runtime.json import JsonObject, json_value
from phasesweep.runtime.terminal import PhaseWarning, and_list, plural, shell_word

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecordedStudies:
    """One read-only study snapshot and what the whole ledger trained."""

    #: The studies under each configured phase's name.
    studies: Mapping[str, Sequence[optuna.Study]]
    #: What the whole ledger trained, which each previewed phase adds its trials to.
    trainings: PlannedTrainings = field(default_factory=PlannedTrainings)
    #: The verified winners of the phases a resume skips.
    skipped: dict[str, Winner] = field(default_factory=dict)
    #: The trainers of each phase that a killed run left running and the next one waits for.
    surviving: Mapping[str, int] = field(default_factory=dict)
    #: The phases judged on a result that no run has, in a replay (:func:`replay_addresses`).
    waiting: set[str] = field(default_factory=set)

    def own(self, experiment: Experiment, phase: Phase) -> list[optuna.Study]:
        """Return the studies a phase itself ran under its name.

        :param Experiment experiment: The config.
        :param Phase phase: The phase.
        :return list[optuna.Study]: The studies, oldest first.
        """
        found = self.studies.get(phase.name, ())
        return StudyLineage(experiment, self.trainings.pool.studies).own(phase, found)


@dataclass(frozen=True, slots=True)
class PhasePreview:
    """What a dry run says one previewed phase would do."""

    #: The winner the phase hands its children: a replayed one, or a placeholder.
    winner: Winner
    #: Trials a launch would run, or None while the count is unresolved.
    launches: int | None
    #: How many of those launches rerun an interrupted trial or retry a failed one.
    reruns: int
    #: Trials taken instead of launched, by the phase that trains them.
    taken: Mapping[str, int] = field(default_factory=dict)
    #: Whether a re-read outcome stops the run at this phase, so that no later one launches.
    stops: bool = False


class _AddressedStudy(NamedTuple):
    """The study a phase addresses and what the run would adopt into it."""

    name: str
    study: optuna.Study | None
    plan: AdoptionPlan | None
    #: The environment of the phase's trials.
    environment: EnvironmentIdentity
    #: The most launches that a value yet to be selected or drawn can make needless.
    open_takes: int = 0
    #: The attempts available from other phases when walking planned draws.
    lending: Lending = NOTHING_LENT
    #: The selection the launch count waits for, or ``None`` when the phase addresses its study.
    waits_for: str | None = None
    #: Why the phase starts a new study beside its earlier ones, if it does.
    start_note: str | None = None
    #: How many of the launches a surviving trainer makes needless.
    surviving: int = 0


def check_gpus(experiment: Experiment, phase: Phase, out: PhaseOutlook) -> None:
    """Resolve the phase's GPU pool as a launch would, and keep what it reports for the plan.

    A phase without isolation reports only that, which the plan's table already says. The GPU
    module's warnings name their phase, so the hold lands them under it with every other.
    ``validate`` runs the same check, so both commands report a phase's GPU pool alike.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase that would launch trials.
    :param PhaseOutlook out: Receives the inventory notes.
    :raises GpuConfigurationError: The phase's isolation policy cannot be honored here.
    """
    reported: list[str] = []

    def keep(record: logging.LogRecord) -> bool:
        """Take an INFO record for the plan instead of the logging tree; a warning passes on.

        :param logging.LogRecord record: A record of the GPU module.
        :return bool: ``False`` for an INFO record, which drops it from the logging tree.
        """
        if record.levelno >= logging.WARNING:
            return True
        reported.append(record.getMessage())
        return False

    gpu_log = logging.getLogger(GpuPool.__module__)
    gpu_log.addFilter(keep)
    try:
        GpuPool.for_phase(
            phase, cuda_visible_devices=experiment.env.get("CUDA_VISIBLE_DEVICES"), preview=True
        )
    finally:
        gpu_log.removeFilter(keep)
    if phase.gpu_policy != "none":
        out.notes.extend(reported)


def place_held_warnings(
    hold: WarningHold, outlooks: Sequence[PhaseOutlook], unplaced: list[str]
) -> None:
    """Move each warning the preview logged into the plan once, under its phase when it has one.

    A phase warning goes under its own phase, any other to the plan's warnings. One of a phase that a refusal keeps out of the plan stays held, to be printed with the refusal.

    :param WarningHold hold: The WARNING records the preview logged.
    :param Sequence[PhaseOutlook] outlooks: The plan's entries, one per phase.
    :param list[str] unplaced: Receives the warnings that belong to no phase.
    """
    entries = {item.name: item.warnings for item in outlooks}
    for record in hold.held[:]:
        message = record.msg
        if isinstance(message, PhaseWarning):
            if message.phase not in entries:
                continue
            warnings, text = entries[message.phase], message.body
        else:
            warnings, text = unplaced, record.getMessage()
        if text not in warnings:
            warnings.append(text)
        hold.held.remove(record)


def _dry_run_total_line(previews: Sequence[PhasePreview]) -> str:
    """Total the launch counts of the previewed phases.

    :param Sequence[PhasePreview] previews: The previewed phases, in order.
    :return str: The total's text.
    """
    trials = sum(preview.launches for preview in previews if preview.launches is not None)
    reruns = sum(preview.reruns for preview in previews)
    launching = sum(1 for preview in previews if preview.launches)
    unknown = sum(1 for preview in previews if preview.launches is None)
    taken: Counter[str] = Counter()
    for preview in previews:
        taken.update(preview.taken)
    sentences = []
    if launching or taken or not unknown:
        line = f"would launch {plural(trials, 'trial')}"
        if reruns:
            line += f" ({plural(reruns, 'rerun')})"
        if launching:
            line += f" across {plural(launching, 'phase')}"
        sentences.append(line + _take_clause(taken))
    if unknown:
        sentences.append(f"Launch counts are unresolved for {plural(unknown, 'phase')}")
    return ". ".join(sentences)


def _addressed_study(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies,
) -> _AddressedStudy:
    """Address the phase's study, unless a parent's choice to come leaves its launches unresolved.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: Phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners or stand-ins from earlier phases.
    :param RecordedStudies recorded: Single read-only snapshot of the recorded studies.
    :return _AddressedStudy: The study and what it takes, or the selection its launch count waits for.
    """
    lineage = StudyLineage(experiment, recorded.trainings.pool.studies)
    siblings = lineage.own(phase, recorded.studies.get(phase.name, ()))
    stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
    unnamed = _phase_namespace(experiment.experiment, phase.name)
    if stand_ins and siblings:
        launched = _environment_identity(experiment, phase.name, require_wandb_online=False)
        return _AddressedStudy(unnamed, None, None, launched, waits_for=_selections(stand_ins))

    inherited = _inherited_override_payload(phase, inherited_winners)
    # No study is addressed while a value that names it is still to be selected.
    name = unnamed if stand_ins else lineage.phase_study_name(phase, inherited)
    study = study_named(siblings, name)
    if study is not None:
        _validate_study_direction(study, experiment.metric.goal)
    trials = () if study is None else study.get_trials(deepcopy=False)
    if study is not None and phase.inherits:
        # The projection walks a refused config under its recorded identity, and the ledger
        # preflight checks only a phase that inherits nothing.
        _verify_recorded_identity(study, experiment, phase)
    draws = DrawHistory(trials)
    remaining = draws.budget(phase).remaining
    others, environment = reusable_studies(experiment, phase, inherited, study, siblings)
    assert environment is not None  # This shell's launch decides where no trial does.
    lending, open_takes = NOTHING_LENT, 0
    if study is None or needs_results(study, experiment, phase, draws):
        lending, open_takes = recorded.trainings.lend_to(
            experiment, phase, inherited_winners, environment
        )
    plan = plan_adoption(
        experiment, phase, inherited, study, others, study_name=name, lending=lending
    )
    if draws_by_result(phase, lending.attempts):
        # The search asks for the rest of these only if its results lead it there. What it takes
        # without asking fills none of them.
        unasked = sum(each.unasked for each in lending.attempts)
        asked = 0 if plan is None else max(0, sum(plan.taken.values()) - unasked)
        open_takes += max(0, len(lending.attempts) - unasked - asked)
    adopts = plan is not None and (plan.whole_run.total > 0 or plan.partial)
    note = None
    if not trials and not adopts:
        earlier = [other for other in siblings if other.study_name != name]
        note = study_start_note(experiment, phase, inherited, earlier)
    if (
        plan is not None
        and not (adopts or plan.whole_run.taken)
        and plan.launches == (remaining, remaining)
    ):
        plan = None
    return _AddressedStudy(
        name,
        study,
        plan,
        environment,
        open_takes,
        lending,
        start_note=note,
        surviving=recorded.surviving.get(phase.name, 0),
    )


def _preview_ledger(
    experiment: Experiment, *, from_phase: str | None, active: bool
) -> RecordedStudies:
    """Read the ledger and refuse what a launch would refuse over it.

    :param Experiment experiment: Parsed experiment being previewed.
    :param str | None from_phase: Optional first phase a launch would execute.
    :param bool active: Whether another operation held the experiment lock when probed.
    :raises PhaseSweepError: A launch would refuse the tree, its ledger, the recorded studies or
        the winner of a phase it skips.
    :return RecordedStudies: Each phase's studies, what the experiment trained and the winners a
        resume builds on.
    """
    # A binding matched only by its journal's place is confirmed when the ledger is read below.
    recorded_root = _check_artifact_root_binding(experiment).recorded_root
    refuse_copy_sharing_original(experiment, recorded_root)
    configured = [phase.name for phase in experiment.phases]
    captured = read_every_phase_study(
        validate_ledger(experiment), configured, include_unlisted=True
    )
    recovered = {
        name: project_stale_trials(experiment, name, found) for name, found in captured.items()
    }
    studies = {name: recovered[name].studies for name in configured if recovered[name].studies}
    _check_published_phase_studies(experiment, studies, from_phase=from_phase)
    for bound_study in (study for every in studies.values() for study in every):
        _check_study_artifact_root(bound_study, experiment, bound=recorded_root is not None)
    resume_ops._preflight_missing_reached_phase_environments(
        experiment, studies, from_phase=from_phase
    )
    replayed = replay_before_recovery(
        experiment, captured, from_phase=from_phase, run_deadline=None
    )
    for name in configured:
        if recovered[name].evidence_pending:
            raise unread_result_refusal(name, "the dry run cannot count its trials", active=active)
    # An active run may still own them.
    left = {
        name: left_trials(
            experiment,
            name,
            captured,
            replayed.layers,
            reached={phase.name for _, phase in experiment.phases_from(from_phase)},
        )
        for name, each in recovered.items()
        if each.running and not active
    }
    for name, each in left.items():
        notice = stale_running_notice(each)
        if name in configured:
            log.warning(PhaseWarning(name, notice))
        else:
            log.warning("phase %s: %s", name, notice)
    surviving: Counter[str] = Counter()
    for each in left.values():
        surviving.update(each.surviving)
    # A trainer still running can fail, so the launches count its trial as one that runs again.
    trainings = PlannedTrainings(
        training_pool(experiment, [study for each in recovered.values() for study in each.studies])
    )
    return replace(replayed.recorded, studies=studies, trainings=trainings, surviving=surviving)


def _preview_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies,
    out: PhaseOutlook,
    *,
    reached: bool,
) -> PhasePreview:
    """Predict the phase's replay or trial work, record what the plan says of it, and add what the phase will have trained for the ones after it.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param RecordedStudies recorded: Single study snapshot.
    :param PhaseOutlook out: Receives the verdict, study, notes and example command.
    :param bool reached: Whether the run reaches the phase whatever the re-reads before it yield.
    :raises PhaseSweepError: A launch would refuse the phase's recorded state or launch preflight.
    :return PhasePreview: The winner or placeholder, and the trials a launch would run.
    """
    addressed = _addressed_study(experiment, phase, inherited_winners, recorded)
    if addressed.start_note is not None:
        out.notes.append(addressed.start_note)
    waits_for = addressed.waits_for
    preview = None
    if waits_for is None:
        try:
            preview = (_preview_recorded if addressed.plan is None else _preview_adoption)(
                experiment, phase, inherited_winners, addressed, out, reached=reached
            )
        except (PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError):
            if phase.name not in recorded.waiting:
                raise
            waits_for = "the results it waits for are in"
    if preview is None:
        out.verdict = f"launch count unresolved until {waits_for}"
        winner = _preview_trial_command(experiment, phase, inherited_winners, out)
        preview = PhasePreview(winner=winner, launches=None, reruns=0)
    if preview.launches != 0 and addressed.lending.left_out is not None:
        out.notes.append(addressed.lending.left_out)
    recorded.trainings.add(
        experiment,
        phase,
        inherited_winners,
        preview.winner,
        addressed.environment,
        preview.launches,
        addressed.study,
        addressed.plan,
        addressed.lending,
    )
    return preview


def _preview_recorded(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    addressed: _AddressedStudy,
    out: PhaseOutlook,
    *,
    reached: bool,
) -> PhasePreview:
    """Preview a phase that reuses nothing but its own study's trials.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param _AddressedStudy addressed: The phase's study, if it already exists.
    :param PhaseOutlook out: Receives the verdict, study, notes and example command.
    :param bool reached: Whether the run reaches the phase whatever the re-reads before it yield.
    :raises PhaseSweepError: A launch would refuse the phase's recorded state or launch preflight.
    :return PhasePreview: The winner or placeholder, and the trials a launch would run.
    """
    study = addressed.study
    trials = () if study is None else study.get_trials(deepcopy=False)
    draws = DrawHistory(trials)
    finished = len(draws.finished)
    reruns: list[optuna.trial.FrozenTrial] = []
    target, remaining = effective_budget(study, experiment, phase, draws=draws)
    resume: _PhaseResume | None = None
    if study is not None:
        phase_fingerprint = (
            _judge_study(
                study,
                trials,
                experiment,
                phase,
                _inherited_override_payload(phase, inherited_winners),
            ).fingerprint
            if trials
            else _phase_fingerprint(experiment, phase, inherited_winners)
        )
        reruns = _pending_reruns(study, phase, _experiment_dir(experiment))
        resumed = _judge_recorded_phase(
            experiment,
            phase,
            inherited_winners,
            study,
            phase_fingerprint=phase_fingerprint,
            verify_evidence=False,
        )
        _validate_selection_evidence(experiment, {phase.name: study})
        if isinstance(resumed, Winner):
            out.verdict = _nothing_to_run(phase, study, finished, partial=True)
            return PhasePreview(winner=resumed, launches=0, reruns=0)
        resume = resumed
    out.study = addressed.name
    if remaining == 0:
        out.verdict = _nothing_to_run(phase, study, finished, partial=False)
        if study is None or resume is None:
            winner = _placeholder_winner(phase, inherited_winners)
        else:
            winner = _replay_met_target(
                experiment, phase, inherited_winners, study, resume, verify_evidence=False
            )
        return PhasePreview(winner=winner, launches=0, reruns=0)
    if (study is None or phase.inherits) and remaining > addressed.surviving:
        _launch_preflight(experiment, phase.name, study, later=())
    return _preview_launches(
        experiment,
        phase,
        inherited_winners,
        remaining,
        reruns,
        finished,
        out,
        least=remaining,
        reached=reached,
        open_takes=addressed.open_takes,
        conditional_reruns=conditional_retries(phase, target, remaining),
        surviving=addressed.surviving,
    )


#: What a verdict without a launch rests on when a re-read outcome refuses the phase.
_IF_A_WINNER_IS_LEFT = " if the re-read leaves a usable winner"


def _nothing_to_run(
    phase: Phase, study: optuna.Study | None, finished: int, *, partial: bool, condition: str = ""
) -> str:
    """Say that a phase needs no trial, as the run's own start line does (:func:`phasesweep.run_report.phase_start`).

    :param Phase phase: The phase.
    :param optuna.Study | None study: The phase's study as the run leaves it, if it has one.
    :param int finished: Its finished trials, those taken from other phases included.
    :param bool partial: Whether the phase stands on the partial result it accepted.
    :param str condition: What that rests on, defaults to nothing.
    :return str: Such as ``nothing to run, 2 trials already finished, 1 taken from depth``.
    """
    if partial:
        assert study is not None  # It holds the partial result.
        requested = DrawHistory(study.get_trials(deepcopy=False)).requested(phase)
        accepted = f"accepted a partial result at {finished} of {requested} trials"
        return f"nothing to run{condition}, {accepted}"
    taken: Counter[str] = Counter() if study is None else counted_takes(study)
    return ", ".join(nothing_to_run_clauses(finished - sum(taken.values()), taken, condition))


def _replayed_winner(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
) -> Winner | None:
    """Select the winner of a study that needs no further trial.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param optuna.Study study: The phase's study as a run leaves it before its first launch.
    :raises PhaseSweepError: A run would refuse the study, or no trial of it can win.
    :return Winner | None: The winner, or ``None`` while the phase has trials left or a result is assumed, which can win or lose.
    """
    if _assumes_a_result(study) and accepted_partial(study, experiment, phase) is not None:
        return None
    judged = _judge_recorded_phase(
        experiment,
        phase,
        inherited_winners,
        study,
        phase_fingerprint=_phase_fingerprint(experiment, phase, inherited_winners),
        verify_evidence=False,
    )
    if isinstance(judged, Winner):
        return judged
    if effective_budget(study, experiment, phase, for_launch=True).remaining or (
        _assumes_a_result(study) and rank_study(study, experiment, phase).members
    ):
        return None
    return _replay_met_target(
        experiment, phase, inherited_winners, study, judged, verify_evidence=False
    )


def _assumes_a_result(study: optuna.Study) -> bool:
    """Say whether a projected study holds a result no run has.

    :param optuna.Study study: The study.
    :return bool: Whether a row stands in for one.
    """
    return any(ASSUMED_ATTR in row.user_attrs for row in study.get_trials(deepcopy=False))


def _preview_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    addressed: _AddressedStudy,
    out: PhaseOutlook,
    *,
    reached: bool,
) -> PhasePreview:
    """Preview a phase whose study would adopt kept attempts from the phase's other studies, or take other phases' trials.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param _AddressedStudy addressed: The addressed study, if it already exists, and its adoption projections.
    :param PhaseOutlook out: Receives the verdict, study, notes and example command.
    :param bool reached: Whether the run reaches the phase whatever the re-reads before it yield.
    :raises PhaseSweepError: A launch would refuse the projected study or its launch preflight.
    :return PhasePreview: The winner or a placeholder, and the launches when they are known.
    """
    source, plan = addressed.study, addressed.plan
    assert plan is not None
    validate_adopted_environment(
        experiment, phase, plan, launching=plan.least_launches > addressed.surviving
    )
    if reuses := plan.whole_run.describe(planned=True):
        # The note names every kept row the run adopts, between launches too; the verdict counts
        # the rows taken from other phases.
        reading = plan.whole_run.changed_reading(reading_settings(experiment, phase))
        out.notes.append(f"{reading}would {reuses}")
    refusals: list[PhaseSweepError] = []
    # The outcomes the run goes on from: the study, its launches and the winner it replays, if any.
    standing: list[tuple[optuna.Study, int, Winner | None]] = []
    for projected, launches in zip((plan.complete, plan.failed), plan.launches, strict=True):
        try:
            replayed = _replayed_winner(experiment, phase, inherited_winners, projected)
        except PhaseSweepError as exc:
            refusals.append(exc)
        else:
            standing.append((projected, launches, replayed))
    if not standing:
        raise refusals[0]
    study = standing[0][0]
    launching = 0 if plan.open_draws else min(launches for _, launches, _ in standing)
    most, retries = plan.most_launches
    trials = study.get_trials(deepcopy=False)
    counted = _finished_trials(trials)
    finished = len(counted)
    own = sum(row.number not in plan.adoption.taken for row in counted)
    if plan.adoption.carried or plan.taken:
        try:
            _validate_selection_evidence(
                experiment,
                {phase.name: plan.failed},
                siblings={phase.name: (*addressed.lending.former, *plan.siblings)},
            )
        except TrialEvidenceMissingError as exc:
            # What the run selects is known once it has re-read the trials.
            if not plan.unread:
                raise
            refusals.append(exc)
    elif source is not None and source.get_trials(deepcopy=False):
        _validate_selection_evidence(experiment, {phase.name: source})
    stops = bool(refusals)
    taken = {} if plan.open_draws or plan.partial else plan.taken
    if taken and plan.conditional_takes:
        # Only unconditional takes belong in the total.
        trials_taken = plural(sum(taken.values()), "trial")
        out.notes.append(
            f"would take {trials_taken} from {and_list(sorted(taken))} if every re-read scores"
        )
        taken = {}
    if most == 0:
        winner = standing[0][2]
        if winner is None or plan.unread:
            winner = _placeholder_winner(phase, inherited_winners)
        condition = _IF_A_WINNER_IS_LEFT if stops else ""
        out.verdict = (
            _launch_verdict(0, 0, own, taken) + condition
            if taken or (plan.conditional_takes and not plan.partial)
            else _nothing_to_run(phase, study, finished, partial=plan.partial, condition=condition)
        )
        return PhasePreview(winner=winner, launches=0, reruns=0, taken=taken, stops=stops)
    if (phase.inherits or source is None) and launching > addressed.surviving:
        _launch_preflight(experiment, phase.name, study, later=plan.later)
    out.study = addressed.name
    preview = _preview_launches(
        experiment,
        phase,
        inherited_winners,
        most,
        _pending_reruns(study, phase, _experiment_dir(experiment), plan.later)[:most],
        own,
        out,
        least=launching,
        reached=reached and not stops,
        open_takes=addressed.open_takes,
        conditional_reruns=retries,
        taken=taken,
        open_draws=plan.open_draws,
        surviving=addressed.surviving,
    )
    # Fewer launches when every re-read fails are those the failure limit stops part way. A phase
    # that launches none then has no winner but a re-read one, and nothing retries a trial
    # re-read outside the bounds.
    stops = (
        stops
        or 0 < plan.launches[1] < plan.launches[0]
        or (
            launching == 0
            and not plan.partial
            and not rank_study(plan.failed, experiment, phase).members
        )
    )
    return replace(preview, stops=stops)


class StudyAddresses(NamedTuple):
    """The studies a run can address and the parent values that determine them."""

    addresses: dict[str, StudyAddress]
    #: Parents whose next choice could change each phase's address.
    unresolved: dict[str, tuple[str, ...]]
    #: A winner or stand-in for each phase with children.
    winners: dict[str, Winner]
    #: What each phase inherits before the run launches anything.
    layers: dict[str, ParentLayer]
    #: Every phase's studies, and what they trained, if all that is pending turns out as well as it can.
    recorded: RecordedStudies
    #: Why the run refuses a phase even then, which makes the refusal final.
    refusals: dict[str, PhaseSweepError]


def replay_addresses(
    experiment: Experiment,
    every: Mapping[str, Sequence[optuna.Study]],
    latest: Mapping[str, JsonObject],
    *,
    skipped: Mapping[str, Winner] = MappingProxyType({}),
    reached: Collection[str] | None = None,
    any_shell: bool = False,
) -> StudyAddresses:
    """Resolve what each phase stands on before the run launches anything: the study it addresses, with its winner or its refusal.

    Each phase is projected as if all that is pending turned out as well as it can. A left trainer the run waits for and a finished result no run has read measure inside the bounds, and what earlier phases have yet to launch trains what this phase lost to a crash. A refusal that stands even then is final. A winner is settled only if it rests on no such assumption.

    Whether the run waits for a child's trainer depends on what its parents select, and the result can serve any phase, also one before them. So the phases are projected again until that finds no further trainer.

    :param Experiment experiment: Config the next run would use.
    :param Mapping[str, Sequence[optuna.Study]] every: Phase studies from one journal capture.
    :param Mapping[str, JsonObject] latest: Parent values from the captured winner files.
    :param Mapping[str, Winner] skipped: Verified winners carried by a run from a later phase.
    :param Collection[str] | None reached: The phases the run executes, defaults to all.
    :param bool any_shell: Whether the run may start from another shell than this one, defaults to False.
    :return StudyAddresses: Addresses, the known and pending parent selections behind them, and the refusals.
    """
    roots = {phase.name: NO_PARENT for phase in experiment.phases if not phase.inherits}
    captured: dict[str, list[optuna.Study]] = {phase.name: [] for phase in experiment.phases}
    for study in _with_unlisted_studies(every):
        if (named := _study_phase(study.study_name)) is not None:
            captured.setdefault(named[1], []).append(study)
    studies: Mapping[str, Sequence[optuna.Study]] = {
        name: project_left_trials(experiment, name, captured, roots, reached=reached)
        for name in captured
    }
    counted: set[object] = _assumed_attempts(studies)
    while True:
        replayed = _replay_phases(
            experiment,
            captured,
            studies,
            latest,
            skipped=skipped,
            reached=reached,
            any_shell=any_shell,
        )
        studies = replayed.recorded.studies
        found = _assumed_attempts(studies)
        if found <= counted:
            return replayed
        counted |= found


def _assumed_attempts(studies: Mapping[str, Sequence[optuna.Study]]) -> set[object]:
    """Collect the attempts whose results projected studies assume.

    :param Mapping[str, Sequence[optuna.Study]] studies: The studies by phase name.
    :return set[object]: The attempt IDs.
    """
    return {
        row.user_attrs.get(ATTEMPT_ID_ATTR)
        for study in itertools.chain(*studies.values())
        for row in study.get_trials(deepcopy=False)
        if ASSUMED_ATTR in row.user_attrs
    }


def _replay_phases(
    experiment: Experiment,
    captured: Mapping[str, Sequence[optuna.Study]],
    projected: Mapping[str, Sequence[optuna.Study]],
    latest: Mapping[str, JsonObject],
    *,
    skipped: Mapping[str, Winner],
    reached: Collection[str] | None,
    any_shell: bool,
) -> StudyAddresses:
    """Project every phase once, in the order they run (:func:`replay_addresses`).

    :param Experiment experiment: Config the next run would use.
    :param Mapping[str, Sequence[optuna.Study]] captured: Every phase's studies as recorded.
    :param Mapping[str, Sequence[optuna.Study]] projected: The same with the results that the pass before this one assumed.
    :param Mapping[str, JsonObject] latest: Parent values from the captured winner files.
    :param Mapping[str, Winner] skipped: Verified winners carried by a run from a later phase.
    :param Collection[str] | None reached: The phases the run executes, or ``None`` for all.
    :param bool any_shell: Whether the run may start from another shell than this one.
    :return StudyAddresses: What the phases stand on, with the results that this pass assumes.
    """
    needed = {parent for phase in experiment.phases for parent in phase.inherits}
    roots = {phase.name: NO_PARENT for phase in experiment.phases if not phase.inherits}
    studies = dict(projected)
    trainings = PlannedTrainings(
        training_pool(experiment, [*itertools.chain(*studies.values())]), hopeful=True
    )
    recorded = RecordedStudies(studies, trainings, dict(skipped))
    refusals: dict[str, PhaseSweepError] = {}
    winners: dict[str, Winner] = {}
    addresses: dict[str, StudyAddress] = {}
    unresolved: dict[str, tuple[str, ...]] = {}
    layers: dict[str, ParentLayer] = {}
    missing: dict[str, set[str]] = {}
    for phase in experiment.phases:
        inherited_winners = {parent: winners[parent] for parent in phase.inherits}
        layers[phase.name] = trainings.layer(phase, inherited_winners)
        for name, found in captured.items() if phase.inherits else ():
            studies[name] = project_left_trials(
                experiment, name, captured, {**roots, **layers}, reached=reached
            )
            if studies[name] is not found:
                everything = [*itertools.chain(*studies.values())]
                trainings.pool = training_pool(experiment, everything)
        if phase.name in skipped:
            winners[phase.name] = skipped[phase.name]
            continue
        stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
        missing_values = {
            key for parent, keys in stand_ins.items() for key in keys if key in missing[parent]
        }
        if stand_ins:
            unresolved[phase.name] = tuple(stand_ins)
        if not missing_values:
            inherited = _inherited_override_payload(phase, inherited_winners)
            name = StudyLineage(experiment, [*itertools.chain(*studies.values())]).phase_study_name(
                phase, inherited
            )
            addresses[phase.name] = StudyAddress(name, inherited)
        observed = latest.get(phase.name, {})
        samples = _placeholder_values_for(phase.search_space)
        samples.update({key: observed[key] for key in samples.keys() & observed.keys()})
        stand_in = _placeholder_winner(phase, inherited_winners, sampled_params=samples)
        winner = None
        held: list[optuna.trial.FrozenTrial] = []
        try:
            addressed = _addressed_study(experiment, phase, inherited_winners, recorded)
            plan = addressed.plan
            judged = addressed.study if plan is None else plan.complete
            if judged is not None and not stand_ins:
                winner = _settled_winner(
                    experiment, phase, inherited_winners, recorded, addressed, any_shell=any_shell
                )
                # A refused phase rules nothing out: the run leaves the trainers alone, and the
                # edit that goes on can bring a value back.
                held = [*judged.get_trials(deepcopy=False), *(() if plan is None else plan.later)]
                if _assumes_a_result(judged):
                    recorded.waiting.add(phase.name)
            if winner is None and (reached is None or phase.name in reached):
                launches = None if plan is None else plan.certain_launches
                if judged is None and addressed.waits_for is None:
                    launches = effective_budget(None, experiment, phase).remaining
                elif plan is None and judged is not None:
                    launches = effective_budget(
                        judged, experiment, phase, for_launch=True
                    ).remaining
                trainings.add(
                    experiment,
                    phase,
                    inherited_winners,
                    stand_in,
                    addressed.environment,
                    launches,
                    addressed.study,
                    plan,
                    addressed.lending,
                )
        except PhaseSweepError as exc:
            if not stand_ins and (reached is None or phase.name in reached):
                refusals[phase.name] = exc
        if winner is not None:
            winners[phase.name] = winner
        elif phase.name in needed:
            winners[phase.name] = stand_in
            missing[phase.name] = missing_values | (phase.search_space.keys() - observed.keys())
            selected = trainings.leave_open(phase, inherited_winners)
            outside = [
                {str(mark): json_value(row.params[key]) for key, mark in selected.items()}
                for row in held
                if _trial_count_state(row, experiment) == "INFEASIBLE"
            ]
            if stand_ins:
                found = recorded.own(experiment, phase)
                outside += _ruled_out(
                    experiment,
                    phase,
                    found,
                    layers[phase.name],
                    selected,
                    recorded.trainings.pool,
                    any_shell=any_shell,
                )
            trainings.ruled_out.update({str(mark): outside for mark in selected.values()})
    return StudyAddresses(addresses, unresolved, winners, layers, recorded, refusals)


def _ruled_out(
    experiment: Experiment,
    phase: Phase,
    studies: Sequence[optuna.Study],
    layer: ParentLayer,
    selected: JsonObject,
    pool: TrainingPool,
    *,
    any_shell: bool,
) -> Iterator[JsonObject]:
    """List the selections a phase can no longer make while its parents have yet to select: each pairs the parent values one of its studies ran under with what that study measured outside the bounds.

    :param Experiment experiment: Config the next run would use.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Its studies.
    :param ParentLayer layer: What it inherits, a mark in place of each open value.
    :param JsonObject selected: The mark of each key it searches.
    :param TrainingPool pool: The experiment's projected training attempts.
    :param bool any_shell: Whether the next launch can use another shell.
    :return Iterator[JsonObject]: The values by mark.
    """
    marks = {key: str(mark) for key, mark in layer.values.items() if mark in [*layer.marks]}
    checked: set[str] = set()
    for study in studies:
        record = _recorded_identity(study)
        ran = {} if record is None else _recorded_inheritance(record)
        if not marks.keys() <= ran.keys() or not any(
            _trial_count_state(row, experiment) == "INFEASIBLE"
            for row in study.get_trials(deepcopy=False)
        ):
            continue
        inherited = layer.supposing(ran)
        name = StudyLineage(experiment, pool.studies).phase_study_name(phase, inherited)
        if name in checked:
            continue
        checked.add(name)
        addressed = study_named(studies, name)
        # Ask the same adoption walk whether the old infeasible result survives this edit.
        # A possible selection that would actually be re-read under new settings rules out nothing.
        with contextlib.suppress(PhaseSweepError):
            others, environment = reusable_studies(
                experiment, phase, inherited, addressed, studies, any_shell=any_shell
            )
            if environment is None:
                continue
            lending = lend(experiment, phase, inherited, pool, environment)
            plan = plan_adoption(
                experiment,
                phase,
                inherited,
                addressed,
                others,
                study_name=name,
                lending=lending,
            )
            rows = () if addressed is None else addressed.get_trials(deepcopy=False)
            if plan is not None:
                rows = [*plan.complete.get_trials(deepcopy=False), *plan.later]
            for row in rows:
                if (
                    ASSUMED_ATTR in row.user_attrs
                    or _trial_count_state(row, experiment) != "INFEASIBLE"
                ):
                    continue
                yield {
                    **{mark: ran[key] for key, mark in marks.items()},
                    **{str(mark): json_value(row.params[key]) for key, mark in selected.items()},
                }


def replay_before_recovery(
    experiment: Experiment,
    studies: Mapping[str, Sequence[optuna.Study]],
    *,
    from_phase: str | None,
    run_deadline: float | None,
) -> StudyAddresses:
    """Resolve what a run's phases stand on before it stops or awaits a trainer that a killed run left, and refuse what the recorded studies rule out. A dry run decides the same here.

    While such a trainer still runs or its result is unread, a final refusal of any phase comes first. With neither at stake, the phases before the refused one run, and recovery records how the trainers ended.

    :param Experiment experiment: The requested run.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every existing study by phase name.
    :param str | None from_phase: First phase the run executes, if specified.
    :param float | None run_deadline: Whole-run monotonic deadline, when configured.
    :raises PhaseSweepError: A skipped winner cannot be used, or a recorded study rules the run out.
    :return StudyAddresses: The addresses.
    """
    skipped = resume_ops._preflight_skipped_winners(
        experiment, from_phase=from_phase, run_deadline=run_deadline, studies=studies
    )
    reached = [phase.name for _, phase in experiment.phases_from(from_phase)]
    replayed = replay_addresses(experiment, studies, {}, skipped=skipped, reached=reached)
    errors: list[Exception] = []
    checked = _checked_studies(experiment, replayed.recorded.studies, errors)
    errors.extend(
        _reached_study_refusals(
            experiment,
            checked,
            pool=replayed.recorded.trainings.pool,
            from_phase=from_phase,
            winners=replayed.winners,
            unresolved=replayed.unresolved,
        )
    )
    _raise_collected_errors(errors)
    if replayed.refusals and work_is_left(experiment, studies):
        raise next(iter(replayed.refusals.values()))
    return replayed


def _with_unlisted_studies(every: Mapping[str, Sequence[optuna.Study]]) -> list[optuna.Study]:
    """Add the studies of phases the config does not name, whose trials its phases can take.

    :param Mapping[str, Sequence[optuna.Study]] every: Phase studies from one journal capture.
    :return list[optuna.Study]: Those studies, then the others of their ledger.
    """
    given = {study.study_name: study for found in every.values() for study in found}
    if not given:
        return []
    stored = experiment_studies_for(next(iter(given.values())))
    return [*given.values(), *(study for study in stored if study.study_name not in given)]


def _settled_winner(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies,
    addressed: _AddressedStudy,
    *,
    any_shell: bool,
) -> Winner | None:
    """Return the winner a phase stands on before the run launches anything.

    The run first adds the phase's kept attempts and what other phases trained, so the winner comes from the study it then has, as in a dry run.

    :param Experiment experiment: Config the next run would use.
    :param Phase phase: A phase whose parents all stand on their winners.
    :param dict[str, Winner] inherited_winners: Those winners.
    :param RecordedStudies recorded: The studies, with all that is pending assumed to turn out well.
    :param _AddressedStudy addressed: The study the phase addresses.
    :param bool any_shell: Whether the run may start from another shell than this one.
    :raises PhaseSweepError: The run refuses the phase.
    :return Winner | None: The winner, or ``None`` while a launch, a cleanup yet to be confirmed or an assumed result can change it.
    """
    study, plan = addressed.study, addressed.plan
    inherited = _inherited_override_payload(phase, inherited_winners)
    if study is not None and (trials := study.get_trials(deepcopy=False)):
        _judge_study(study, trials, experiment, phase, inherited)
        abort = _load_phase_policy_state(study, experiment).abort
        if abort is not None and _awaits_cleanup_recovery(study, abort):
            # Only recovery can confirm the cleanup, after which a raised target goes on.
            return None
    if plan is None:
        assert study is not None
        return _replayed_winner(experiment, phase, inherited_winners, study)
    winner = _replayed_winner(experiment, phase, inherited_winners, plan.complete)
    if winner is None or plan.unread:
        return None
    if any_shell:
        siblings = recorded.own(experiment, phase)
        others = reusable_studies(experiment, phase, inherited, study, siblings, any_shell=True)
        if others.environment is None:
            return None
    validate_adopted_environment(experiment, phase, plan)
    return winner


def _preview_launches(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    launches: int,
    reruns: Sequence[optuna.trial.FrozenTrial],
    finished: int,
    out: PhaseOutlook,
    *,
    least: int,
    reached: bool,
    open_takes: int,
    conditional_reruns: int,
    taken: Mapping[str, int] = MappingProxyType({}),
    open_draws: bool = False,
    surviving: int = 0,
) -> PhasePreview:
    """Record the phase's launch count and an example command.

    :param Experiment experiment: Configuration whose command is being previewed.
    :param Phase phase: Phase that needs the launches.
    :param dict[str, Winner] inherited_winners: Winners that supply the phase's inherited values.
    :param int launches: The most physical launches the re-reads leave, if every launch measures.
    :param Sequence[optuna.trial.FrozenTrial] reruns: The trials that launches resume or retry.
    :param int finished: Trials that already count toward the target, none of them in ``taken``.
    :param PhaseOutlook out: Receives the verdict and the example command.
    :param int least: Fewest launches among the re-read outcomes that let the run proceed.
    :param bool reached: Whether every outcome lets the run reach those launches.
    :param int open_takes: The most launches that a value yet to be selected or drawn can make needless.
    :param int conditional_reruns: Additional budget for retries of failures.
    :param Mapping[str, int] taken: Trials taken instead of launched, by the phase that trains them, defaults to none.
    :param bool open_draws: Whether a sampler draw depends on a result the preview cannot know.
    :param int surviving: How many of the launches a surviving trainer makes needless, defaults to 0.
    :return PhasePreview: Projected winner and the reported counts.
    """
    if least:
        check_gpus(experiment, phase, out)
        warn_unset_listed(experiment, _environment_identity(experiment, phase.name))
    if not reached:
        least = 0
    if least < launches or open_takes:
        most = plural(launches + conditional_reruns, "trial")
        searches = draws_by_result(phase) or (
            distinct_trials(phase) is not None
            and not draws_whole_space(phase)
            and phase.sampler.type == "random"
            and phase.sampler.seed is None
        )
        # A parent can still decide whether the child's entire history fits,
        # even when the child uses a seeded adaptive sampler.
        chosen = (
            "the values its sampler draws"
            if open_draws
            or (searches and not _inherited_placeholder_keys(phase, inherited_winners))
            else "the values earlier phases draw or select"
        )
        # Once re-reading can stop the run, a possible take cannot lower the minimum further.
        reasons = [
            *(["the re-read results"] if least < launches and not open_draws else []),
            *([chosen] if (least and open_takes) or open_draws else []),
            *(["any trial failures"] if conditional_reruns else []),
        ]
        out.verdict = (
            f"would launch {max(0, least - open_takes)} to {most}{_take_clause(taken)}, "
            f"depending on {and_list(reasons)}"
        )
        winner = _preview_trial_command(experiment, phase, inherited_winners, out)
        return PhasePreview(winner=winner, launches=None, reruns=0)
    out.verdict = _launch_verdict(launches, len(reruns), finished, taken)
    environment = _environment_identity(experiment, phase.name)
    # A run that only waits for its trainers launches none of these, and refuses if one left nothing.
    over = [row for row in reruns if not same_cohort(environment, row)]
    if over and launches > surviving:
        numbers = and_list([str(row.number) for row in over])
        where = f"trial {numbers} in a new directory"
        if len(over) > 1:
            where = f"trials {numbers} in new directories"
        out.notes.append(f"would rerun {where}: {checkpoint_from_elsewhere(environment, over)}")
    if conditional_reruns:
        out.notes.append(
            f"budget allows up to {plural(conditional_reruns, 'additional rerun')} if trials fail"
        )
    winner = _preview_trial_command(experiment, phase, inherited_winners, out)
    return PhasePreview(winner=winner, launches=launches, reruns=len(reruns), taken=taken)


def _take_clause(taken: Mapping[str, int]) -> str:
    """Say what a phase that launches takes from other phases.

    :param Mapping[str, int] taken: Trials taken instead of launched, by the phase that trains them.
    :return str: Such as `` and take 1 from depth``, empty when it takes none.
    """
    return f" and take {sum(taken.values()):,} from {and_list(sorted(taken))}" if taken else ""


def _launch_verdict(launches: int, reruns: int, finished: int, taken: Mapping[str, int]) -> str:
    """Say what a phase would launch and take from other phases.

    :param int launches: Physical launches still required.
    :param int reruns: Those that resume or retry an earlier trial.
    :param int finished: Trials that already count toward the target, none of them in ``taken``.
    :param Mapping[str, int] taken: Trials taken instead of launched, by the phase that trains them.
    :return str: Such as ``would launch 1 trial and take 1 from depth``.
    """
    done = f" ({finished} already finished)" if finished else ""
    if taken and not launches:
        trials = plural(sum(taken.values()), "trial")
        return f"would take {trials} from {and_list(sorted(taken))} and launch none{done}"
    of_them = f", {rerun_clause(reruns)}" if reruns else ""
    take = f"{',' if of_them and taken else ''}{_take_clause(taken)}"
    return f"would launch {plural(launches, 'trial')}{of_them}{take}{done}"


def _inherited_placeholder_keys(
    phase: Phase,
    inherited_winners: dict[str, Winner],
) -> dict[str, list[str]]:
    """Name the stand-in keys among the values the phase inherits.

    :param Phase phase: The phase whose inheritance order decides which parent supplies a key.
    :param dict[str, Winner] inherited_winners: Parent-phase winners, or stand-ins for them.
    :return dict[str, list[str]]: Sorted stand-in keys per supplying parent, in inheritance order.
    """
    exports = {p: dict.fromkeys(w.effective_overrides, p) for p, w in inherited_winners.items()}
    suppliers = effective_inherited(phase, parent_layer(phase, exports))
    return {
        parent: sorted(keys)
        for parent in phase.inherits
        if (
            keys := {
                key
                for key in inherited_winners[parent].placeholder_keys
                if suppliers.get(key) == parent
            }
        )
    }


def _selections(stand_ins: Mapping[str, Sequence[str]]) -> str:
    """Name the values earlier phases have yet to select, in the words every open count uses.

    :param Mapping[str, Sequence[str]] stand_ins: The keys by supplying parent
        (:func:`_inherited_placeholder_keys`).
    :return str: Such as ``'depth' selects lr``.
    """
    return " and ".join(
        f"{parent!r} selects {', '.join(keys)}" for parent, keys in stand_ins.items()
    )


def _placeholder_winner(
    phase: Phase,
    inherited_winners: dict[str, Winner],
    *,
    sampled_params: JsonObject | None = None,
) -> Winner:
    """Build a dry-run winner from preview samples or parameter defaults.

    :param Phase phase: Phase needing a placeholder.
    :param dict[str, Winner] inherited_winners: Winners from earlier phases.
    :param JsonObject | None sampled_params: Preview samples, or None for the defaults.
    :return Winner: Placeholder with trial number -1 and a NaN metric.
    """
    placeholder_params = (
        _placeholder_values_for(phase.search_space)
        if sampled_params is None
        else {name: value for name, value in sampled_params.items() if name in phase.search_space}
    )
    effective = winner_overrides(
        phase,
        _inherited_override_payload(phase, inherited_winners),
        phase.fixed_overrides,
        placeholder_params,
    )
    carried = _inherited_placeholder_keys(phase, inherited_winners)
    stand_ins = set(placeholder_params).union(*carried.values())
    return Winner(
        trial_number=-1,
        params=placeholder_params,
        effective_overrides=effective,
        placeholder_keys=frozenset(stand_ins & effective.keys()),
        metric=float("nan"),
        completion=_winner_completion(
            requested_trials=phase.n_trials,
            finished_trials=0,
            measured_trials=0,
            incomplete=True,
            reason="dry_run",
            timeout_scope=None,
        ),
    )


def _preview_trial_command(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    out: PhaseOutlook,
) -> Winner:
    """Render one example trial command for the phase without launching anything.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners loaded for phases earlier in the chain.
    :param PhaseOutlook out: Receives the command and the stand-ins it holds.
    :return Winner: A placeholder built from the previewed sample.
    """
    sample_trial = open_preview_study(experiment, phase).ask()
    sampled = _suggest_all(sample_trial, phase)
    overrides = trial_overrides(
        phase, _inherited_override_payload(phase, inherited_winners), sampled
    )
    preview_dir = _phase_dir(experiment, phase.name) / "trial_dryrun"
    cmd, _ = render_command(
        experiment.trial_command,
        overrides,
        experiment.override_format,
        trial_dir=preview_dir,
        trial_id=-1,
        phase=phase.name,
        run_name=f"{experiment.experiment}-{phase.name}-DRYRUN",
        trainer_config=experiment.trainer_config,
        quote=shell_word,
    )
    stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
    out.command = cmd
    if stand_ins:
        out.placeholders = f"until {_selections(stand_ins)}"
    return _placeholder_winner(
        phase,
        inherited_winners,
        sampled_params=sampled,
    )
