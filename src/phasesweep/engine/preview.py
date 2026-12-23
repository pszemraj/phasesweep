"""Read-only dry-run planning from captured ledger studies."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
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
)
from phasesweep.engine.adoption_plan import AdoptionPlan, plan_adoption
from phasesweep.engine.artifact_roots import (
    _check_artifact_root_binding,
    _check_published_phase_studies,
    _check_study_artifact_root,
    refuse_copy_sharing_original,
)
from phasesweep.engine.cleanup import project_stale_trials, unread_result_refusal
from phasesweep.engine.errors import (
    TrialEvidenceMissingError,
)
from phasesweep.engine.evidence import _validate_selection_evidence
from phasesweep.engine.fingerprints import (
    StudyAddress,
    _inherited_override_payload,
    _judge_record,
    _phase_fingerprint,
    _verify_recorded_identity,
    new_study_note,
    phase_study_name,
    reading_settings,
    study_recorded_root,
)
from phasesweep.engine.growth import describe_gains
from phasesweep.engine.guards import _checked_studies, _raise_collected_errors
from phasesweep.engine.inherited_measurement import InheritedMeasurement
from phasesweep.engine.launch_environment import _launch_preflight, same_cohort, warn_unset_listed
from phasesweep.engine.ledger import open_preview_study, read_every_phase_study, validate_ledger
from phasesweep.engine.optuna import (
    TakenFrom,
    _phase_namespace,
    _suggest_all,
    _trial_target,
    study_named,
    taken_rows,
)
from phasesweep.engine.paths import _experiment_dir, _phase_dir
from phasesweep.engine.reread import (
    _assumed_verdict,
    changed_environment_note,
    next_slot,
    reusable_studies,
)
from phasesweep.engine.resume import (
    _judge_recorded_phase,
    _PhaseResume,
    _replay_met_target,
    _winner_completion,
)
from phasesweep.engine.selection import (
    _only_taken_is_left,
    effective_target,
    rank_study,
    trials_left,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    DURATION_ATTR,
    RETURN_CODE_ATTR,
    TAKEN_FROM_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    Winner,
    _finished_trials,
    _recorded_identity,
    _recorded_trial_dir,
    _trainer_seconds,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
    _pending_rerun_count,
    _reached_study_refusals,
    _validate_study_direction,
    validate_adopted_environment,
)
from phasesweep.engine.taking import Lending, drawable_inheritance, lent_attempts
from phasesweep.engine.trial import EnvironmentIdentity, _environment_identity
from phasesweep.engine.trial_dirs import _unavailable_trial_directory
from phasesweep.errors import PhaseSweepError
from phasesweep.plan_report import PhaseOutlook
from phasesweep.run_report import rerun_clause, taken_clause
from phasesweep.runtime.commands import render_command
from phasesweep.runtime.console import WarningHold
from phasesweep.runtime.gpu import GpuPool
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.terminal import PhaseWarning, plural, shell_word

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecordedStudies:
    """One read-only study snapshot and its projected recovery and adoption."""

    studies: dict[str, Sequence[optuna.Study]]
    #: Trials recorded RUNNING by study, empty while the run that launched them may be active.
    running: Mapping[str, int]
    plans: Mapping[str, AdoptionPlan]


@dataclass(frozen=True, slots=True)
class PhasePreview:
    """What a dry run says one previewed phase would do."""

    #: The winner the phase hands its children: a replayed one, or a placeholder.
    winner: Winner
    #: Trials a launch would run, or None while the count is unresolved.
    launches: int | None
    #: How many of those launches rerun an interrupted trial or retry a failed grid cell.
    reruns: int
    #: Trials taken from an inherited parent's winner instead of launched.
    taken: int = 0
    #: Whether a re-read outcome stops the run at this phase, so that no later one launches.
    stops: bool = False


class _AddressedStudy(NamedTuple):
    """The study a phase addresses and what the run would adopt into it."""

    name: str
    study: optuna.Study | None
    plan: AdoptionPlan | None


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
    """Put each warning the preview logged in the plan once, under its phase when it has one.

    A phase warning goes under its own phase, any other to the plan's warnings.

    :param WarningHold hold: The WARNING records the preview logged.
    :param Sequence[PhaseOutlook] outlooks: The plan's entries, one per phase.
    :param list[str] unplaced: Receives the warnings that belong to no phase.
    """
    entries = {item.name: item.warnings for item in outlooks}
    for record in hold.held:
        message = record.msg
        if isinstance(message, PhaseWarning):
            warnings, text = entries.get(message.phase, unplaced), message.body
        else:
            warnings, text = unplaced, record.getMessage()
        if text not in warnings:
            warnings.append(text)


def _dry_run_total_line(previews: Sequence[PhasePreview]) -> str:
    """Total the launch counts of the previewed phases.

    :param Sequence[PhasePreview] previews: The previewed phases, in order.
    :return str: The total's text.
    """
    trials = sum(preview.launches for preview in previews if preview.launches is not None)
    reruns = sum(preview.reruns for preview in previews)
    launching = sum(1 for preview in previews if preview.launches)
    unknown = sum(1 for preview in previews if preview.launches is None)
    taken = sum(preview.taken for preview in previews)
    taking = sum(1 for preview in previews if preview.taken)
    sentences = []
    if launching or taken or not unknown:
        line = f"would launch {plural(trials, 'trial')}"
        if reruns:
            line += f" ({plural(reruns, 'rerun')})"
        if launching:
            line += f" across {plural(launching, 'phase')}"
        if taken:
            lenders = "a parent's winner" if taking == 1 else "parents' winners"
            line += f" and take {taken} from {lenders}"
        sentences.append(line)
    if unknown:
        sentences.append(f"Launch counts are unresolved for {plural(unknown, 'phase')}")
    return ". ".join(sentences)


def _read_recorded_phases(experiment: Experiment, *, active: bool) -> RecordedStudies:
    """Read every study of every phase from one write-free ledger capture.

    :param Experiment experiment: Parsed experiment being previewed.
    :param bool active: Whether another operation held the experiment lock when probed.
    :raises ArtifactRootConflictError: The tree is bound to a different owner.
    :raises StudySchemaMismatchError: A ledger study uses an unsupported schema.
    :raises StudyStorageUnavailableError: The ledger cannot be read, which a run refuses alike.
    :raises PhaseSweepError: A RUNNING attempt's completed trainer evidence awaits recovery.
    :return RecordedStudies: Each phase's studies.
    """
    studies = read_every_phase_study(
        validate_ledger(experiment), [phase.name for phase in experiment.phases]
    )
    recorded: dict[str, Sequence[optuna.Study]] = {}
    running: dict[str, int] = {}
    for phase in experiment.phases:
        projected = project_stale_trials(experiment, phase.name, studies[phase.name])
        if projected.evidence_pending:
            raise unread_result_refusal(
                phase.name, "the dry run cannot count its trials", active=active
            )
        if projected.studies:
            recorded[phase.name] = projected.studies
            if not active:
                running.update(projected.running)
    return RecordedStudies(recorded, running, {})


def _addressed_study(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies,
    out: PhaseOutlook,
) -> _AddressedStudy | str:
    """Address the phase's study, unless a parent's choice to come leaves its launches unresolved.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: Phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners or stand-ins from earlier phases.
    :param RecordedStudies recorded: Single read-only snapshot of the recorded studies.
    :param PhaseOutlook out: Receives the note that the phase starts a new study.
    :return _AddressedStudy | str: The study, or the selection the launch count waits for.
    """
    siblings = recorded.studies.get(phase.name, ())
    stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
    if stand_ins and siblings:
        return _selections(stand_ins)

    inherited = _inherited_override_payload(phase, inherited_winners)
    # No study is addressed while a value that names it is still to be selected.
    name = (
        _phase_namespace(experiment.experiment, phase.name)
        if stand_ins
        else phase_study_name(experiment, phase, inherited)
    )
    study = study_named(siblings, name)
    if study is not None:
        _validate_study_direction(study, experiment.metric.goal)
    trials = () if study is None else study.get_trials(deepcopy=False)
    if study is not None and phase.inherits:
        # The projection walks a refused config under its recorded identity, and the ledger
        # preflight checks only a phase that inherits nothing.
        _verify_recorded_identity(study, experiment, phase)
    plan = recorded.plans.get(name)
    remaining = max(0, _trial_target(phase, trials) - len(_finished_trials(trials)))
    if study is None or phase.inherits:

        def planned(lending: Lending | None) -> AdoptionPlan | None:
            """Walk the phase's study with what a parent lends it.

            :param Lending | None lending: A recorded winner's rows, or a stand-in's.
            :return AdoptionPlan | None: The projection (:func:`plan_adoption`).
            """
            return plan_adoption(
                experiment, phase, inherited, study, siblings, study_name=name, lending=lending
            )

        _, environment = reusable_studies(experiment, phase, inherited, study, siblings)
        lending = None
        if (
            phase.inherits
            and environment is not None
            and (study is None or next_slot(study, experiment, phase) is not None)
        ):
            lending = lent_attempts(
                experiment,
                phase,
                inherited_winners,
                lambda parent: recorded.studies.get(parent, ()),
                environment,
            )
            to_come = _stand_in_lender(
                experiment, phase, inherited_winners, recorded.studies, environment
            )
            if to_come is not None:
                found, certain = to_come
                stand_in = _stand_in_lending(experiment, found, environment)
                if certain:
                    lending = stand_in
                else:
                    possible = planned(stand_in)
                    if possible is not None and possible.taken and not min(possible.launches):
                        # Whether the phase launches, and what it selects from, waits for its
                        # parent, which it may inherit no searched key from.
                        return (
                            _selections(stand_ins)
                            if found.parent in stand_ins
                            else f"{found.parent!r} selects its winner"
                        )
        plan = planned(lending)
    adopts = plan is not None and (plan.whole_run.total > 0 or plan.partial)
    if not trials and not adopts:
        earlier = [other for other in siblings if other.study_name != name]
        changed = changed_environment_note(experiment, phase, inherited, earlier)
        note = (
            new_study_note(experiment, phase, inherited, earlier)
            if changed is None
            else f"starts a new study, since {changed}"
        )
        if note is not None:
            out.notes.append(note)
    if plan is None:
        return _AddressedStudy(name, study, None)
    unchanged = not adopts and not plan.taken and plan.launches == (remaining, remaining)
    return _AddressedStudy(name, study, None if unchanged else plan)


def _preview_ledger(
    experiment: Experiment, *, from_phase: str | None, active: bool
) -> RecordedStudies:
    """Read the ledger and refuse what a launch would refuse over it.

    :param Experiment experiment: Parsed experiment being previewed.
    :param str | None from_phase: Optional first phase a launch would execute.
    :param bool active: Whether another operation held the experiment lock when probed.
    :raises PhaseSweepError: A launch would refuse the tree, its ledger or the recorded studies.
    :return RecordedStudies: Each phase's studies and plans.
    """
    # A binding matched only by its journal's place is confirmed when the ledger is read below.
    recorded_root = _check_artifact_root_binding(experiment).recorded_root
    refuse_copy_sharing_original(experiment, recorded_root)
    recorded = _read_recorded_phases(experiment, active=active)
    studies = recorded.studies
    _check_published_phase_studies(experiment, studies, from_phase=from_phase)
    for bound_study in (study for every in studies.values() for study in every):
        _check_study_artifact_root(bound_study, experiment, bound=recorded_root is not None)
    resume_ops._preflight_missing_reached_phase_environments(
        experiment, studies, from_phase=from_phase
    )
    errors: list[Exception] = []
    checked = _checked_studies(experiment, studies, errors)
    plans: dict[str, AdoptionPlan] = {}
    errors.extend(
        _reached_study_refusals(
            experiment, checked, siblings=studies, from_phase=from_phase, preview_plans=plans
        )
    )
    _raise_collected_errors(errors)
    return replace(recorded, plans=plans)


def _preview_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies,
    out: PhaseOutlook,
    *,
    reached: bool,
) -> PhasePreview:
    """Predict the phase's replay or trial work, and record what the plan says of it.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param RecordedStudies recorded: Single study snapshot.
    :param PhaseOutlook out: Receives the verdict, study, notes and example command.
    :param bool reached: Whether the run reaches the phase whatever the re-reads before it yield.
    :raises PhaseSweepError: A launch would refuse the phase's recorded state or launch preflight.
    :return PhasePreview: The winner or placeholder, and the trials a launch would run.
    """
    addressed = _addressed_study(experiment, phase, inherited_winners, recorded, out)
    if isinstance(addressed, str):
        out.verdict = f"launch count unresolved until {addressed}"
        winner = _preview_trial_command(experiment, phase, inherited_winners, out)
        return PhasePreview(winner=winner, launches=None, reruns=0)
    study_name, study, plan = addressed
    if plan is not None:
        return _preview_adoption(
            experiment,
            phase,
            inherited_winners,
            study,
            plan,
            study_name,
            recorded.studies,
            out,
            reached=reached,
        )
    running = 0 if study is None else recorded.running.get(study.study_name, 0)
    trials = () if study is None else study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    reruns = 0
    target = effective_target(study, experiment, phase)
    remaining = max(0, target - finished)
    resume: _PhaseResume | None = None
    phase_fingerprint = _phase_fingerprint(experiment, phase, inherited_winners)
    if study is not None and trials:
        # Judged only: the preview reads a snapshot and records nothing.
        verdict = _judge_record(
            _recorded_identity(study),
            trials,
            study.study_name,
            experiment,
            phase,
            _inherited_override_payload(phase, inherited_winners),
            recorded_root=study_recorded_root(study),
        )
        phase_fingerprint = verdict.fingerprint
        if verdict.gained:
            out.notes.append(
                f"search_space gains {describe_gains(verdict.gained, sampler=phase.sampler)}: "
                f"keeps its {plural(finished, 'finished trial')}."
            )
    if study is not None:
        reruns = _pending_rerun_count(study, phase, named_in=_experiment_dir(experiment))
        resumed = _judge_recorded_phase(
            experiment,
            phase,
            inherited_winners,
            study,
            policy_state=_load_phase_policy_state(study, experiment),
            phase_fingerprint=phase_fingerprint,
            verify_evidence=False,
        )
        _validate_selection_evidence(experiment, {phase.name: study})
        if isinstance(resumed, Winner):
            out.verdict = _nothing_to_run(phase, study, finished, partial=True)
            return PhasePreview(winner=resumed, launches=0, reruns=0)
        resume = resumed
    out.study = study_name
    if running:
        log.warning(
            PhaseWarning(
                phase.name,
                f"{plural(running, 'trial')} {'is' if running == 1 else 'are'} recorded RUNNING; "
                f"the next run stops {'its trainer' if running == 1 else 'their trainers'} if "
                "still running.",
            )
        )
    if remaining == 0:
        out.verdict = _nothing_to_run(phase, study, finished, partial=False)
        if study is None or resume is None:
            winner = _placeholder_winner(phase, inherited_winners)
        else:
            winner = _replay_met_target(
                experiment, phase, inherited_winners, study, resume, verify_evidence=False
            )
        return PhasePreview(winner=winner, launches=0, reruns=0)
    if study is None or phase.inherits:
        _launch_preflight(experiment, phase.name, study, later=())
    check_gpus(experiment, phase, out)
    warn_unset_listed(experiment, _environment_identity(experiment, phase.name))
    return _preview_launches(
        experiment,
        phase,
        inherited_winners,
        remaining,
        reruns,
        finished,
        out,
        least=remaining if reached else 0,
        conditional_reruns=conditional_retries(phase, target, remaining),
    )


def _stand_in_lender(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: Mapping[str, Winner],
    studies: Mapping[str, Sequence[optuna.Study]],
    environment: EnvironmentIdentity,
) -> tuple[InheritedMeasurement, bool] | None:
    """Find the parent whose winner a phase's draw may take once the run has it, and whether it surely does.

    A phase that keeps what its parent selects starts from the parent's configuration whatever that is. Each value no phase has selected yet is therefore judged as a mark of its own, equal only to itself. A phase that fixes such a key to one value, or combines it with another parent's, matches only if the run selects the values that parent trained with, which is judged by giving the key the same mark everywhere. The parent's trials, recorded or yet to launch, may run under another trainer environment than the phase's, as when only the parent has a W&B gate, and a winner trained there lends nothing.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param Mapping[str, Winner] inherited_winners: Winners or stand-ins for earlier phases.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every recorded phase's studies.
    :param EnvironmentIdentity environment: The environment the lent rows must have run under.
    :return tuple[InheritedMeasurement, bool] | None: The parent and whether the take depends on
        nothing but the draws, or ``None`` when no draw can take a winner to come.
    """
    marks: JsonObject = {
        key: f"<{key} selected by a run>"
        for winner in inherited_winners.values()
        for key in winner.placeholder_keys
    }

    def marked(winner: Winner, keys: Iterable[str]) -> Winner:
        """Replace a winner's values for some keys with their marks.

        :param Winner winner: A parent's winner or stand-in.
        :param Iterable[str] keys: The keys to mark.
        :return Winner: The winner with those keys marked.
        """
        overrides = {**winner.effective_overrides, **{key: marks[key] for key in keys}}
        return replace(winner, effective_overrides=overrides)

    certain = True
    found = drawable_inheritance(
        experiment,
        phase,
        {name: marked(won, won.placeholder_keys) for name, won in inherited_winners.items()},
    )
    if found is not None and found.winner.trial_number >= 0:
        # A recorded parent's winner that lends nothing to a run lends nothing here either.
        return None
    if found is None and marks:
        fixed = {key: marks.get(key, value) for key, value in phase.fixed_overrides.items()}
        found = drawable_inheritance(
            experiment,
            phase.model_copy(update={"fixed_overrides": fixed}),
            {name: marked(won, marks) for name, won in inherited_winners.items()},
        )
        # It takes the winner only if the run selects the values that parent trained with.
        certain = False
    if found is None:
        return None
    launched = _environment_identity(experiment, found.parent, require_wandb_online=False)
    shared = {launched.digest == environment.digest} | {
        same_cohort(environment, study, row)
        for study in studies.get(found.parent, ())
        for row in study.get_trials(deepcopy=False)
        if _trainer_seconds(row) is not None
    }
    if True not in shared:
        return None
    return found, certain and False not in shared


def _stand_in_lending(
    experiment: Experiment, found: InheritedMeasurement, environment: EnvironmentIdentity
) -> Lending:
    """Stand in for the winner a parent has yet to publish or read again, so the dry run's walk takes it where the run's will.

    :param Experiment experiment: Parsed experiment config.
    :param InheritedMeasurement found: The parent and the taking phase's params at its configuration.
    :param EnvironmentIdentity environment: The environment the winner will have run under.
    :return Lending: One measured row per cell, whose value is assumed.
    """
    assert found.cells is not None  # drawable_inheritance returns no parent without them.
    lender = open_preview_study(experiment, experiment.phase(found.parent))
    value, verdict = _assumed_verdict(experiment, lender, optuna.trial.TrialState.COMPLETE)
    members = []
    for number, cell in enumerate(found.cells):
        member = optuna.trial.create_trial(
            value=value,
            user_attrs={
                ATTEMPT_ID_ATTR: f"{found.parent}'s next winner, member {number}",
                TAKEN_FROM_ATTR: TakenFrom(found.parent, number)._asdict(),
                TRAINER_ENV_DIGEST_ATTR: environment.digest,
                TRAINER_ENV_ATTR: dict(environment.tracked),
                RETURN_CODE_ATTR: 0,
                DURATION_ATTR: 0.0,
                **verdict,
            },
        )
        member.params = dict(cell)
        members.append(member)
    return Lending(found.parent, lender, tuple(members))


#: What a verdict without a launch rests on when a re-read outcome refuses the phase.
_IF_A_WINNER_IS_LEFT = " if the re-read leaves a usable winner"


def _nothing_to_run(
    phase: Phase, study: optuna.Study | None, finished: int, *, partial: bool, condition: str = ""
) -> str:
    """Say that a phase needs no trial, as the run's own start line does (:func:`phasesweep.run_report.phase_start`).

    :param Phase phase: The phase.
    :param optuna.Study | None study: The phase's study as the run leaves it, if it has one.
    :param int finished: Its finished trials, those taken from a parent's winner included.
    :param bool partial: Whether the phase stands on the partial result it accepted.
    :param str condition: What that rests on, defaults to nothing.
    :return str: Such as ``nothing to run, 2 trials already finished, 1 taken from depth``.
    """
    opening = f"nothing to run{condition}"
    if partial:
        return f"{opening}, accepted a partial result at {finished} of {phase.n_trials} trials"
    taken = Counter(() if study is None else (row.phase for row in taken_rows(study).values()))
    own = finished - sum(taken.values())
    clauses = [opening]
    if own or not taken:
        clauses.append(f"{plural(own, 'trial')} already finished")
    if taken:
        clauses.append(taken_clause(taken))
    return ", ".join(clauses)


def _preview_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    source: optuna.Study | None,
    plan: AdoptionPlan,
    study_name: str,
    studies: dict[str, Sequence[optuna.Study]],
    out: PhaseOutlook,
    *,
    reached: bool,
) -> PhasePreview:
    """Preview a phase whose study would adopt kept attempts from the phase's other studies.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param optuna.Study | None source: The addressed study, if it already exists.
    :param AdoptionPlan plan: Adoption projections for the addressed study.
    :param str study_name: The addressed study's name.
    :param dict[str, Sequence[optuna.Study]] studies: The preview's studies, updated with any fully determined selection for later phases.
    :param PhaseOutlook out: Receives the verdict, study, notes and example command.
    :param bool reached: Whether the run reaches the phase whatever the re-reads before it yield.
    :raises PhaseSweepError: A launch would refuse the projected study or its launch preflight.
    :return PhasePreview: The winner or a placeholder, and the launches when they are known.
    """
    validate_adopted_environment(experiment, phase, plan, launching=min(plan.launches) > 0)
    if reuses := plan.whole_run.describe(planned=True):
        # The note names every kept row the run adopts, between launches too; the verdict counts
        # the rows taken from a parent's winner.
        reading = plan.whole_run.changed_reading(reading_settings(experiment, phase))
        out.notes.append(f"{reading}would {reuses}")
    # A parent's winner still to come stands in as a row without a value.
    pending = (
        plan.taken > 0
        and plan.lender is not None
        and inherited_winners[plan.lender].trial_number < 0
    )
    placeholder = plan.adoption.rereads > 0
    refusals: list[PhaseSweepError] = []
    # The outcomes the run goes on from: the study, its launches and the winner it replays, if any.
    standing: list[tuple[optuna.Study, int, Winner | None]] = []
    for projected, launches in zip((plan.complete, plan.failed), plan.launches, strict=True):
        replayed: Winner | None = None
        try:
            verdict = _judge_recorded_phase(
                experiment,
                phase,
                inherited_winners,
                projected,
                policy_state=_load_phase_policy_state(projected, experiment),
                phase_fingerprint=_phase_fingerprint(experiment, phase, inherited_winners),
                verify_evidence=False,
            )
            if isinstance(verdict, Winner):
                replayed = verdict
            elif not trials_left(projected, experiment, phase) and not (
                # The stand-in for a winner to come cannot rank, but the winner itself will.
                pending
                and not _only_taken_is_left(
                    projected.get_trials(deepcopy=False), taken_rows(projected)
                )
            ):
                replayed = _replay_met_target(
                    experiment, phase, inherited_winners, projected, verdict, verify_evidence=False
                )
        except TrialEvidenceMissingError as exc:
            # A trial whose first reading failed has no evidence record to select by until the
            # run re-reads it. A trial kept as recorded has its evidence checked below.
            if not placeholder or projected is plan.failed:
                refusals.append(exc)
                continue
        except PhaseSweepError as exc:
            refusals.append(exc)
            continue
        standing.append((projected, launches, replayed))
    if not standing and type(refusals[0]) is type(refusals[1]):
        raise refusals[0]
    study = standing[0][0] if standing else plan.complete
    launching = min((launches for _, launches, _ in standing), default=0)
    most, retries = plan.most_launches
    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    own = finished - len(plan.adoption.taken)
    if pending:
        pass  # Which trial needs its directory waits for the parent.
    elif plan.adoption.carried or plan.taken:
        try:
            _validate_selection_evidence(
                experiment,
                {phase.name: plan.failed},
                siblings={phase.name: plan.siblings},
            )
        except TrialEvidenceMissingError as exc:
            # What the run selects is known once it has re-read the trials.
            if not placeholder:
                raise
            refusals.append(exc)
    elif source is not None and source.get_trials(deepcopy=False):
        _validate_selection_evidence(experiment, {phase.name: source})
    stops = bool(refusals) or _rereads_a_pruned_trial(experiment, plan)
    if most == 0:
        # A result made entirely of recorded measurements can itself lend to a later
        # phase. Give that phase the exact winner and the projection its rows live in.
        winner = standing[0][2] if standing else None
        if winner is None or placeholder or pending:
            winner = _placeholder_winner(phase, inherited_winners)
        else:
            studies[phase.name] = (
                *(other for other in studies.get(phase.name, ()) if other.study_name != study_name),
                study,
            )
        condition = _IF_A_WINNER_IS_LEFT if stops else ""
        taken = 0 if plan.partial else plan.taken
        out.verdict = (
            _launch_verdict(0, 0, own, taken, plan.lender) + condition
            if taken
            else _nothing_to_run(phase, study, finished, partial=plan.partial, condition=condition)
        )
        return PhasePreview(winner=winner, launches=0, reruns=0, taken=taken, stops=stops)
    if launching > 0:
        if phase.inherits or source is None:
            _launch_preflight(experiment, phase.name, study, later=plan.later)
        warn_unset_listed(experiment, _environment_identity(experiment, phase.name))
        check_gpus(experiment, phase, out)
    out.study = study_name
    preview = _preview_launches(
        experiment,
        phase,
        inherited_winners,
        most,
        min(most, _pending_rerun_count(study, phase, named_in=_experiment_dir(experiment))),
        own,
        out,
        least=launching if reached and not stops else 0,
        conditional_reruns=retries,
        failures_add=plan.failures_add,
        taken=plan.taken,
        lender=plan.lender,
    )
    # Fewer launches when every re-read fails are those the failure limit stops part way. A phase
    # that launches only then has no winner but a re-read one, and nothing retries a trial re-read
    # outside the bounds.
    stops = (
        stops
        or 0 < plan.launches[1] < plan.launches[0]
        or (
            plan.launches[0] == 0
            and not plan.partial
            and not rank_study(plan.failed, experiment, phase).members
        )
    )
    return replace(preview, stops=stops)


def _rereads_a_pruned_trial(experiment: Experiment, plan: AdoptionPlan) -> bool:
    """Say whether a re-read can score a trial whose directory is gone, which the run refuses to select.

    :param Experiment experiment: Parsed experiment naming the artifact tree.
    :param AdoptionPlan plan: The phase's projections.
    :return bool: Whether a trial that only a re-read measures has no directory.
    """
    root = _experiment_dir(experiment)
    complete = (optuna.trial.TrialState.COMPLETE,)
    recorded = {
        row.user_attrs.get(ATTEMPT_ID_ATTR)
        for row in plan.failed.get_trials(deepcopy=False, states=complete)
    }
    # The stand-in for a winner to come records no directory.
    return any(
        (directory := _recorded_trial_dir(row, root)) is not None
        and _unavailable_trial_directory(directory) is not None
        for row in plan.complete.get_trials(deepcopy=False, states=complete)
        if row.user_attrs.get(ATTEMPT_ID_ATTR) not in recorded
    )


def replay_addresses(
    experiment: Experiment,
    every: Mapping[str, Sequence[optuna.Study]],
    latest: Mapping[str, JsonObject],
) -> tuple[dict[str, StudyAddress], dict[str, tuple[str, ...]]]:
    """Resolve the study each phase addresses when its parents can already replay.

    :param Experiment experiment: Config the next run would use.
    :param Mapping[str, Sequence[optuna.Study]] every: Phase studies from one journal capture.
    :param Mapping[str, JsonObject] latest: Parent values from the captured winner files.
    :return tuple[dict[str, StudyAddress], dict[str, tuple[str, ...]]]: Addresses by phase, and
        the parents whose next choices could change them.
    """
    needed = {parent for phase in experiment.phases for parent in phase.inherits}
    winners: dict[str, Winner] = {}
    addresses: dict[str, StudyAddress] = {}
    unresolved: dict[str, tuple[str, ...]] = {}
    missing: dict[str, set[str]] = {}
    for phase in experiment.phases:
        inherited_winners = {parent: winners[parent] for parent in phase.inherits}
        stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
        missing_values = {
            key for parent, keys in stand_ins.items() for key in keys if key in missing[parent]
        }
        if phase.name in needed:
            observed = latest.get(phase.name, {})
            samples = _placeholder_values_for(phase.search_space)
            samples.update({key: observed[key] for key in samples.keys() & observed.keys()})
            winners[phase.name] = _placeholder_winner(
                phase, inherited_winners, sampled_params=samples
            )
            missing[phase.name] = missing_values | (phase.search_space.keys() - observed.keys())
        if stand_ins:
            unresolved[phase.name] = tuple(stand_ins)
        if missing_values:
            continue
        inherited = _inherited_override_payload(phase, inherited_winners)
        name = phase_study_name(experiment, phase, inherited)
        addresses[phase.name] = StudyAddress(name, inherited)
        if stand_ins or phase.name not in needed:
            continue
        study = study_named(every.get(phase.name, ()), name)
        if study is None:
            continue
        trials = study.get_trials(deepcopy=False)
        if any(trial.state == optuna.trial.TrialState.RUNNING for trial in trials):
            continue
        try:
            resumed = _judge_recorded_phase(
                experiment,
                phase,
                inherited_winners,
                study,
                policy_state=_load_phase_policy_state(study, experiment),
                phase_fingerprint=_judge_record(
                    _recorded_identity(study),
                    study.get_trials(deepcopy=False),
                    study.study_name,
                    experiment,
                    phase,
                    inherited,
                    recorded_root=study_recorded_root(study),
                ).fingerprint,
                verify_evidence=False,
            )
            if isinstance(resumed, Winner):
                winners[phase.name] = resumed
            elif not trials_left(study, experiment, phase):
                winners[phase.name] = _replay_met_target(
                    experiment, phase, inherited_winners, study, resumed, verify_evidence=False
                )
        except PhaseSweepError:
            continue
    return addresses, unresolved


def _preview_launches(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    launches: int,
    reruns: int,
    finished: int,
    out: PhaseOutlook,
    *,
    least: int,
    conditional_reruns: int,
    failures_add: bool = False,
    taken: int = 0,
    lender: str | None = None,
) -> PhasePreview:
    """Record the phase's launch count and an example command.

    :param Experiment experiment: Configuration whose command is being previewed.
    :param Phase phase: Phase that needs the launches.
    :param dict[str, Winner] inherited_winners: Winners that supply the phase's inherited values.
    :param int launches: The most physical launches the re-reads leave, if every launch measures.
    :param int reruns: Launches that resume or retry an earlier trial.
    :param int finished: Trials that already count toward the target, none of them in ``taken``.
    :param PhaseOutlook out: Receives the verdict and the example command.
    :param int least: The fewest launches the re-reads leave, 0 when one of their outcomes stops the
        run before the phase launches.
    :param int conditional_reruns: Additional budget for retries of failures.
    :param bool failures_add: Whether a failure can add a launch below that budget, defaults to
        False.
    :param int taken: Trials taken from ``lender``'s winner instead of launched, defaults to zero.
    :param str | None lender: The inherited phase whose winner they are, defaults to None.
    :return PhasePreview: Projected winner and the reported counts.
    """
    if least < launches:
        most = plural(launches + conditional_reruns, "trial")
        failures = " and any trial failures" if conditional_reruns or failures_add else ""
        out.verdict = (
            f"would launch {least} to {most}{_take_clause(taken, lender)}, "
            f"depending on the re-read results{failures}"
        )
        winner = _preview_trial_command(experiment, phase, inherited_winners, out)
        return PhasePreview(winner=winner, launches=None, reruns=0)
    out.verdict = _launch_verdict(launches, reruns, finished, taken, lender)
    if conditional_reruns:
        out.notes.append(
            f"budget allows up to {plural(conditional_reruns, 'additional rerun')} if trials fail"
        )
    winner = _preview_trial_command(experiment, phase, inherited_winners, out)
    return PhasePreview(winner=winner, launches=launches, reruns=reruns, taken=taken)


def _take_clause(taken: int, lender: str | None) -> str:
    """Say what a phase that launches takes from a parent's winner.

    :param int taken: Trials taken from ``lender``'s winner instead of launched.
    :param str | None lender: The inherited phase whose winner they are.
    :return str: Such as `` and take 1 from depth's winner``, empty when it takes none.
    """
    return f" and take {taken} from {lender}'s winner" if taken else ""


def _launch_verdict(
    launches: int, reruns: int, finished: int, taken: int, lender: str | None
) -> str:
    """Say what a phase would launch and take from a parent's winner.

    :param int launches: Physical launches still required.
    :param int reruns: Those that resume or retry an earlier trial.
    :param int finished: Trials that already count toward the target, none of them in ``taken``.
    :param int taken: Trials taken from ``lender``'s winner instead of launched.
    :param str | None lender: The inherited phase whose winner they are.
    :return str: Such as ``would launch 1 trial and take 1 from depth's winner``.
    """
    done = f" ({finished} already finished)" if finished else ""
    if taken and not launches:
        return f"would take {plural(taken, 'trial')} from {lender}'s winner and launch none{done}"
    of_them = f", {rerun_clause(reruns)}" if reruns else ""
    take = f"{',' if of_them and taken else ''}{_take_clause(taken, lender)}"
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
