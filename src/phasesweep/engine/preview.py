"""Read-only dry-run planning from captured ledger studies."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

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
    conditional_member_retries,
    draws_whole_groups,
    grid_cardinality,
    inheritance_cell,
    retry_target_ceiling,
    trial_target_refusal,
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
    PhaseAbortRefusedError,
    ReplayWithoutFeasibleTrialError,
    StudyStorageUnavailableError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
    target_above_ceiling,
)
from phasesweep.engine.evidence import _validate_selection_evidence
from phasesweep.engine.fingerprints import (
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
from phasesweep.engine.ledger import open_preview_study, read_every_phase_study, validate_ledger
from phasesweep.engine.optuna import (
    _measured_draw_positions,
    _phase_namespace,
    _suggest_all,
    _trial_target,
    study_named,
)
from phasesweep.engine.paths import _experiment_dir, _phase_dir
from phasesweep.engine.reread import next_slot
from phasesweep.engine.resume import (
    _judge_recorded_phase,
    _PhaseResume,
    _replay_met_target,
    _winner_completion,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    Winner,
    _finished_trials,
    _recorded_identity,
    _trainer_seconds,
)
from phasesweep.engine.study_policy import (
    _launch_preflight,
    _load_phase_policy_state,
    _pending_rerun_count,
    _reached_study_refusals,
    _trial_target_floor,
    _validate_study_direction,
    same_cohort,
    validate_adopted_environment,
    warn_unset_listed,
)
from phasesweep.engine.taking import drawable_inheritance, lent_attempts
from phasesweep.engine.trial import _environment_identity
from phasesweep.errors import OperatorAction, PhaseSweepError, operator_step
from phasesweep.plan_report import PhaseOutlook
from phasesweep.run_report import rerun_clause
from phasesweep.runtime.commands import render_command
from phasesweep.runtime.console import WarningHold
from phasesweep.runtime.gpu import GpuPool
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.terminal import PhaseWarning, param_facts, plural, shell_word

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecordedStudies:
    """One read-only study snapshot and its projected recovery and adoption."""

    studies: dict[str, Sequence[optuna.Study]]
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
    #: Whether the phase would replay an existing result.
    replays: bool = False
    #: Additional budget for retries if a planned repeat member fails.
    conditional_reruns: int = 0
    #: Trials taken from an inherited parent's winner instead of launched.
    taken: int = 0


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


def _conditional_rerun_clause(reruns: int) -> str:
    """Describe the additional launch allocation for repeat member failures.

    :param int reruns: Maximum extra reruns the forecast includes.
    :return str: The clause used in the phase and total lines.
    """
    return f"up to {plural(reruns, 'additional rerun')} if repeat members fail"


def _dry_run_total_line(previews: Sequence[PhasePreview]) -> str:
    """Total the launch counts of the previewed phases.

    :param Sequence[PhasePreview] previews: The previewed phases, in order.
    :return str: The total's text.
    """
    trials = sum(preview.launches for preview in previews if preview.launches is not None)
    reruns = sum(preview.reruns for preview in previews)
    conditional = sum(preview.conditional_reruns for preview in previews)
    launching = sum(1 for preview in previews if preview.launches)
    replaying = sum(1 for preview in previews if preview.replays)
    unknown = sum(1 for preview in previews if preview.launches is None)
    taken = sum(preview.taken for preview in previews)
    taking = sum(1 for preview in previews if preview.taken)
    line = f"would launch {plural(trials, 'trial')} "
    if reruns:
        line += f"({plural(reruns, 'rerun')}) "
    line += f"across {plural(launching, 'phase')}"
    if unknown and not launching:
        line = "no launches for phases with known counts"
    if replaying:
        line += f" ({replaying} other {'phase replays' if replaying == 1 else 'phases replay'})"
    if taken:
        lenders = "a parent's winner" if taking == 1 else "parents' winners"
        line += f" and take {taken} from {lenders}"
    if unknown:
        line += f". Launch counts are unresolved for {plural(unknown, 'phase')}"
    if conditional:
        line += f". The budget allows {_conditional_rerun_clause(conditional)}"
    return line


def _read_recorded_phases(experiment: Experiment, *, active: bool) -> RecordedStudies | None:
    """Read every study of every phase from one write-free ledger capture.

    :param Experiment experiment: Parsed experiment being previewed.
    :param bool active: Whether another operation held the experiment lock when probed.
    :raises ArtifactRootConflictError: The tree is bound to a different owner.
    :raises StudySchemaMismatchError: A ledger study uses an unsupported schema.
    :raises PhaseSweepError: A RUNNING attempt's completed trainer evidence awaits recovery.
    :return RecordedStudies | None: Each phase's studies, or ``None`` when the ledger is unreadable.
    """
    try:
        studies = read_every_phase_study(
            validate_ledger(experiment), [phase.name for phase in experiment.phases]
        )
    except StudyStorageUnavailableError as exc:
        log.warning(
            "the ledger could not be inspected, and a real run refuses a ledger it cannot read: %s",
            exc,
        )
        return None
    recorded: dict[str, Sequence[optuna.Study]] = {}
    running: dict[str, int] = {}
    for phase in experiment.phases:
        projected = project_stale_trials(experiment, phase.name, studies[phase.name])
        if projected.evidence_pending and active:
            raise unread_result_refusal(
                phase.name, command="the dry run", unable="cannot count its trials"
            )
        if projected.evidence_pending:
            raise PhaseSweepError(
                f"Phase {phase.name!r} has completed trainer evidence awaiting recovery, so the "
                "dry run cannot count its trials.",
                action=OperatorAction.RUN_RECOVER_RUN,
                remediation=(
                    "Run `phasesweep run` with the same config, without --dry-run, to recover the "
                    f"pending trial of `{phase.name}`."
                ),
            )
        if projected.studies:
            recorded[phase.name] = projected.studies
            running.update(projected.running)
    return RecordedStudies(recorded, running, {})


def _addressed_study(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies,
    out: PhaseOutlook,
) -> tuple[str | None, optuna.Study | None, AdoptionPlan | None] | None:
    """Address the phase's study, unless inherited stand-ins leave it unresolved.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: Phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners or stand-ins from earlier phases.
    :param RecordedStudies recorded: Single read-only snapshot of the recorded studies.
    :param PhaseOutlook out: Receives the note that the phase starts a new study.
    :return tuple | None: Study name, existing study and adoption plan, or an unresolved address.
    """
    siblings = recorded.studies.get(phase.name, ())
    stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
    if stand_ins:
        if not siblings:
            return None, None, None
        groups = "; ".join(f"{parent!r} ({', '.join(keys)})" for parent, keys in stand_ins.items())
        log.warning(
            PhaseWarning(
                phase.name,
                f"study and launch count depend on the inherited values selected by {groups}. "
                "Its finished trials are kept if those values stay the same",
            )
        )
        return None

    inherited = _inherited_override_payload(phase, inherited_winners)
    name = phase_study_name(experiment, phase, inherited)
    study = study_named(siblings, name)
    if study is not None:
        _validate_study_direction(study, experiment.metric.goal)
    trials = () if study is None else study.get_trials(deepcopy=False)
    if study is not None and phase.inherits:
        # The projection walks a refused config under its recorded identity, and the ledger
        # preflight checks only a phase that inherits nothing.
        _verify_recorded_identity(study, experiment, phase)
    plan = recorded.plans.get(name)
    if study is None or phase.inherits:
        lending = (
            lent_attempts(
                experiment,
                phase,
                inherited_winners,
                lambda parent: recorded.studies.get(parent, ()),
                _environment_identity(experiment, phase.name, require_wandb_online=False),
            )
            if phase.inherits and (study is None or next_slot(study, experiment, phase) is not None)
            else None
        )
        plan = plan_adoption(
            experiment, phase, inherited, study, siblings, study_name=name, lending=lending
        )
    adopts = plan is not None and (plan.whole_run.total > 0 or plan.partial)
    if not trials and not adopts:
        note = new_study_note(
            experiment,
            phase,
            inherited,
            [other for other in siblings if other.study_name != name],
        )
        if note is not None:
            out.notes.append(note)
    if plan is None:
        return name, study, None
    remaining = max(0, _trial_target(phase, trials) - len(_finished_trials(trials)))
    unchanged = not adopts and not plan.taken and plan.launches == (remaining, remaining)
    return name, study, None if unchanged else plan


def validate_trial_targets(experiment: Experiment) -> None:
    """Refuse a fixed-configuration or grid target that ``run`` refuses over the recorded attempts.

    :param Experiment experiment: Config whose targets may retry recorded failures.
    :raises TrialTargetRefusedError: A fixed configuration or grid requests more attempts
        than its recorded attempts let it retry.
    :raises StudyStorageUnavailableError: The ledger cannot be read to justify a raised target.
    """
    phases = [
        phase
        for phase in experiment.phases
        if not draws_whole_groups(phase)
        and (fresh := retry_target_ceiling(phase, finished=0, measured=0, retried=0)) is not None
        and phase.n_trials > fresh
    ]
    if not phases:
        return
    every = read_every_phase_study(validate_ledger(experiment), [phase.name for phase in phases])
    for phase in phases:
        if phase.inherits and every[phase.name]:
            continue
        projected = project_stale_trials(
            experiment, phase.name, every[phase.name], assume_pending_failures=True
        )
        name = phase_study_name(experiment, phase, {})
        study = study_named(projected.studies, name)
        plan = plan_adoption(experiment, phase, {}, study, projected.studies, study_name=name)
        judged = study if plan is None else plan.failed
        trials = [] if judged is None else judged.get_trials(deepcopy=False)
        refusal = trial_target_refusal(
            phase,
            finished=len(_finished_trials(trials)),
            measured=len(_measured_draw_positions(trials)),
            floor=0 if study is None else _trial_target_floor(study, experiment)[0],
        )
        if refusal is not None:
            raise target_above_ceiling(refusal, phase.name)


def _preview_ledger(
    experiment: Experiment, *, from_phase: str | None, active: bool
) -> RecordedStudies | None:
    """Read the ledger and refuse what a launch would refuse over it.

    :param Experiment experiment: Parsed experiment being previewed.
    :param str | None from_phase: Optional first phase a launch would execute.
    :param bool active: Whether another operation held the experiment lock when probed.
    :raises PhaseSweepError: A launch would refuse the tree or the recorded studies.
    :return RecordedStudies | None: Each phase's studies and plans, or ``None`` if unreadable.
    """
    # A binding matched only by its journal's place is confirmed when the ledger is read below.
    recorded_root = _check_artifact_root_binding(experiment).recorded_root
    refuse_copy_sharing_original(experiment, recorded_root)
    recorded = _read_recorded_phases(experiment, active=active)
    if recorded is None:
        return None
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
    resume_ops._reject_fixed_targets_without_study(
        experiment, from_phase=from_phase, existing_studies=studies
    )
    return replace(recorded, plans=plans)


def _preview_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedStudies | None,
    out: PhaseOutlook,
) -> PhasePreview:
    """Predict the phase's replay or trial work, and record what the plan says of it.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param RecordedStudies | None recorded: Single study snapshot, or None if unreadable.
    :param PhaseOutlook out: Receives the verdict, study, notes and example command.
    :raises PhaseSweepError: A launch would refuse the phase's recorded state or launch preflight.
    :return PhasePreview: The winner or placeholder, the trials a launch would run, and replay.
    """
    study_name = _phase_namespace(experiment.experiment, phase.name)
    study: optuna.Study | None = None
    running = 0
    if recorded is not None:
        addressed = _addressed_study(experiment, phase, inherited_winners, recorded, out)
        if addressed is None:
            out.verdict = "launch count unresolved"
            winner = _preview_trial_command(experiment, phase, inherited_winners, out)
            return PhasePreview(winner=winner, launches=None, reruns=0)
        name, study, plan = addressed
        if name is not None:
            study_name = name
        if plan is not None:
            return _preview_adoption(
                experiment, phase, inherited_winners, study, plan, study_name, recorded.studies, out
            )
        if study is not None:
            running = recorded.running.get(study.study_name, 0)
    trials = () if study is None else study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    reruns = 0
    target = _trial_target(phase, trials)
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
        # As in a run, the phase's own check notes pruned trials; the preflight checked silently.
        _validate_selection_evidence(experiment, {phase.name: study}, note_pruned=True)
        if isinstance(resumed, Winner):
            out.verdict = (
                f"accepted a partial result at {finished} of {phase.n_trials} trials: "
                "would replay it"
            )
            return _replayed_phase_preview(phase, inherited_winners, resumed)
        resume = resumed
    out.study = study_name
    if recorded is None:
        log.warning(
            PhaseWarning(
                phase.name,
                "recorded trials could not be read, so it is previewed as a fresh phase; "
                "a real run refuses a ledger it cannot read",
            )
        )
    elif running:
        log.warning(
            PhaseWarning(
                phase.name,
                f"the phase has {plural(running, 'RUNNING attempt')}; "
                "the preview projects recovery before planning its trials",
            )
        )
    if remaining == 0:
        out.verdict = (
            f"target met ({finished} of {target} trials recorded): would replay its existing result"
        )
        if study is None or resume is None or running:
            winner = _placeholder_winner(phase, inherited_winners)
        else:
            winner = _replay_met_target(
                experiment, phase, inherited_winners, study, resume, verify_evidence=False
            )
        return _replayed_phase_preview(phase, inherited_winners, winner)
    taken, lender = _stand_in_takes(
        experiment,
        phase,
        inherited_winners,
        trials,
        {} if recorded is None else recorded.studies,
        out,
    )
    if remaining > taken:
        if recorded is None or phase.inherits:
            _launch_preflight(experiment, phase.name, study, later=())
        check_gpus(experiment, phase, out)
        warn_unset_listed(experiment, _environment_identity(experiment, phase.name))
    return _preview_launches(
        experiment,
        phase,
        inherited_winners,
        remaining - taken,
        reruns,
        finished,
        out,
        conditional_reruns=conditional_member_retries(phase, target, remaining),
        taken=taken,
        lender=lender,
    )


def _stand_in_lender(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: Mapping[str, Winner],
    studies: Mapping[str, Sequence[optuna.Study]],
) -> tuple[InheritedMeasurement, tuple[str, ...]] | None:
    """Find the parent whose winner a phase's draw may take once the run has it, and what that still depends on.

    A phase that keeps what its parent selects starts from the parent's configuration whatever that is. Each value no phase has selected yet is therefore judged as a mark of its own, equal only to itself. A phase that fixes such a key to one value, or combines it with another parent's, matches only if the run selects the values that parent trained with, which is judged by giving the key the same mark everywhere. The parent's trials, recorded or yet to launch, may run under another trainer environment than the phase's, as when only the parent has a W&B gate, and a winner trained there lends nothing.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param Mapping[str, Winner] inherited_winners: Winners or stand-ins for earlier phases.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every recorded phase's studies.
    :return tuple[InheritedMeasurement, tuple[str, ...]] | None: The parent and the conditions on
        its take, none when it is certain, or ``None`` when no draw can take a winner to come.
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

    conditions: list[str] = []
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
        if found is not None:
            conditions.append(f"the run selects the values {found.parent} trained with")
    if found is None:
        return None
    identity = _environment_identity(experiment, phase.name, require_wandb_online=False)
    launched = _environment_identity(experiment, found.parent, require_wandb_online=False)
    shared = {launched.digest == identity.digest} | {
        same_cohort(identity, study, row)
        for study in studies.get(found.parent, ())
        for row in study.get_trials(deepcopy=False)
        if _trainer_seconds(row) is not None
    }
    if True not in shared:
        return None
    if False in shared:
        conditions.append("it ran under this trainer environment")
    return found, tuple(conditions)


def _possible_take_note(found: InheritedMeasurement, conditions: Sequence[str]) -> str:
    """Say which draw would take a parent's winner and what that depends on.

    :param InheritedMeasurement found: The parent and the phase's values at its configuration.
    :param Sequence[str] conditions: What the take depends on besides the draws.
    :return str: The note.
    """
    condition = f", if {' and '.join(conditions)}" if conditions else ""
    return (
        f"a draw at {' '.join(param_facts(found.baselines))} would take {found.parent}'s winner "
        f"instead of training it{condition}"
    )


def _stand_in_takes(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    trials: Sequence[optuna.trial.FrozenTrial],
    studies: Mapping[str, Sequence[optuna.Study]],
    out: PhaseOutlook,
) -> tuple[int, str | None]:
    """Count the draws a fresh phase takes from a parent's winner that has not run yet.

    The take is certain when nothing else decides it (:func:`_stand_in_lender`) and the phase draws every cell of a whole grid. When the grid is partial or the sampler random, whether a draw lands on the configuration is not known before the run. A note then says what happens if it does.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners or stand-ins for earlier phases.
    :param Sequence[optuna.trial.FrozenTrial] trials: The phase's recorded trials.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every recorded phase's studies.
    :param PhaseOutlook out: Receives the note for a take that is not certain.
    :return tuple[int, str | None]: The draws taken and the parent that lends them.
    """
    if trials:
        return 0, None
    lender = _stand_in_lender(experiment, phase, inherited_winners, studies)
    if lender is None:
        return 0, None
    found, conditions = lender
    whole_grid = phase.sampler.type == "grid" and phase.n_trials >= grid_cardinality(phase)
    if whole_grid and not conditions and found.cells is not None:
        return len(found.cells), found.parent
    out.notes.append(_possible_take_note(found, conditions))
    return 0, None


def _refusal_over_both_verdicts(
    phase: Phase, plan: AdoptionPlan, refusals: Sequence[PhaseSweepError]
) -> PhaseSweepError:
    """Combine the refusals of both projections when every re-read outcome is refused.

    :param Phase phase: The phase.
    :param AdoptionPlan plan: The projections.
    :param Sequence[PhaseSweepError] refusals: The refusal when every re-read measures, then fails.
    :return PhaseSweepError: A refusal naming both outcomes or ceilings, else the first refusal.
    """
    refusal, other = refusals
    if type(refusal) is not type(other):
        actions = {refusal.action, other.action}
        return PhaseSweepError(
            f"Phase {phase.name!r} is refused whichever way its re-read ends. If it measures: "
            f"{refusal} If it fails: {other}",
            action=actions.pop() if len(actions) == 1 else OperatorAction.INSPECT_LOGS,
            remediation=f"If it measures: {operator_step(refusal)} If it fails: "
            f"{operator_step(other)}",
        )
    ceilings = [
        retry_target_ceiling(
            phase,
            finished=len(_finished_trials(trials := projected.get_trials(deepcopy=False))),
            measured=len(_measured_draw_positions(trials)),
            retried=0,
        )
        for projected in (plan.complete, plan.failed)
    ]
    measured, failed = ceilings
    if (
        not isinstance(refusal, TrialTargetRefusedError)
        or draws_whole_groups(phase)
        or measured is None
        or failed is None
        or measured == failed
        or max(measured, failed) >= phase.n_trials
    ):
        return refusal
    return TrialTargetRefusedError(
        f"Phase {phase.name!r}: n_trials={phase.n_trials} exceeds what its kept attempts allow: "
        f"at most {measured} if every re-read measures, at most {failed} if every one fails.",
        remediation=f"Set phases[{phase.name}].n_trials to at most {min(measured, failed)}.",
        phase=phase.name,
        n_trials_at_most=min(measured, failed),
    )


def _preview_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    source: optuna.Study | None,
    plan: AdoptionPlan,
    study_name: str,
    studies: dict[str, Sequence[optuna.Study]],
    out: PhaseOutlook,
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
    :raises PhaseSweepError: A launch would refuse the projected study or its launch preflight.
    :return PhasePreview: The winner or a placeholder, and the launches when they are known.
    """
    validate_adopted_environment(experiment, phase, plan)
    if plan.whole_run.total:
        # The note names every kept row the run adopts, between launches too; the verdict counts
        # the rows taken from a parent's winner.
        reading = plan.whole_run.changed_reading(reading_settings(experiment, phase))
        out.notes.append(
            f"{reading}would {plan.whole_run.describe(planned=True)}; no kept trial would retrain"
        )
    study = plan.complete
    low = min(plan.launches)
    high_or_unknown: int | None = max(plan.launches)
    upper = max(
        launches + retries
        for launches, retries in zip(plan.launches, plan.conditional_reruns, strict=True)
    )
    conditional = any(plan.conditional_reruns)
    placeholder = plan.adoption.rereads > 0
    verdicts: list[_PhaseResume | Winner | PhaseSweepError | None] = []
    for projected in (plan.complete, plan.failed):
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
            trials = projected.get_trials(deepcopy=False)
            if isinstance(verdict, _PhaseResume) and len(_finished_trials(trials)) >= _trial_target(
                phase, trials
            ):
                verdict = _replay_met_target(
                    experiment,
                    phase,
                    inherited_winners,
                    projected,
                    verdict,
                    verify_evidence=False,
                )
            verdicts.append(verdict)
        except TrialEvidenceMissingError as exc:
            # A trial whose first reading failed has no evidence record to select by until the
            # run re-reads it. A trial kept as recorded has its evidence checked below.
            verdicts.append(None if placeholder and projected is plan.complete else exc)
        except PhaseSweepError as exc:
            verdicts.append(exc)
    refusals = [verdict for verdict in verdicts if isinstance(verdict, PhaseSweepError)]
    attempts = [
        {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in projected.get_trials(deepcopy=False)}
        for projected in (plan.complete, plan.failed)
    ]
    lone_reread = plan.adoption.rereads <= 1 and attempts[0] == attempts[1]
    if len(refusals) == len(verdicts) and (type(refusals[0]) is type(refusals[1]) or lone_reread):
        raise _refusal_over_both_verdicts(phase, plan, refusals)
    if len(refusals) == len(verdicts):
        low, high_or_unknown = 0, None
    elif refusals:
        kept = 1 if isinstance(verdicts[0], PhaseSweepError) else 0
        study = (plan.complete, plan.failed)[kept]
        upper = plan.launches[kept] + plan.conditional_reruns[kept]
        conditional = plan.conditional_reruns[kept] > 0
        if plan.partial and phase.repeats is not None:
            # An accepted partial result ends once nothing ranks. One failed member in each repeat
            # group does that without the streak that aborts when every re-read fails.
            rejected = plan.failed.get_trials(deepcopy=False)
            target = _trial_target(phase, rejected)
            rest = max(0, target - len(_finished_trials(rejected)))
            retries = conditional_member_retries(phase, target, rest)
            upper, conditional = rest + retries, retries > 0
        if kept:
            low, high_or_unknown = 0, plan.launches[1]
        elif not isinstance(refusals[0], ReplayWithoutFeasibleTrialError):
            low = plan.launches[0]
            retries = retry_target_ceiling(phase, finished=0, measured=0, retried=0) is not None
            high_or_unknown = None if retries else low
    for outcome, judged in zip(("measures", "fails"), verdicts, strict=True):
        if isinstance(judged, ReplayWithoutFeasibleTrialError) and len(refusals) == 1:
            continue
        if isinstance(judged, PhaseAbortRefusedError):
            log.warning(
                PhaseWarning(
                    phase.name,
                    f"aborts if every re-read {outcome} "
                    f"(max_consecutive_failures={phase.max_consecutive_failures})",
                )
            )
        elif isinstance(judged, PhaseSweepError):
            log.warning(
                PhaseWarning(phase.name, f"is refused if every re-read {outcome}: {judged}")
            )
    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    if plan.adoption.carried or plan.taken:
        try:
            _validate_selection_evidence(
                experiment,
                {phase.name: plan.failed},
                note_pruned=True,
                siblings={phase.name: plan.siblings},
            )
        except TrialEvidenceMissingError as exc:
            if not placeholder:
                raise
            log.warning(PhaseWarning(phase.name, f"is refused if every re-read fails: {exc}"))
    elif source is not None and source.get_trials(deepcopy=False):
        _validate_selection_evidence(experiment, {phase.name: source}, note_pruned=True)
    if plan.partial or high_or_unknown == 0:
        # A result made entirely of recorded measurements can itself lend to a later
        # phase. Give that phase the exact winner and the projection its rows live in.
        if not placeholder and verdicts and isinstance(verdicts[0], Winner):
            winner = verdicts[0]
            studies[phase.name] = (
                *(other for other in studies.get(phase.name, ()) if other.study_name != study_name),
                study,
            )
        else:
            winner = _placeholder_winner(phase, inherited_winners)
        if plan.taken and not plan.partial:
            out.verdict = _launch_verdict(0, 0, finished - plan.taken, plan.taken, plan.lender)
            return PhasePreview(winner=winner, launches=0, reruns=0, taken=plan.taken)
        reached = (
            f"accepted a partial result at {finished} of {phase.n_trials} trials"
            if plan.partial
            else f"target met ({finished} of {_trial_target(phase, trials)} trials recorded)"
        )
        evidence = "re-read" if placeholder else "recorded"
        out.verdict = f"{reached}: would select from the {evidence} evidence"
        if plan.partial and upper:
            _warn_possible_launches(phase, upper, conditional=conditional)
            return PhasePreview(winner=winner, launches=None, reruns=0)
        return PhasePreview(winner=winner, launches=0, reruns=0)
    if low > 0:
        if phase.inherits or source is None:
            _launch_preflight(experiment, phase.name, study, later=plan.later)
        warn_unset_listed(experiment, _environment_identity(experiment, phase.name))
        check_gpus(experiment, phase, out)
    # The plan counts the takes from a recorded winner, and this parent has yet to re-read its own.
    lender = _stand_in_lender(experiment, phase, inherited_winners, studies)
    if lender is not None and lender[0].cells is not None:
        held = [inheritance_cell(phase, row.params) for row in trials]
        if not all(cell in held for cell in lender[0].cells):
            out.notes.append(_possible_take_note(*lender))
    if low == high_or_unknown:
        out.study = study_name
        reruns = min(low, _pending_rerun_count(study, phase, named_in=_experiment_dir(experiment)))
        return _preview_launches(
            experiment,
            phase,
            inherited_winners,
            low,
            reruns,
            finished - plan.taken,
            out,
            conditional_reruns=max(0, upper - low),
            taken=plan.taken,
            lender=plan.lender,
        )
    out.verdict = (
        f"would launch at least {plural(low, 'trial')} to fill the target"
        if low > 0
        else "launch count unresolved"
    )
    if high_or_unknown is not None:
        _warn_possible_launches(phase, upper, conditional=conditional)
    winner = _preview_trial_command(experiment, phase, inherited_winners, out)
    return PhasePreview(winner=winner, launches=None, reruns=0)


def _warn_possible_launches(phase: Phase, most: int, *, conditional: bool) -> None:
    """Warn how many trials a phase may launch once its kept trials are read again.

    :param Phase phase: The phase.
    :param int most: The most launches either verdict on the re-reads leaves.
    :param bool conditional: Whether that counts retries of failed repeat members.
    """
    failures = " and any repeat member failures" if conditional else ""
    log.warning(
        PhaseWarning(
            phase.name,
            f"may need to launch up to {plural(most, 'trial')} depending on the re-read results{failures}",
        )
    )


def replay_study_names(
    experiment: Experiment,
    every: Mapping[str, Sequence[optuna.Study]],
    latest: Mapping[str, JsonObject],
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Resolve the study each phase addresses when its parents can already replay.

    :param Experiment experiment: Config the next run would use.
    :param Mapping[str, Sequence[optuna.Study]] every: Phase studies from one journal capture.
    :param Mapping[str, JsonObject] latest: Parent values from the captured winner files.
    :return tuple[dict[str, str], dict[str, tuple[str, ...]]]: Study names by phase, and the
        parents whose next choices could change them.
    """
    needed = {parent for phase in experiment.phases for parent in phase.inherits}
    winners: dict[str, Winner] = {}
    names: dict[str, str] = {}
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
        names[phase.name] = name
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
            elif len(_finished_trials(trials)) >= _trial_target(phase, trials):
                winners[phase.name] = _replay_met_target(
                    experiment, phase, inherited_winners, study, resumed, verify_evidence=False
                )
        except PhaseSweepError:
            continue
    return names, unresolved


def _preview_launches(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    launches: int,
    reruns: int,
    finished: int,
    out: PhaseOutlook,
    *,
    conditional_reruns: int = 0,
    taken: int = 0,
    lender: str | None = None,
) -> PhasePreview:
    """Record the phase's launch count and an example command.

    :param Experiment experiment: Configuration whose command is being previewed.
    :param Phase phase: Phase that needs the launches.
    :param dict[str, Winner] inherited_winners: Winners that supply the phase's inherited values.
    :param int launches: Number of physical launches still required.
    :param int reruns: Required launches that resume or retry an earlier trial.
    :param int finished: Trials that already count toward the target, none of them in ``taken``.
    :param PhaseOutlook out: Receives the verdict and the example command.
    :param int conditional_reruns: Additional budget for repeat member failures, defaults to zero.
    :param int taken: Trials taken from ``lender``'s winner instead of launched, defaults to zero.
    :param str | None lender: The inherited phase whose winner they are, defaults to None.
    :return PhasePreview: Projected winner and the reported counts.
    """
    out.verdict = _launch_verdict(launches, reruns, finished, taken, lender)
    if conditional_reruns:
        out.notes.append(f"budget allows {_conditional_rerun_clause(conditional_reruns)}")
    winner = _preview_trial_command(experiment, phase, inherited_winners, out)
    return PhasePreview(
        winner=winner,
        launches=launches,
        reruns=reruns,
        conditional_reruns=conditional_reruns,
        taken=taken,
    )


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
    take = f"{',' if reruns else ''} and take {taken} from {lender}'s winner" if taken else ""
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


def _replayed_phase_preview(
    phase: Phase, inherited_winners: dict[str, Winner], winner: Winner
) -> PhasePreview:
    """Preview a replayed phase, carrying inherited stand-in values forward.

    :param Phase phase: Replayed phase.
    :param dict[str, Winner] inherited_winners: Parent winners, including any stand-ins.
    :param Winner winner: Replayed or placeholder winner with composed overrides.
    :return PhasePreview: Conditional replay and the values it passes on.
    """
    carried = _inherited_placeholder_keys(phase, inherited_winners)
    stand_ins = winner.placeholder_keys.union(*carried.values()) & winner.effective_overrides.keys()
    return PhasePreview(
        winner=replace(winner, placeholder_keys=stand_ins), launches=0, reruns=0, replays=True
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
        out.placeholders = "; ".join(
            f"until {parent!r} publishes a winner: {', '.join(keys)}"
            for parent, keys in stand_ins.items()
        )
    return _placeholder_winner(
        phase,
        inherited_winners,
        sampled_params=sampled,
    )
