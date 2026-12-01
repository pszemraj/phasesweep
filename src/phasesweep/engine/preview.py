"""Read-only dry-run planning from captured ledger studies."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import optuna

import phasesweep.engine.resume as resume_ops
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    _placeholder_values_for,
    retry_target_ceiling,
    trial_target_refusal,
)
from phasesweep.engine.artifact_roots import (
    _check_published_phase_studies,
    _check_study_artifact_root,
)
from phasesweep.engine.cleanup import project_stale_trials
from phasesweep.engine.errors import (
    StudyStorageUnavailableError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
)
from phasesweep.engine.evidence import _validate_selection_evidence
from phasesweep.engine.fingerprints import (
    CarriesOverrides,
    _inherited_override_payload,
    _inherited_override_suppliers,
    _judge_record,
    _local_keys,
    _phase_fingerprint,
    new_study_note,
    phase_study_name,
    reading_settings,
)
from phasesweep.engine.growth import describe_gains
from phasesweep.engine.guards import (
    _raise_collected_errors,
    _validate_known_study_direction,
    known_studies,
)
from phasesweep.engine.ledger import open_preview_study, read_every_phase_study, validate_ledger
from phasesweep.engine.optuna import (
    _measured_draw_positions,
    _phase_namespace,
    _suggest_all,
    study_named,
)
from phasesweep.engine.paths import _phase_dir
from phasesweep.engine.phase import (
    _composed_overrides,
    _judge_recorded_phase,
    _PhaseResume,
    _replay_met_target,
    _winner_completion,
)
from phasesweep.engine.reread import AdoptionPlan, plan_adoption
from phasesweep.engine.selection import PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    Winner,
    _finished_trials,
    _recorded_identity,
)
from phasesweep.engine.study_policy import (
    ReachedStudy,
    _accepted_trial_target,
    _launch_preflight,
    _load_phase_policy_state,
    _pending_rerun_count,
    _reached_study_refusals,
    _validate_study_direction,
    _validate_study_schema,
)
from phasesweep.errors import OperatorAction, PhaseSweepError, operator_step
from phasesweep.run_report import phase_start, rerun_clause
from phasesweep.runtime.commands import render_command
from phasesweep.runtime.gpu import GpuPool
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.terminal import REPORT_LOGGER, plural, shell_word

log = logging.getLogger(REPORT_LOGGER)


def warn_dry_run(message: str, *args: object) -> None:
    """Log a dry-run warning with the ``DRY RUN warning`` label.

    :param str message: Logging format string, without the label.
    :param object args: Values substituted into the format string.
    """
    log.warning(f"DRY RUN warning: {message}", *args)


@dataclass(frozen=True, slots=True)
class RecordedPhase:
    """What a ledger already holds for one phase."""

    #: Attempts that count toward ``n_trials`` after projected recovery.
    finished: int
    #: Attempts that were RUNNING in the capture, before projected recovery.
    running: int
    #: The phase's study as a read-only snapshot, or ``None`` when the ledger holds none.
    study: optuna.Study | None
    #: The adoption projection, when one exists.
    plan: AdoptionPlan | None = None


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


def _dry_run_total_line(previews: Sequence[PhasePreview]) -> str:
    """Total the launch counts of the previewed phases.

    :param Sequence[PhasePreview] previews: The previewed phases, in order.
    :return str: The line, without the ``DRY RUN`` prefix.
    """
    trials = sum(preview.launches for preview in previews if preview.launches is not None)
    reruns = sum(preview.reruns for preview in previews)
    launching = sum(1 for preview in previews if preview.launches)
    replaying = sum(1 for preview in previews if preview.replays)
    unknown = sum(1 for preview in previews if preview.launches is None)
    line = f"total: would launch {plural(trials, 'trial')} "
    if reruns:
        line += f"({plural(reruns, 'rerun')}) "
    line += f"across {plural(launching, 'phase')}"
    if unknown and not launching:
        line = "total: no launches for phases with known counts"
    if replaying:
        line += f" ({replaying} other {'phase replays' if replaying == 1 else 'phases replay'})"
    if unknown:
        line += f". Launch counts are unresolved for {plural(unknown, 'phase')}"
    return line


#: Every study of each phase as the ledger holds it, oldest first, by phase name.
RecordedStudies = Mapping[str, Sequence[RecordedPhase]]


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
        warn_dry_run(
            "the ledger could not be inspected, and a real run refuses a ledger it cannot read: %s",
            exc,
        )
        return None
    recorded = {}
    for phase in experiment.phases:
        projected = project_stale_trials(experiment, phase.name, studies[phase.name])
        if projected.evidence_pending and active:
            raise PhaseSweepError(
                f"Phase {phase.name!r} has a trial whose training finished and whose result the "
                "active operation has not read yet, so the dry run cannot count its trials.",
                action=OperatorAction.RETRY,
                remediation=(
                    "Run the dry run again once the active run has recorded that trial's result, "
                    "which `phasesweep status --trials` with the same config shows."
                ),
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
        recorded[phase.name] = [
            RecordedPhase(
                len(_finished_trials(study.get_trials(deepcopy=False))),
                projected.running.get(study.study_name, 0),
                study,
            )
            for study in projected.studies
        ]
    return recorded


def _addressed_record(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: Sequence[RecordedPhase],
) -> tuple[str | None, RecordedPhase | None]:
    """Pick the recorded study a phase addresses under its parents' winners.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins for them.
    :param Sequence[RecordedPhase] recorded: Every study the phase has.
    :return tuple[str | None, RecordedPhase | None]: The study name and its record; either is
        ``None`` when a stand-in prevents choosing.
    """
    fresh = RecordedPhase(finished=0, running=0, study=None)
    stand_ins = _inherited_placeholder_keys(phase, inherited_winners)
    if stand_ins and not any(record.study is not None for record in recorded):
        return None, fresh
    if stand_ins:
        groups = "; ".join(f"{parent!r} ({', '.join(keys)})" for parent, keys in stand_ins.items())
        warn_dry_run(
            "phase=%s study and launch count depend on the inherited values selected by %s. "
            "Earlier trials may be reused",
            phase.name,
            groups,
        )
        return None, None
    inherited = _inherited_override_payload(phase, inherited_winners)
    name = phase_study_name(experiment, phase, inherited)
    addressed = next(
        (r for r in recorded if r.study is not None and r.study.study_name == name), None
    )
    if addressed is not None and addressed.study is not None:
        _validate_study_direction(addressed.study, experiment.metric.goal)
    record = fresh if addressed is None else addressed
    plan = record.plan
    if record.study is None or phase.inherits:
        plan = plan_adoption(
            experiment,
            phase,
            inherited,
            record.study,
            [r.study for r in recorded if r.study is not None],
            study_name=name,
        )
    remaining = max(0, phase.n_trials - record.finished)
    if plan is not None and (
        plan.adoption.total or plan.partial or plan.launches != (remaining, remaining)
    ):
        return name, replace(record, plan=plan)
    if record.study is None or not record.study.get_trials(deepcopy=False):
        note = new_study_note(
            experiment,
            phase,
            inherited,
            [r.study for r in recorded if r.study is not None and r.study.study_name != name],
        )
        if note is not None:
            log.info("DRY RUN phase=%s %s", phase.name, note)
    return name, replace(record, plan=None) if record.plan is not None else record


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
        if (fresh := retry_target_ceiling(phase, finished=0, measured=0)) is not None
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
            accepted=0 if study is None else _accepted_trial_target(study),
        )
        if refusal is not None:
            raise TrialTargetRefusedError(refusal[0], remediation=refusal[1])


def _preview_ledger(
    experiment: Experiment, *, from_phase: str | None, active: bool
) -> RecordedStudies | None:
    """Read the ledger and refuse what a launch would refuse over it.

    :param Experiment experiment: Parsed experiment being previewed.
    :param str | None from_phase: Optional first phase a launch would execute.
    :param bool active: Whether another operation held the experiment lock when probed.
    :raises PhaseSweepError: A launch would refuse the recorded studies.
    :return RecordedStudies | None: Each phase's studies and plans, or ``None`` if unreadable.
    """
    recorded = _read_recorded_phases(experiment, active=active)
    if recorded is None:
        return None
    studies = {
        name: tuple(record.study for record in records if record.study is not None)
        for name, records in recorded.items()
        if records
    }
    _check_published_phase_studies(experiment, studies, from_phase=from_phase)
    for bound_study in (study for every in studies.values() for study in every):
        _check_study_artifact_root(bound_study, experiment)
    resume_ops._preflight_missing_reached_phase_environments(
        experiment, studies, from_phase=from_phase
    )
    errors: list[Exception] = []
    checked: dict[str, tuple[optuna.Study, ...]] = {}
    for phase in experiment.phases:
        for study in studies.get(phase.name, ()):
            try:
                _validate_known_study_direction(experiment, phase, study)
                _validate_study_schema(study)
            except Exception as exc:
                errors.append(exc)
            else:
                checked[phase.name] = (*checked.get(phase.name, ()), study)
    known = known_studies(experiment, checked)
    reached: list[ReachedStudy] = []
    for _index, phase in experiment.phases_from(from_phase):
        known_study = known.get(phase.name)
        if known_study is None:
            continue
        reached.append(ReachedStudy(phase, known_study, siblings=studies[phase.name]))
    plans: dict[str, AdoptionPlan] = {}
    errors.extend(_reached_study_refusals(experiment, reached, preview_plans=plans))
    _raise_collected_errors(errors)
    resume_ops._reject_fixed_targets_without_study(
        experiment, from_phase=from_phase, existing_studies=studies
    )
    if not plans:
        return recorded
    return {
        phase_name: [
            replace(record, plan=plans[held.study_name])
            if (held := record.study) is not None and held.study_name in plans
            else record
            for record in records
        ]
        for phase_name, records in recorded.items()
    }


def _preview_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded_studies: Sequence[RecordedPhase] | None,
) -> PhasePreview:
    """Log and return the phase's predicted replay or trial work.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param Sequence[RecordedPhase] | None recorded_studies: The phase's studies, or ``None``.
    :raises PhaseSweepError: A launch would refuse the phase's recorded state or launch preflight.
    :return PhasePreview: The winner or placeholder, the trials a launch would run, and replay.
    """
    recorded: RecordedPhase | None = None
    study_name = _phase_namespace(experiment.experiment, phase.name)
    if recorded_studies is not None:
        addressed, recorded = _addressed_record(
            experiment, phase, inherited_winners, recorded_studies
        )
        if recorded is None:
            winner = _preview_trial_command(experiment, phase, inherited_winners)
            return PhasePreview(winner=winner, launches=None, reruns=0)
        study_name = study_name if addressed is None else addressed
    if recorded is not None and recorded.plan is not None:
        return _preview_adoption(experiment, phase, inherited_winners, recorded, study_name)
    finished = 0 if recorded is None else recorded.finished
    reruns = 0
    remaining = max(0, phase.n_trials - finished)
    study: optuna.Study | None = None
    resume: _PhaseResume | None = None
    phase_fingerprint = _phase_fingerprint(experiment, phase, inherited_winners)
    if (
        recorded is not None
        and recorded.study is not None
        and recorded.study.get_trials(deepcopy=False)
    ):
        # Judged only: the preview reads a snapshot and records nothing.
        verdict = _judge_record(
            _recorded_identity(recorded.study),
            recorded.study.get_trials(deepcopy=False),
            recorded.study.study_name,
            experiment,
            phase,
            _inherited_override_payload(phase, inherited_winners),
        )
        phase_fingerprint = verdict.fingerprint
        if verdict.gained:
            log.info(
                "DRY RUN phase=%s search_space gains %s: keeps its %s.",
                phase.name,
                describe_gains(verdict.gained, sampler=phase.sampler),
                plural(finished, "finished trial"),
            )
    if recorded is not None and recorded.study is not None:
        study = recorded.study
        reruns = _pending_rerun_count(study, phase)
        resumed = _judge_recorded_phase(
            experiment,
            phase,
            inherited_winners,
            study,
            policy_state=_load_phase_policy_state(study, experiment),
            phase_fingerprint=phase_fingerprint,
            verify_evidence=False,
        )
        if phase.inherits:
            _validate_selection_evidence(experiment, {phase.name: study})
        if isinstance(resumed, Winner):
            log.info(
                "DRY RUN phase=%s accepted a partial result at %d of %d trials: would "
                "replay it and launch no trials",
                phase.name,
                finished,
                phase.n_trials,
            )
            return _replayed_phase_preview(phase, inherited_winners, resumed)
        resume = resumed
    log.info(
        phase_start(
            experiment,
            phase,
            finished=finished,
            remaining=remaining,
            reruns=reruns,
            study=study_name,
        )
    )
    if recorded is None:
        warn_dry_run(
            "phase=%s recorded trials could not be read, so it is "
            "previewed as a fresh phase; a real run refuses a ledger it cannot read",
            phase.name,
        )
    elif recorded.running:
        warn_dry_run(
            "phase=%s has %s; the preview projects recovery before planning its trials",
            phase.name,
            plural(recorded.running, "RUNNING attempt"),
        )
    if remaining == 0:
        log.info(
            "DRY RUN phase=%s target met (%d of %d trials recorded): would replay its existing "
            "result and launch no trials",
            phase.name,
            finished,
            phase.n_trials,
        )
        if study is None or resume is None or (recorded is not None and recorded.running):
            winner = _placeholder_winner(phase, inherited_winners)
        else:
            winner = _replay_met_target(
                experiment, phase, inherited_winners, study, resume, verify_evidence=False
            )
        return _replayed_phase_preview(phase, inherited_winners, winner)
    if recorded is None or phase.inherits:
        _launch_preflight(experiment, phase.name, None if recorded is None else recorded.study)
    GpuPool.for_phase(phase, cuda_visible_devices=experiment.env.get("CUDA_VISIBLE_DEVICES"))
    return _preview_launches(experiment, phase, inherited_winners, remaining, reruns)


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
        )
        for projected in (plan.complete, plan.failed)
    ]
    measured, failed = ceilings
    if (
        not isinstance(refusal, TrialTargetRefusedError)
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
    )


def _preview_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    recorded: RecordedPhase,
    study_name: str,
) -> PhasePreview:
    """Preview a phase whose study would adopt kept attempts from the phase's other studies.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners, or stand-ins, for earlier phases.
    :param RecordedPhase recorded: The addressed study's record, with its plan.
    :param str study_name: The addressed study's name.
    :raises PhaseSweepError: A launch would refuse the projected study or its launch preflight.
    :return PhasePreview: The winner or a placeholder, and the launches when they are known.
    """
    plan = recorded.plan
    assert plan is not None
    if plan.adoption.total:
        log.info(
            "DRY RUN phase=%s %swould %s; no kept trial would retrain",
            phase.name,
            plan.adoption.changed_reading(reading_settings(experiment, phase)),
            plan.adoption.describe(planned=True),
        )
    study = plan.complete
    low = min(plan.launches)
    high_or_unknown: int | None = max(plan.launches)
    placeholder = plan.adoption.rereads > 0
    if not plan.partial:
        verdicts: list[_PhaseResume | Winner | PhaseSweepError] = []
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
                if isinstance(verdict, _PhaseResume) and len(_finished_trials(trials)) >= (
                    phase.n_trials
                ):
                    _replay_met_target(
                        experiment,
                        phase,
                        inherited_winners,
                        projected,
                        verdict,
                        verify_evidence=False,
                    )
                verdicts.append(verdict)
            except PhaseSweepError as exc:
                verdicts.append(exc)
        refusals = [verdict for verdict in verdicts if isinstance(verdict, PhaseSweepError)]
        attempts = [
            {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in projected.get_trials(deepcopy=False)}
            for projected in (plan.complete, plan.failed)
        ]
        lone_reread = plan.adoption.rereads <= 1 and attempts[0] == attempts[1]
        if len(refusals) == len(verdicts) and (
            type(refusals[0]) is type(refusals[1]) or lone_reread
        ):
            raise _refusal_over_both_verdicts(phase, plan, refusals)
        if len(refusals) == len(verdicts):
            low, high_or_unknown = 0, None
        elif refusals:
            kept = 1 if isinstance(verdicts[0], PhaseSweepError) else 0
            study = (plan.complete, plan.failed)[kept]
            if kept:
                low, high_or_unknown = 0, plan.launches[1]
            elif not isinstance(refusals[0], ReplayWithoutFeasibleTrialError):
                low = plan.launches[0]
                retries = retry_target_ceiling(phase, finished=0, measured=0) is not None
                high_or_unknown = None if retries else low
        for outcome, judged in zip(("measures", "fails"), verdicts, strict=True):
            if isinstance(judged, ReplayWithoutFeasibleTrialError) and len(refusals) == 1:
                continue
            if isinstance(judged, PhaseAbortRefusedError):
                warn_dry_run(
                    "phase=%s aborts if every re-read %s (max_consecutive_failures=%d)",
                    phase.name,
                    outcome,
                    phase.max_consecutive_failures,
                )
            elif isinstance(judged, PhaseSweepError):
                warn_dry_run(
                    "phase=%s is refused if every re-read %s: %s", phase.name, outcome, judged
                )
    finished = len(_finished_trials(study.get_trials(deepcopy=False)))
    if plan.adoption.carried:
        try:
            _validate_selection_evidence(experiment, {phase.name: plan.failed})
        except TrialEvidenceMissingError as exc:
            if not placeholder:
                raise
            warn_dry_run("phase=%s is refused if every re-read fails: %s", phase.name, exc)
    elif recorded.study is not None and recorded.study.get_trials(deepcopy=False):
        _validate_selection_evidence(experiment, {phase.name: recorded.study})
    if plan.partial or high_or_unknown == 0:
        log.info(
            "DRY RUN phase=%s %s: would select from the %s evidence and launch no trials",
            phase.name,
            f"accepted a partial result at {finished} of {phase.n_trials} trials"
            if plan.partial
            else f"target met ({finished} of {phase.n_trials} trials recorded)",
            "re-read" if placeholder else "recorded",
        )
        winner = _placeholder_winner(phase, inherited_winners)
        return PhasePreview(winner=winner, launches=0, reruns=0)
    if low > 0:
        if phase.inherits or recorded.study is None:
            _launch_preflight(experiment, phase.name, study)
        GpuPool.for_phase(phase, cuda_visible_devices=experiment.env.get("CUDA_VISIBLE_DEVICES"))
    if low == high_or_unknown:
        reruns = min(low, _pending_rerun_count(study, phase))
        log.info(
            phase_start(
                experiment,
                phase,
                finished=finished,
                remaining=max(0, phase.n_trials - finished),
                reruns=reruns,
                study=study_name,
            )
        )
        return _preview_launches(experiment, phase, inherited_winners, low, reruns)
    if low > 0:
        log.info(
            "DRY RUN phase=%s would launch at least %s to fill the target",
            phase.name,
            plural(low, "trial"),
        )
    if high_or_unknown is not None:
        warn_dry_run(
            "phase=%s may need to launch up to %s depending on the re-read results",
            phase.name,
            plural(high_or_unknown, "trial"),
        )
    winner = _preview_trial_command(experiment, phase, inherited_winners)
    return PhasePreview(winner=winner, launches=None, reruns=0)


def replay_study_names(
    experiment: Experiment,
    every: Mapping[str, Sequence[optuna.Study]],
    latest: Mapping[str, CarriesOverrides],
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Resolve the study each phase addresses when its parents can already replay.

    :param Experiment experiment: Config the next run would use.
    :param Mapping[str, Sequence[optuna.Study]] every: Phase studies from one journal capture.
    :param Mapping[str, CarriesOverrides] latest: Parent values from the captured winner files.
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
            previous = latest.get(phase.name)
            observed = {} if previous is None else previous.effective_overrides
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
                ).fingerprint,
                verify_evidence=False,
                emit_advisories=False,
            )
            if isinstance(resumed, Winner):
                winners[phase.name] = resumed
            elif len(_finished_trials(trials)) >= phase.n_trials:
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
) -> PhasePreview:
    """Log the phase's launch count and an example command.

    :param Experiment experiment: Configuration whose command is being previewed.
    :param Phase phase: Phase that needs the launches.
    :param dict[str, Winner] inherited_winners: Winners that supply the phase's inherited values.
    :param int launches: Number of physical launches still required.
    :param int reruns: Required launches that resume or retry an earlier trial.
    :return PhasePreview: Projected winner and the reported counts.
    """
    of_them = f", {rerun_clause(reruns)}" if reruns else ""
    log.info("DRY RUN phase=%s would launch %s%s", phase.name, plural(launches, "trial"), of_them)
    winner = _preview_trial_command(experiment, phase, inherited_winners)
    return PhasePreview(winner=winner, launches=launches, reruns=reruns)


def _inherited_placeholder_keys(
    phase: Phase,
    inherited_winners: dict[str, Winner],
) -> dict[str, list[str]]:
    """Name the stand-in keys among the values the phase inherits.

    :param Phase phase: The phase whose inheritance order decides which parent supplies a key.
    :param dict[str, Winner] inherited_winners: Parent-phase winners, or stand-ins for them.
    :return dict[str, list[str]]: Sorted stand-in keys per supplying parent, in inheritance order.
    """
    suppliers = _inherited_override_suppliers(phase, inherited_winners)
    inherited = suppliers.keys() - _local_keys(phase)
    return {
        parent: sorted(keys)
        for parent in phase.inherits
        if (
            keys := {
                key
                for key in inherited_winners[parent].placeholder_keys & inherited
                if suppliers[key] == parent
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
    effective = _composed_overrides(phase, placeholder_params, inherited_winners, winner=True)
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
) -> Winner:
    """Render and log one example trial command for the phase without launching anything.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being previewed.
    :param dict[str, Winner] inherited_winners: Winners loaded for phases earlier in the chain.
    :return Winner: A placeholder built from the previewed sample.
    """
    sample_trial = open_preview_study(experiment, phase).ask()
    sampled = _suggest_all(sample_trial, phase)
    overrides = _composed_overrides(phase, sampled, inherited_winners, winner=False)
    preview_dir = _phase_dir(experiment, phase.name) / "trial_dryrun"
    cmd = render_command(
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
    note = ""
    if stand_ins:
        groups = "; ".join(
            f"until {parent!r} publishes a winner: {', '.join(keys)}"
            for parent, keys in stand_ins.items()
        )
        note = f" (placeholders {groups})"
    log.info("DRY RUN example command%s:\n  %s", note, cmd)

    return _placeholder_winner(
        phase,
        inherited_winners,
        sampled_params=sampled,
    )
