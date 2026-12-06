"""Why a recorded phase would refuse a run or wait to re-read kept evidence, as status reports it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.cleanup import project_stale_trials
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
)
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import _verify_recorded_identity
from phasesweep.engine.ledger import experiment_studies, phase_studies_for
from phasesweep.engine.optuna import _study_phase, _trial_target, study_named
from phasesweep.engine.pending import PendingNotice, PendingRereadNotice, pending_reread
from phasesweep.engine.selection import _no_feasible_remedy, _phase_refusal, rank_study
from phasesweep.engine.state import _finished_trials
from phasesweep.engine.study_policy import (
    _at_accepted_partial_target,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _validate_recorded_adoption_target,
)
from phasesweep.errors import (
    PERSISTENT_STUDY_KEEPS_TRIALS,
    START_AGAIN_STEP,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    operator_step,
)


@dataclass(frozen=True)
class UnpublishedWinnerStep:
    """How a retained winner gets published: the recorded cause when one blocks it, then the fix."""

    cause: str | None
    fix: str


@dataclass(frozen=True)
class PendingParentNotice(PendingNotice):
    """The displayed child's rows depend on a parent whose winner may change."""


PhaseRefusal: TypeAlias = (
    PhaseAbortRefusedError
    | StudySchemaMismatchError
    | StudyFingerprintMismatchError
    | PendingRereadNotice
    | PendingParentNotice
    | ProcessCleanupUncertainError
    | TrialEvidenceMissingError
    | TrialTargetRefusedError
)


def _study_diagnostics(
    experiment: Experiment, phase: Phase, study: optuna.Study
) -> tuple[PhaseRefusal | None, tuple[int, ...]]:
    """Report the identity, target, failure policy or evidence refusal for a known study.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase the study belongs to.
    :param optuna.Study study: The study the phase addresses.
    :return tuple[PhaseRefusal | None, tuple[int, ...]]: The refusal, and finished trials gone.
    """
    try:
        _verify_recorded_identity(study, experiment, phase)
        recovery = project_stale_trials(experiment, phase.name, phase_studies_for(study))
        if recovery.evidence_pending:
            return None, ()
        projected = study_named(recovery.studies, study.study_name)
        assert projected is not None
        recorded, study = study, projected
        # Other phases' studies can lend this one an attempt too.
        namespace = (experiment.experiment, phase.name)
        lenders = [
            *recovery.studies,
            *(
                other
                for other in experiment_studies(experiment, recorded)
                if _study_phase(other.study_name) != namespace
            ),
        ]
        _validate_recorded_adoption_target(experiment, phase, study, lenders)
        policy = _load_phase_policy_state(study, experiment)
        if not _at_accepted_partial_target(_load_accepted_partial_decision(study), phase):
            refusal = _phase_refusal(experiment, phase, study, policy)
            if (
                refusal is not None
                and recovery.running.get(study.study_name)
                and _phase_refusal(
                    experiment, phase, recorded, _load_phase_policy_state(recorded, experiment)
                )
                is None
            ):
                # An abort that follows only from how a RUNNING trial would settle is not
                # recorded yet: status already says to rerun to settle the trial, and that run
                # reports the abort beside the trial's failure reason. One a finished trial
                # already recorded is shown with the step the settled study will need.
                refusal = None
            if refusal is not None:
                return refusal, ()
        return None, _selection_evidence(experiment, phase, study)
    except (
        ProcessCleanupUncertainError,
        StudyFingerprintMismatchError,
        StudySchemaMismatchError,
        TrialEvidenceMissingError,
        TrialTargetRefusedError,
    ) as exc:
        return exc, ()


def _pending_study_notices(
    experiment: Experiment,
    every: Mapping[str, Sequence[optuna.Study]],
    study_names: Mapping[str, str],
    unresolved: Mapping[str, tuple[str, ...]],
) -> dict[str, PhaseRefusal]:
    """Describe pending evidence reads and child studies that depend on a parent's next result.

    :param Experiment experiment: Current config.
    :param Mapping[str, Sequence[optuna.Study]] every: Every study of each phase, oldest first.
    :param Mapping[str, str] study_names: The study each phase addresses.
    :param Mapping[str, tuple[str, ...]] unresolved: Parents that may change the address.
    :return dict[str, PhaseRefusal]: The notice or study refusal, by phase name.
    """
    pending: dict[str, PhaseRefusal] = {}
    for phase in experiment.phases:
        parents = unresolved.get(phase.name, ())
        name = study_names.get(phase.name)
        if name is None:
            continue
        if parents:
            names = ", ".join(repr(parent) for parent in parents)
            pending[phase.name] = PendingParentNotice(
                f"Phase {phase.name!r} shows counts using the last recorded values from {names}. "
                "Its study depends on the values selected by the next run.",
                remediation="Run the current configuration to select the parent winners.",
                parents=parents,
            )
        try:
            studies = every.get(phase.name, [])
            study = study_named(studies, name)
            if study is not None and study.get_trials(deepcopy=False):
                continue
            recovery = project_stale_trials(experiment, phase.name, studies)
            if recovery.evidence_pending:
                continue
            notice = pending_reread(experiment, phase, name, recovery.studies, unsettled=parents)
        except (
            ProcessCleanupUncertainError,
            StudyFingerprintMismatchError,
            StudySchemaMismatchError,
        ) as exc:
            if not parents:
                pending[phase.name] = exc
            continue
        if notice is not None:
            pending[phase.name] = notice
    return pending


def _phase_refusals(
    experiment: Experiment,
    studies: Mapping[str, optuna.Study],
    pending: Mapping[str, PhaseRefusal],
) -> tuple[dict[str, PhaseRefusal], dict[str, tuple[int, ...]]]:
    """Give the refusal a run would meet at each phase, in the study it would address.

    :param Experiment experiment: Current config.
    :param Mapping[str, optuna.Study] studies: Addressed studies by phase name.
    :param Mapping[str, PhaseRefusal] pending: Pending notices by phase name.
    :return tuple[dict[str, PhaseRefusal], dict[str, tuple[int, ...]]]: Refusals by phase, and
        finished trials gone by phase.
    """
    refusals: dict[str, PhaseRefusal] = dict(pending)
    pruned: dict[str, tuple[int, ...]] = {}
    for phase in experiment.phases:
        study = studies.get(phase.name)
        if study is None or phase.name in refusals:
            continue
        refusal, gone = _study_diagnostics(experiment, phase, study)
        if gone:
            pruned[phase.name] = gone
        if refusal is not None:
            refusals[phase.name] = refusal
    return _point_children_at_refused_parents(experiment, refusals), pruned


def _point_children_at_refused_parents(
    experiment: Experiment, refusals: dict[str, PhaseRefusal]
) -> dict[str, PhaseRefusal]:
    """Give a child waiting on a refused parent the parent's fix, not a run that would be refused.

    :param Experiment experiment: Current config.
    :param dict[str, PhaseRefusal] refusals: Refusals and notices by phase name.
    :return dict[str, PhaseRefusal]: The same, with child notices carrying the parent's step.
    """
    blockers: dict[str, PhaseSweepError] = {}
    resolved = dict(refusals)
    for phase in experiment.phases:
        current = resolved.get(phase.name)
        if isinstance(current, PendingNotice):
            blocker = next((blockers[name] for name in current.parents if name in blockers), None)
            if blocker is not None:
                blockers[phase.name] = blocker
                resolved[phase.name] = PendingParentNotice(
                    str(current), remediation=operator_step(blocker), parents=current.parents
                )
        elif current is not None:
            blockers[phase.name] = current
    return resolved


def unpublished_winner_step(
    experiment: Experiment, studies: Mapping[str, optuna.Study]
) -> UnpublishedWinnerStep:
    """Give one publication remedy from a phase without a feasible winner, for an idle experiment.

    :param Experiment experiment: Current config.
    :param Mapping[str, optuna.Study] studies: Addressed studies by phase name.
    :return UnpublishedWinnerStep: The recorded cause and remedy, or the rerun instruction.
    """
    if not experiment.persistent:
        return UnpublishedWinnerStep(None, START_AGAIN_STEP)
    for phase in experiment.phases:
        study = studies.get(phase.name)
        if study is None:
            continue
        trials = study.get_trials(deepcopy=False)
        if len(_finished_trials(trials)) < _trial_target(phase, trials):
            continue
        if not rank_study(study, experiment, phase).members:
            return UnpublishedWinnerStep(
                f"Phase {phase.name!r} has no feasible winner.",
                _no_feasible_remedy(experiment, trials, phase),
            )
    return UnpublishedWinnerStep(
        None, f"Rerun the same config to resume and publish; {PERSISTENT_STUDY_KEEPS_TRIALS}."
    )
