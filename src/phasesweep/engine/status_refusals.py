"""Why a recorded phase would refuse a run or wait to re-read kept evidence, as status reports it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.adoption_plan import PendingNotice, pending_reread
from phasesweep.engine.cleanup import project_stale_trials
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import (
    StudyAddress,
    _verify_recorded_identity,
)
from phasesweep.engine.optuna import study_named
from phasesweep.engine.preview import StudyAddresses
from phasesweep.engine.study_policy import validate_recorded_adoption
from phasesweep.engine.trainings import TrainingPool
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.terminal import and_list, plural

PhaseRefusal: TypeAlias = (
    NoFeasibleTrialError
    | PhaseAbortRefusedError
    | StudySchemaMismatchError
    | StudyFingerprintMismatchError
    | PendingNotice
    | ProcessCleanupUncertainError
    | TrialEvidenceMissingError
)


def _study_diagnostics(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    inherited: JsonObject,
    siblings: Sequence[optuna.Study],
    pool: TrainingPool,
) -> PhaseRefusal | None:
    """Report the identity, environment or evidence refusal for a known study, else the finished trials the next run adds to it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase the study belongs to.
    :param optuna.Study study: The study the phase addresses.
    :param JsonObject inherited: The parent layer that addresses it.
    :param Sequence[optuna.Study] siblings: Every study of the phase.
    :param TrainingPool pool: What the experiment trained, which can fill a draw that would launch.
    :return PhaseRefusal | None: The refusal or notice, or ``None``.
    """
    try:
        _verify_recorded_identity(study, experiment, phase)
        plan = validate_recorded_adoption(experiment, phase, inherited, study, siblings, pool)
        _selection_evidence(experiment, phase, study, siblings=siblings)
    except (
        ProcessCleanupUncertainError,
        StudyFingerprintMismatchError,
        StudySchemaMismatchError,
        TrialEvidenceMissingError,
    ) as exc:
        return exc
    added = 0 if plan is None else plan.whole_run.finished
    if not added:
        return None
    return PendingNotice(
        f"Phase {phase.name!r} has trials from other settings that count here too; the next run "
        f"adds up to {plural(added, 'finished trial')}."
    )


def _pending_study_notices(
    experiment: Experiment,
    every: Mapping[str, Sequence[optuna.Study]],
    addresses: Mapping[str, StudyAddress],
    unresolved: Mapping[str, tuple[str, ...]],
    pool: TrainingPool,
) -> dict[str, PhaseRefusal]:
    """Describe pending evidence reads and child studies that depend on a parent's next result.

    :param Experiment experiment: Current config.
    :param Mapping[str, Sequence[optuna.Study]] every: Every study of each phase, oldest first.
    :param Mapping[str, StudyAddress] addresses: The study each phase addresses.
    :param Mapping[str, tuple[str, ...]] unresolved: Parents that may change the address.
    :param TrainingPool pool: What the experiment trained.
    :return dict[str, PhaseRefusal]: The notice or study refusal, by phase name.
    """
    pending: dict[str, PhaseRefusal] = {}
    for phase in experiment.phases:
        parents = unresolved.get(phase.name, ())
        address = addresses.get(phase.name)
        if address is None:
            continue
        if parents:
            pending[phase.name] = PendingNotice(
                f"Phase {phase.name!r}: counts use the last recorded winner of "
                f"{and_list([repr(parent) for parent in parents])}, which the next run selects "
                "again."
            )
        try:
            studies = every.get(phase.name, [])
            study = study_named(studies, address.name)
            if study is not None and study.get_trials(deepcopy=False):
                continue
            recovery = project_stale_trials(experiment, phase.name, studies)
            if recovery.evidence_pending:
                continue
            notice = pending_reread(
                experiment, phase, address, recovery.studies, pool, unsettled=parents
            )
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
    experiment: Experiment, pending: Mapping[str, PhaseRefusal], replayed: StudyAddresses
) -> dict[str, PhaseRefusal]:
    """Give the refusal a run would meet at each phase, in the study it would address.

    :param Experiment experiment: Current config.
    :param Mapping[str, PhaseRefusal] pending: Pending notices by phase name.
    :param StudyAddresses replayed: What the next run's phases stand on.
    :return dict[str, PhaseRefusal]: Refusals by phase.
    """
    refusals: dict[str, PhaseRefusal] = dict(pending)
    for phase in experiment.phases:
        final = replayed.refusals.get(phase.name)
        address = replayed.addresses.get(phase.name)
        siblings = replayed.recorded.studies.get(phase.name, ())
        if isinstance(final, PhaseRefusal):
            refusals[phase.name] = final
        elif (
            phase.name not in refusals
            and address is not None
            and (study := study_named(siblings, address.name)) is not None
        ):
            pool = replayed.recorded.trainings.pool
            refusal = _study_diagnostics(
                experiment, phase, study, address.inherited, siblings, pool
            )
            if refusal is not None:
                refusals[phase.name] = refusal
    return refusals
