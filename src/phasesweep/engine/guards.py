"""Existing-study preflight orchestration."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.attempts import _PreflightCleanupReport
from phasesweep.engine.cleanup import RecoveryPass
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrialTargetRefusedError,
)
from phasesweep.engine.fingerprints import _recorded_goal, phase_study_name
from phasesweep.engine.ledger import (
    ClaimedLedger,
    claim_ledger,
    experiment_studies_for,
    read_every_phase_study,
    validate_ledger,
)
from phasesweep.engine.state import Winner
from phasesweep.engine.study_policy import (
    _reached_study_refusals,
    _validate_study_direction,
    _validate_study_schema,
)
from phasesweep.engine.trainings import TrainingPool, training_pool
from phasesweep.errors import (
    ForeignPidNamespaceError,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
)


def _validate_known_study_direction(
    experiment: Experiment, phase: Phase, study: optuna.Study
) -> None:
    """Check a saved study's direction when its goal is known before phase selection.

    :param Experiment experiment: Config that determines the reached root study.
    :param Phase phase: Config for the phase that owns the study.
    :param optuna.Study study: Existing study, which may be waiting for its identity.
    :raises StudySchemaMismatchError: The study's stored direction contradicts its known goal.
    """
    goal = _recorded_goal(study)
    if (
        goal is None
        and not phase.inherits
        and study.study_name == phase_study_name(experiment, phase, {})
    ):
        goal = experiment.metric.goal
    if goal is not None:
        _validate_study_direction(study, goal)


def _preflight_existing_studies(
    ledger: ClaimedLedger,
    *,
    cleanup_report: _PreflightCleanupReport | None = None,
    from_phase: str | None = None,
    after_run: bool = False,
) -> dict[str, tuple[optuna.Study, ...]]:
    """Validate and reap every existing study of every declared phase, whichever the config addresses.

    :param ClaimedLedger ledger: Handle from :func:`phasesweep.engine.ledger.claim_ledger`;
        its ``studies`` are the only studies inspected unless ``after_run``.
    :param _PreflightCleanupReport | None cleanup_report: Optional shared report to
        accumulate cleanup evidence into; a fresh one is created if omitted.
    :param str | None from_phase: Optional resume point. Recovery and schema checks
        still cover every phase; trial-target validation starts at this reached phase.
    :param bool after_run: Claim the ledger afresh first, keeping ``ledger``'s in-memory
        studies, to reconcile what the ending run left, defaults to False.
    :return dict[str, tuple[optuna.Study, ...]]: Every checked study of each phase, oldest
        first, by phase name (phases with no durable study yet are omitted).
    :raises ArtifactRootConflictError: With ``after_run``, the tree or a persistent study is
        bound to a different owner; raised before any reaping.
    :raises PublishedStudyMissingError: With ``after_run``, a reached phase has a published
        winner but its persistent study is absent or empty.
    :raises StudyStorageUnavailableError: A phase's persistent storage could not
        be read while its stale trials were recovered.
    :raises StudySchemaMismatchError: A phase's study uses an incompatible
        storage schema.
    :raises TrialTargetRefusedError: A phase's study already finished more
        trials than the current config requests.
    :raises ProcessCleanupUncertainError: Stale-trial cleanup could not be
        confirmed safe for a phase's study.
    :raises StudyFingerprintMismatchError: A reached study recorded another experiment or
        phase config, or a reached phase that needs new trials holds trials from another
        trainer-environment cohort; see
        :func:`phasesweep.engine.study_policy._reached_study_refusals` for the order.
    :raises PhaseSweepError: A reached phase that needs new trials could not start them
        (see :func:`phasesweep.engine.launch_environment._launch_preflight`), or multiple studies
        failed preflight for mixed expected reasons not covered by a more specific common
        exception type.
    :raises RuntimeError: Multiple studies failed and at least one error is an
        unexpected implementation failure that must retain traceback reporting.
    """
    report = cleanup_report or _PreflightCleanupReport()
    if after_run:
        try:
            fresh = claim_ledger(validate_ledger(ledger.experiment), from_phase=from_phase)
        except Exception as exc:
            # A discovery failure aborts before the attempt registry is inspected, so cleanup
            # cannot be reported as confirmed.
            report.mark_uncertain(exc)
            raise
        if ledger.memory_storage is not None:
            names = [phase.name for phase in ledger.experiment.phases]
            found = read_every_phase_study(ledger, names)
            fresh = replace(
                fresh,
                studies={name: tuple(studies) for name, studies in found.items() if studies},
                memory_storage=ledger.memory_storage,
            )
        ledger = fresh
    experiment = ledger.experiment
    loaded = ledger.studies
    errors: list[Exception] = []
    recovery = RecoveryPass(experiment, confirm=True, report=report)
    # The registry scan runs FIRST and is independent of the declared phase list, so attempts
    # of renamed or removed phases are recovered before any current-config validation or
    # launch. Claiming ``ledger`` proved the config's journal is the one this tree is bound
    # to, which is where the scan settles them.
    try:
        recovery.registry()
    except Exception as exc:
        errors.append(exc)

    def settle(phase: Phase, study: optuna.Study) -> bool:
        """Settle a study's interrupted work and collect a refusal for later reporting.

        :param Phase phase: Configured phase whose attempts are being settled.
        :param optuna.Study study: Existing study containing those attempts.
        :return bool: Whether settlement returned without an exception, permitting later checks.
        """
        try:
            recovery.settle(phase.name, study)
        except Exception as exc:
            errors.append(exc)
            return False
        return True

    studies = _checked_studies(experiment, loaded, errors, settle=settle)
    recovery.refresh_trials_csv(loaded)
    # An unreadable tracker leaves finished training pending. Until it answers, neither the
    # effective target nor the need for a trainer is known, and the run reports pending evidence.
    if not report.unreadable_evidence:
        errors.extend(_study_refusals(experiment, studies, from_phase=from_phase))
    _raise_collected_errors(errors)
    return studies


def check_recorded_studies(
    experiment: Experiment,
    recorded: Mapping[str, Sequence[optuna.Study]],
    *,
    from_phase: str | None,
    winners: Mapping[str, Winner],
    unresolved: Collection[str],
    pool: TrainingPool,
) -> None:
    """Refuse what the recorded studies already rule out, before anything recovers them.

    :param Experiment experiment: The requested run.
    :param Mapping[str, Sequence[optuna.Study]] recorded: Every existing study by phase name, which can hold RUNNING trials.
    :param str | None from_phase: Optional first phase the run executes.
    :param Mapping[str, Winner] winners: The parents' winners, or stand-ins for them.
    :param Collection[str] unresolved: Phases whose study depends on a value yet to be selected.
    :param TrainingPool pool: What the experiment trained, with the results that recovery adds.
    :raises Exception: The refusals :func:`_preflight_existing_studies` raises for them.
    """
    errors: list[Exception] = []
    studies = _checked_studies(experiment, recorded, errors)
    errors.extend(
        _reached_study_refusals(
            experiment,
            studies,
            pool=pool,
            from_phase=from_phase,
            winners=winners,
            unresolved=unresolved,
        )
    )
    _raise_collected_errors(errors)


def _study_refusals(
    experiment: Experiment,
    studies: Mapping[str, Sequence[optuna.Study]],
    *,
    from_phase: str | None,
) -> list[Exception]:
    """Collect what refuses the reached studies, given what the whole experiment trained.

    :param Experiment experiment: Current experiment config.
    :param Mapping[str, Sequence[optuna.Study]] studies: The checked studies of each phase.
    :param str | None from_phase: Optional first phase the run executes.
    :return list[Exception]: The refusals in phase order.
    """
    recorded = next((study for found in studies.values() for study in found), None)
    if recorded is None:
        return []
    pool = training_pool(experiment, experiment_studies_for(recorded))
    return _reached_study_refusals(experiment, studies, pool=pool, from_phase=from_phase)


def _checked_studies(
    experiment: Experiment,
    loaded: Mapping[str, Sequence[optuna.Study]],
    errors: list[Exception],
    *,
    settle: Callable[[Phase, optuna.Study], bool] | None = None,
) -> dict[str, tuple[optuna.Study, ...]]:
    """Check the direction and schema of every existing study, in phase order.

    :param Experiment experiment: Current experiment config.
    :param Mapping[str, Sequence[optuna.Study]] loaded: Every existing study of each phase.
    :param list[Exception] errors: Receives each refusal, in study order.
    :param Callable[[Phase, optuna.Study], bool] | None settle: Runs first on each study and
        returns False, after recording its own refusal, to skip the checks, defaults to None.
    :return dict[str, tuple[optuna.Study, ...]]: The studies that passed, by phase name.
    """
    checked: dict[str, tuple[optuna.Study, ...]] = {}
    for phase in experiment.phases:
        for study in loaded.get(phase.name, ()):
            if settle is not None and not settle(phase, study):
                continue
            try:
                _validate_known_study_direction(experiment, phase, study)
                _validate_study_schema(study)
            except Exception as exc:
                errors.append(exc)
            else:
                checked[phase.name] = (*checked.get(phase.name, ()), study)
    return checked


def _raise_collected_errors(errors: Sequence[Exception]) -> None:
    """Raise one refusal, or an aggregate preserving the collected studies and remedies.

    :param Sequence[Exception] errors: Refusals collected across the studies, in
        phase order; nothing is raised when it is empty.
    :raises StudySchemaMismatchError: Every collected refusal is one, or the only one.
    :raises StudyFingerprintMismatchError: Every collected refusal is one.
    :raises StudyStorageUnavailableError: Every collected refusal is one.
    :raises TrialTargetRefusedError: Every collected refusal is one.
    :raises LaunchEnvironmentError: Every collected refusal is one.
    :raises ForeignPidNamespaceError: At least one collected refusal is one.
    :raises UnsafeProcessCleanupError: Every collected refusal is one.
    :raises ProcessCleanupUncertainError: At least one collected refusal is one.
    :raises PhaseSweepError: The collected refusals are expected but of mixed kinds.
    :raises RuntimeError: At least one collected error is an unexpected
        implementation failure that must retain traceback reporting.
    """
    if not errors:
        return
    first = errors[0]
    # An experiment-wide refusal comes once per study; one copy says it all, with its fix line.
    if all(type(error) is type(first) and str(error) == str(first) for error in errors):
        raise first
    message = "\n".join(dict.fromkeys(str(error) for error in errors))
    # No single error speaks for an aggregate, whatever its types: it
    # routes to a remediation only when every collected error names the
    # same one, and otherwise to reading the refusals it lists. An error that
    # names no action of its own counts as reading them.
    remediations = {
        error.action if isinstance(error, PhaseSweepError) else OperatorAction.INSPECT_LOGS
        for error in errors
    }
    shared = remediations.pop() if len(remediations) == 1 else OperatorAction.INSPECT_LOGS
    # A step is right for the aggregate only when every refusal gives it.
    steps = {error.remediation if isinstance(error, PhaseSweepError) else None for error in errors}
    remediation = steps.pop() if len(steps) == 1 else None
    # Another namespace's processes can be proven gone only from a shell outside it, whatever
    # else was collected, so one such refusal keeps the aggregate's class and its outside-sandbox
    # step. Its FIX_CONFIG means the shell recovery runs from, while another refusal's means the
    # config, so beside another kind no single step speaks for both and the log lists each.
    foreign = next((error for error in errors if isinstance(error, ForeignPidNamespaceError)), None)
    if foreign is not None:
        if not all(isinstance(error, ForeignPidNamespaceError) for error in errors):
            shared = OperatorAction.INSPECT_LOGS
        raise ForeignPidNamespaceError(message, action=shared, remediation=remediation) from foreign
    # A shared subclass keeps its routing.
    for error_type in (
        StudySchemaMismatchError,
        StudyFingerprintMismatchError,
        StudyStorageUnavailableError,
        TrialTargetRefusedError,
        LaunchEnvironmentError,
        UnsafeProcessCleanupError,
    ):
        if all(isinstance(error, error_type) for error in errors):
            raise error_type(message, action=shared, remediation=remediation) from first
    cleanup_error = next(
        (error for error in errors if isinstance(error, ProcessCleanupUncertainError)),
        None,
    )
    if cleanup_error is not None:
        raise ProcessCleanupUncertainError(
            message, action=shared, remediation=remediation
        ) from cleanup_error
    unexpected = next(
        (error for error in errors if not isinstance(error, PhaseSweepError)),
        None,
    )
    if unexpected is not None:
        raise RuntimeError(message) from unexpected
    raise PhaseSweepError(message, action=shared, remediation=remediation) from first
