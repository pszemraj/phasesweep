"""Stale-trial and uncertain-cleanup recovery."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import partial
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _cleanup_recovered_trial_numbers,
    _cleanup_uncertain_trials,
    _fail_stale_running_trial,
    _PreflightCleanupReport,
    _record_cleanup_recovery,
    _record_recovery_interruption,
    _record_stale_trial_outcome,
    _record_unfinished_trial_outcome,
    _resolve_attempt,
    _stale_trial_settlement,
    _trial_attempt,
)
from phasesweep.engine.ledger import copy_studies_for_recovery
from phasesweep.engine.paths import _trial_dir_for
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_outcome_payload,
    _unique_trial_outcomes,
)
from phasesweep.engine.study_policy import _trial_environment
from phasesweep.errors import OperatorAction, ProcessCleanupUncertainError

log = logging.getLogger(__name__)
_RUNNING = optuna.trial.TrialState.RUNNING


class RecoveryProjection(NamedTuple):
    """One phase's in-memory studies after predictable recovery, and its unsettled counts."""

    studies: Sequence[optuna.Study]
    running: dict[str, int]
    evidence_pending: bool


def project_stale_trials(
    experiment: Experiment,
    phase_name: str,
    studies: Sequence[optuna.Study],
    *,
    assume_pending_failures: bool = False,
) -> RecoveryProjection:
    """Settle predictable stale rows in an in-memory copy of a phase's sibling studies before planning.

    :param Experiment experiment: Current configuration supplying the artifact root.
    :param str phase_name: Phase whose studies a launch recovers.
    :param Sequence[optuna.Study] studies: Captured sibling studies, oldest first.
    :param bool assume_pending_failures: Whether to count unresolved reads as failures.
    :return RecoveryProjection: Studies with their settled rows, or the original capture when
        no settlement is needed or the launch plan awaits evidence.
    """
    running = {
        study.study_name: count
        for study in studies
        if (count := len(study.get_trials(deepcopy=False, states=(_RUNNING,))))
    }
    if not running:
        return RecoveryProjection(studies, running, False)

    projected = copy_studies_for_recovery(studies)
    evidence_pending = False
    for mirror in projected:
        if mirror.study_name not in running:
            continue
        outcomes = _unique_trial_outcomes(mirror.study_name, mirror.get_trials(deepcopy=False))
        for trial in mirror.get_trials(deepcopy=False, states=(_RUNNING,)):
            outcome = outcomes.get(trial.number)
            settlement = _stale_trial_settlement(trial, outcome)
            environment = _trial_environment(mirror, trial)
            if environment is not None and environment != trial.user_attrs.get(
                TRAINER_ENV_DIGEST_ATTR
            ):
                optuna.Trial(mirror, trial._trial_id).set_user_attr(
                    TRAINER_ENV_DIGEST_ATTR, environment
                )
            if settlement.state == "EVIDENCE_PENDING":
                evidence_pending = True
                if not assume_pending_failures:
                    return RecoveryProjection(studies, running, True)
                if outcome is None:
                    _record_stale_trial_outcome(mirror, trial, "failure")
                else:
                    mirror._storage.set_trial_user_attr(
                        trial._trial_id,
                        TRIAL_OUTCOME_ATTR,
                        _trial_outcome_payload(outcome.sequence, "failure"),
                    )
            elif outcome is None:
                _record_unfinished_trial_outcome(
                    mirror,
                    trial,
                    None,
                    settlement,
                    record=_trial_attempt(trial, phase_name) if settlement.failure else None,
                    experiment=experiment,
                )
            _record_cleanup_recovery(mirror, trial)
            mirror._storage.set_trial_state_values(trial._trial_id, optuna.trial.TrialState.FAIL)
    return RecoveryProjection(projected, running, evidence_pending)


def _recover_study_trials(
    study: optuna.Study,
    experiment: Experiment,
    phase_name: str,
    *,
    confirm: bool,
    report: _PreflightCleanupReport | None = None,
    recovered_attempts: dict[str, _AttemptRecord] | None = None,
) -> tuple[int, int]:
    """Confirm cleanup of a study's cleanup-uncertain terminal trials and settle its stale RUNNING ones.

    :param optuna.Study study: Study being recovered.
    :param Experiment experiment: Recovery invocation supplying the artifact root.
    :param str phase_name: Phase that owns ``study``.
    :param bool confirm: Clean process groups and settle trials; False only validates and counts.
    :param _PreflightCleanupReport | None report: Collector of process actions, preview
        messages, uncertain attempts and recovered results, defaults to a fresh one.
    :param dict[str, _AttemptRecord] | None recovered_attempts: Collector of each attempt whose
        trial became terminal or was confirmed clean, or would be when inspecting.
    :raises ProcessCleanupUncertainError: The study cannot be read, or a trial's directory,
        attempt identity or process cleanup could not be proven safe.
    :raises StudyStorageUnavailableError: Cleanup succeeded but a settlement could not be
        recorded.
    :return tuple[int, int]: Terminal trials confirmed clean and RUNNING trials settled, or
        found when inspecting.
    """
    report = report or _PreflightCleanupReport()
    try:
        trials = study.get_trials(deepcopy=False)
        uncertain = {trial.number for trial in _cleanup_uncertain_trials(study, trials)}
    except Exception as exc:
        raise ProcessCleanupUncertainError(
            f"Could not inspect study {study.study_name!r} for stale trials.",
            action=OperatorAction.RESTORE_LEDGER,
        ) from exc
    confirmed = reaped = 0
    for trial in trials:
        terminal = trial.number in uncertain
        if not terminal and trial.state != _RUNNING:
            continue
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        record: _AttemptRecord | None = None
        try:
            if terminal or TRIAL_DIR_ATTR in trial.user_attrs:
                record = _trial_attempt(trial, phase_name)
                report.process_actions[record] = _resolve_attempt(
                    record,
                    context=(
                        f"{'Finished' if terminal else 'RUNNING'} trial {trial.number} "
                        f"in study {study.study_name!r}"
                    ),
                    evidence_action=OperatorAction.INSPECT_LOGS,
                    lifecycle_settles=not terminal,
                    confirm=confirm,
                    before_terminate=(
                        None if terminal else partial(_record_recovery_interruption, study, trial)
                    ),
                    inspection_messages=report.inspection_messages,
                )
            elif isinstance(attempt_id, str) and attempt_id:
                # Launch records the directory before any process can start, so this attempt
                # launched nothing; its registry entry may still name it.
                directory = _trial_dir_for(
                    experiment, phase_name, trial.number, attempt_id=attempt_id
                )
                record = _trial_attempt(trial, phase_name, directory)
        except ProcessCleanupUncertainError:
            if isinstance(attempt_id, str) and attempt_id:
                report.uncertain_attempt_ids.add(attempt_id)
            raise
        if confirm and terminal:
            _record_cleanup_recovery(study, trial)
        elif confirm:
            environment = _trial_environment(study, trial)
            if environment is not None and environment != trial.user_attrs.get(
                TRAINER_ENV_DIGEST_ATTR
            ):
                optuna.Trial(study, trial._trial_id).set_user_attr(
                    TRAINER_ENV_DIGEST_ATTR, environment
                )
            if not _fail_stale_running_trial(
                study, trial, record=record, experiment=experiment, report=report
            ):
                continue
            log.info(
                "Confirmed process cleanup for RUNNING trial %d in study %s",
                trial.number,
                study.study_name,
            )
        if recovered_attempts is not None and record is not None:
            recovered_attempts[record.attempt_id] = record
        if terminal:
            confirmed += 1
        else:
            reaped += 1
    return confirmed, reaped


def _previously_recovered_attempt_locations(
    study: optuna.Study,
    phase_name: str,
    generation_id: str,
    *,
    causal_attempt_ids: set[str],
) -> dict[str, tuple[str, int, str]]:
    """Return this run's cleanup evidence retained by a prior interrupted recovery.

    :param optuna.Study study: Study whose ledger and trials are inspected.
    :param str phase_name: Configured phase whose study is being inspected.
    :param str generation_id: Generation identity of the run being recovered.
    :param set[str] causal_attempt_ids: Older-generation attempts the run's own terminal
        report named as cleanup-uncertain.
    :return dict[str, tuple[str, int, str]]: Recovered attempt ids bound to this run, mapped
        to phase, trial number, and generation.
    """
    recovered = _cleanup_recovered_trial_numbers(study)
    if not recovered:
        return {}
    attempts: dict[str, tuple[str, int, str]] = {}
    for trial in study.get_trials(deepcopy=False):
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        attempt_generation = trial.user_attrs.get(GENERATION_ID_ATTR)
        if not (
            trial.state.is_finished()
            and trial.number in recovered
            and isinstance(attempt_id, str)
            and attempt_id
            and isinstance(attempt_generation, str)
            and attempt_generation
        ):
            continue
        if attempt_generation == generation_id or attempt_id in causal_attempt_ids:
            attempts[attempt_id] = (phase_name, trial.number, attempt_generation)
    return attempts
