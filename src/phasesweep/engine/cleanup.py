"""Stale-trial and uncertain-cleanup recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment
from phasesweep.engine.artifacts import _refresh_recovered_trials_csv
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _cleanup_recovered_trial_numbers,
    _cleanup_uncertain_trials,
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _record_cleanup_recovery,
    _record_stale_trial_outcome,
    _record_trial_environment,
    _record_unfinished_trial_outcome,
    _retire_active_attempt,
    _settle_stale_attempt,
    _stale_trial_settlement,
    _tracking_cleanup_receipts,
    _trial_attempt,
)
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.engine.ledger import copy_studies_for_recovery, producer_studies_for
from phasesweep.engine.paths import _experiment_dir, _trial_dir_for
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_outcome_payload,
    _unique_trial_outcomes,
)
from phasesweep.errors import OperatorAction, PhaseSweepError, ProcessCleanupUncertainError

_RUNNING = optuna.trial.TrialState.RUNNING


def unread_result_refusal(phase_name: str, *, command: str, unable: str) -> PhaseSweepError:
    """Refuse a read-only plan while the active operation has yet to read a finished trainer's result.

    The operation in progress records it, so the step is to rerun the same command, not to
    start the run that would recover it.

    :param str phase_name: Phase holding the trial.
    :param str command: The refused command as the step names it, such as ``the dry run``.
    :param str unable: What the command cannot do without that result.
    :return PhaseSweepError: The refusal, whose action retries the command unchanged.
    """
    return PhaseSweepError(
        f"Phase {phase_name!r} has a trial whose training finished and whose result the active "
        f"operation has not read yet, so {command} {unable}.",
        action=OperatorAction.RETRY,
        remediation=(
            f"Run {command} again once the active run has recorded that trial's result, which "
            "`phasesweep status --trials` with the same config shows."
        ),
    )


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

    # A row taken from a parent's winner is verified against the study that trained it, so the
    # copy holds that study too; only the phase's own rows are settled and returned.
    projected = copy_studies_for_recovery(producer_studies_for(studies[0], studies))[: len(studies)]
    evidence_pending = False
    for mirror in projected:
        if mirror.study_name not in running:
            continue
        outcomes = _unique_trial_outcomes(mirror.study_name, mirror.get_trials(deepcopy=False))
        for trial in mirror.get_trials(deepcopy=False, states=(_RUNNING,)):
            outcome = outcomes.get(trial.number)
            settlement = _stale_trial_settlement(trial, outcome, _experiment_dir(experiment))
            _record_trial_environment(mirror, trial)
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
                    record=(
                        _trial_attempt(trial, phase_name, _experiment_dir(experiment))
                        if settlement.failure
                        else None
                    ),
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
) -> None:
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
    for trial in trials:
        terminal = trial.number in uncertain
        if not terminal and trial.state != _RUNNING:
            continue
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        record: _AttemptRecord | None = None
        launched = terminal or TRIAL_DIR_ATTR in trial.user_attrs
        try:
            if launched:
                record = _trial_attempt(trial, phase_name, _experiment_dir(experiment))
            elif isinstance(attempt_id, str) and attempt_id:
                # Launch records the directory before any process can start, so this attempt
                # launched nothing; its registry entry may still name it.
                directory = _trial_dir_for(
                    experiment, phase_name, trial.number, attempt_id=attempt_id
                )
                record = _trial_attempt(trial, phase_name, _experiment_dir(experiment), directory)
        except ProcessCleanupUncertainError:
            if isinstance(attempt_id, str) and attempt_id:
                report.uncertain_attempt_ids.add(attempt_id)
            raise
        if not _settle_stale_attempt(
            study,
            trial,
            record,
            terminal=terminal,
            context=(
                f"{'Finished' if terminal else 'RUNNING'} trial {trial.number} "
                f"in study {study.study_name!r}"
                if launched
                else None
            ),
            evidence_action=OperatorAction.INSPECT_LOGS,
            confirm=confirm,
            experiment=experiment,
            report=report,
        ):
            continue
        if recovered_attempts is not None and record is not None:
            recovered_attempts[record.attempt_id] = record


@dataclass
class RecoveryPass:
    """One recovery pass, for a run's preflight and ``recover-run`` alike: the attempt registry first, then each existing study, then ``trials.csv``.

    :ivar Experiment experiment: Configuration whose registry, artifact root and phases recover.
    :ivar bool confirm: Signal, settle and write; False only inspects.
    :ivar bool retain_recovery_evidence: Keep settled attempts' registry entries until
        :meth:`release`, so the caller can record the pass first, defaults to False.
    :ivar _PreflightCleanupReport report: Cleanup evidence the pass accumulates; an inspecting
        pass collects its preview messages there.
    :ivar dict[str, str] registered: Registered attempts the registry scan inspected, by id, to
        their generations.
    :ivar dict[str, _AttemptRecord] attempts: Attempts the study scans settled or confirmed
        clean, or would when inspecting, by id.
    """

    experiment: Experiment
    confirm: bool
    retain_recovery_evidence: bool = False
    report: _PreflightCleanupReport = field(default_factory=_PreflightCleanupReport)
    registered: dict[str, str] = field(default_factory=dict)
    attempts: dict[str, _AttemptRecord] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Collect an inspecting pass's preview messages instead of logging them."""
        if not self.confirm and self.report.inspection_messages is None:
            self.report.inspection_messages = {}

    def registry(self, *, tracking_only: bool = False, generation_id: str | None = None) -> None:
        """Resolve every registered attempt, whichever phase it names, in the tree's own journal, before any study.

        :param bool tracking_only: Resolve only tracking operations, defaults to False.
        :param str | None generation_id: Resolve only this generation's entries, defaults to all.
        :raises ProcessCleanupUncertainError: A registered attempt could not be proven safe.
        :raises StudyStorageUnavailableError: A settlement could not be recorded.
        """
        try:
            self.registered = _preflight_active_attempts(
                self.experiment,
                self.report,
                confirm=self.confirm,
                retain_recovery_evidence=self.retain_recovery_evidence,
                tracking_only=tracking_only,
                generation_id=generation_id,
            )
        except (ProcessCleanupUncertainError, StudyStorageUnavailableError) as exc:
            self.report.mark_uncertain(exc)
            raise

    def settle(self, phase_name: str, study: optuna.Study) -> None:
        """Settle one study's stale trials and confirm its cleanup-uncertain ones.

        :param str phase_name: Phase that owns ``study``.
        :param optuna.Study study: Study to recover.
        :raises ProcessCleanupUncertainError: A trial's cleanup could not be proven safe.
        :raises StudyStorageUnavailableError: A settlement could not be recorded.
        """
        recovered: dict[str, _AttemptRecord] = {}
        try:
            _recover_study_trials(
                study,
                self.experiment,
                phase_name,
                confirm=self.confirm,
                report=self.report,
                recovered_attempts=recovered,
            )
        except (ProcessCleanupUncertainError, StudyStorageUnavailableError) as exc:
            self.report.mark_uncertain(exc)
            raise
        finally:
            # A later trial's refusal keeps the evidence of the trials already settled.
            self.attempts.update(recovered)
            if self.confirm:
                self.report.recovered_attempt_ids.update(recovered)
                self.report.record_generations(recovered)
                if not self.retain_recovery_evidence:
                    for attempt_id in recovered:
                        _retire_active_attempt(self.experiment, attempt_id)

    def proven_clean(self) -> dict[str, str]:
        """Return the attempts whose cleanup the registry scan confirmed, or every registered one when inspecting, and the tracking operations a receipt left by an earlier pass proves clean.

        :return dict[str, str]: Attempt and operation ids mapped to their generations.
        """
        found = dict(self.report.recovered_attempt_generations if self.confirm else self.registered)
        # A tracking operation owns no trial, so another pass may have retired its registry
        # entry; the receipt that pass left is the same evidence.
        return found | _tracking_cleanup_receipts(self.experiment)

    def release(self) -> None:
        """Retire the registry entries a retaining pass kept, once the caller recorded the pass.

        An entry without its tracking receipt stays: it is still the only proof of that cleanup.
        """
        for attempt_id in self.report.recovered_attempt_ids - self.report.unreceipted_attempt_ids:
            _retire_active_attempt(self.experiment, attempt_id)

    def refresh_trials_csv(self, studies: Mapping[str, Sequence[optuna.Study]]) -> None:
        """Refresh ``trials.csv`` for the configured phases and every study the pass settled.

        :param Mapping[str, Sequence[optuna.Study]] studies: Every recovered study by phase.
        """
        _refresh_recovered_trials_csv(
            studies, self.experiment, settled=self.report.settled_studies.values()
        )

    @staticmethod
    def recovered_locations(
        study: optuna.Study, phase_name: str, generation_id: str, *, causal_attempt_ids: set[str]
    ) -> dict[str, tuple[str, int, str]]:
        """Return a run's cleanup evidence that an earlier, interrupted recovery recorded in a study.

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
