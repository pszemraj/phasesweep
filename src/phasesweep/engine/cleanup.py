"""Stale-trial and uncertain-cleanup recovery."""

from __future__ import annotations

import contextlib
import math
import time
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from types import MappingProxyType
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    distinct_trials,
    draws_adaptively,
    draws_known_points,
    draws_whole_groups,
    draws_whole_space,
)
from phasesweep.engine.artifacts import _refresh_recovered_trials_csv
from phasesweep.engine.attempts import (
    _attempt_subject,
    _AttemptRecord,
    _cleanup_recovered_trial_numbers,
    _cleanup_uncertain_trials,
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _producing_phase,
    _record_cleanup_recovery,
    _record_unfinished_trial_outcome,
    _resolve_attempt,
    _retire_active_attempt,
    _settle_stale_attempt,
    _stale_trial_settlement,
    _tracking_cleanup_receipts,
    _trial_attempt,
)
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.engine.fingerprints import _identity_payload
from phasesweep.engine.launch_environment import same_cohort
from phasesweep.engine.ledger import copy_studies_for_recovery
from phasesweep.engine.lineage import StudyLineage
from phasesweep.engine.optuna import DrawHistory, _study_phase, study_named
from phasesweep.engine.paths import _experiment_dir, _trial_dir_for
from phasesweep.engine.progress import _configuration_tail, trial_name
from phasesweep.engine.reread import finish_assumed, needs_results, reusable_studies
from phasesweep.engine.selection import effective_budget
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    TRIAL_DIR_ATTR,
    _recorded_identity,
    _unique_trial_outcomes,
)
from phasesweep.engine.taking import lend
from phasesweep.engine.trainings import (
    ParentLayer,
    TrainingPool,
    redrawn_params,
    trained_input,
    training_pool,
)
from phasesweep.errors import (
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    as_sentence,
)
from phasesweep.run_report import progress_line
from phasesweep.run_report import report as run_report
from phasesweep.runtime.json import JsonObject, json_object
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    StaleProcessDecision,
    StaleProcessIdentity,
    _stale_guardian_state,
    _stop_stale_guardian,
    read_stale_process_identity,
    stale_trial_process_decision,
)
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from phasesweep.runtime.supervisor import TIMEOUT_CANCEL_SIGNAL
from phasesweep.runtime.terminal import plural

_RUNNING = optuna.trial.TrialState.RUNNING


def unread_result_refusal(phase_name: str, unable: str, *, active: bool) -> PhaseSweepError:
    """Refuse a read-only plan over a finished trainer whose result no run has read yet.

    :param str phase_name: Phase holding the trial.
    :param str unable: What the command cannot do without that result.
    :param bool active: Whether another operation holds the experiment's lock and must finish
        before the result can be checked again.
    :return PhaseSweepError: The refusal.
    """
    return PhaseSweepError(
        f"Phase {phase_name!r} has a finished trial whose result no run has read yet, so {unable}.",
        action=OperatorAction.RETRY if active else OperatorAction.RUN_RECOVER_RUN,
        remediation=(
            "Wait for the operation holding the experiment lock to finish, then retry."
            if active
            else "Run the same configuration with `phasesweep run` to read the result, then retry."
        ),
    )


class LeftTrials(NamedTuple):
    """The trials recorded RUNNING that no active run owns."""

    running: int
    #: How many of them the config still has a trial for; the next run stops the others' trainers.
    wanted: int
    #: How many of those have a trainer that runs on, whose result needs no launch, by the phase that waits for it.
    surviving: Mapping[str, int] = MappingProxyType({})
    #: How many still have running trainer processes after their guardian exited.
    unsupervised: int = 0


def left_trials(
    captured: TrainingPool,
    phase_name: str,
    layers: Mapping[str, ParentLayer],
    *,
    reached: Collection[str] | None = None,
) -> LeftTrials:
    """Count the RUNNING trials of one phase name's studies, and those the next run waits for or reads.

    :param TrainingPool captured: The ledger before recovery, including removed phases.
    :param str phase_name: The name, in the config or not.
    :param Mapping[str, ParentLayer] layers: What each phase inherits before the run launches anything.
    :param Collection[str] | None reached: Phase names that can take a result, including all by default.
    :return LeftTrials: The counts over all of them.
    """
    running = wanted = unsupervised = 0
    surviving: Counter[str] = Counter()
    experiment = captured.lineage.experiment
    root = _experiment_dir(experiment)
    for study in captured.lineage.by_phase.get(phase_name, ()):
        trials = study.get_trials(deepcopy=False, states=(_RUNNING,))
        if not trials:
            continue
        running += len(trials)
        actions = {
            trial.number: decision.action
            for trial, _, _, decision in _left_processes(experiment, phase_name, trials)
        }
        unsupervised += sum(action == "terminate" for action in actions.values())
        held = len(trials)
        # A damaged study has a refusal of its own.
        with contextlib.suppress(PhaseSweepError):
            held = 0
            for each in _awaited(captured, study, layers, reached=reached):
                held += min(len(each.training), each.slots) + len(each.ended)
                supervised = sum(actions.get(row.number) == "guardian" for row in each.training)
                surviving[each.phase.name] += min(supervised, each.slots)
                trials = [trial for trial in trials if trial not in (*each.training, *each.ended)]
            if not continuing_phases(captured.lineage, study, layers):
                # The run reads what a trainer of a dropped phase finished, for whichever phase takes it.
                states = [_stale_trial_settlement(trial, None, root).state for trial in trials]
                held += states.count("EVIDENCE_PENDING")
        wanted += held
    return LeftTrials(running, wanted, surviving, unsupervised)


def stale_running_notice(left: LeftTrials) -> str:
    """Say what the next run does with trials recorded RUNNING that no active run owns.

    A count from the ledger does not show whether the trainers still run, so a plan that counts
    these trials as reruns can be too high.

    :param LeftTrials left: The trials.
    :return str: The recovery notice.
    """
    one = left.running == 1
    recorded = f"{plural(left.running, 'trial')} {'is' if one else 'are'} recorded RUNNING"
    if left.unsupervised:
        if one:
            return f"{recorded}. Its trainer lost its supervisor, so the next run stops it."
        groups = plural(left.unsupervised, "trainer process group")
        lost = (
            "has lost its supervisor" if left.unsupervised == 1 else "have lost their supervisors"
        )
        return (
            f"{recorded}. {groups} {lost}. The next run stops "
            f"{'it' if left.unsupervised == 1 else 'them'} and waits only for supervised trainers "
            "whose results it can use."
        )
    if not left.wanted:
        result, trainer = (
            ("its result", "its trainer") if one else ("their results", "their trainers")
        )
        return (
            f"{recorded}, but the config cannot use {result}; the next run stops "
            f"{trainer} if still running."
        )
    if left.wanted < left.running:
        return (
            f"{recorded}, but the config can use only {left.wanted} of their results; the next "
            "run waits for as many trainers if still running and stops the others."
        )
    trainer, its = ("trainer", "its") if one else ("trainers", "their")
    return (
        f"{recorded}; the next run waits "
        f"for {its} {trainer} if still running and reruns "
        f"{'it only if it' if one else 'only those that'} left no result."
    )


class RecoveryProjection(NamedTuple):
    """One phase's in-memory studies after predictable recovery, and its unsettled counts."""

    studies: Sequence[optuna.Study]
    running: int
    #: How many of the running trials finished with a result no run has read.
    evidence_pending: int


def project_stale_trials(
    experiment: Experiment,
    phase_name: str,
    studies: Sequence[optuna.Study],
    *,
    awaited: Collection[tuple[str, int]] = (),
) -> RecoveryProjection:
    """Settle stale rows in an in-memory copy of a phase's sibling studies before planning, a result that no run has read as one inside the bounds.

    :param Experiment experiment: Current configuration supplying the artifact root.
    :param str phase_name: Phase whose studies a launch recovers.
    :param Sequence[optuna.Study] studies: Captured sibling studies, oldest first.
    :param Collection[tuple[str, int]] awaited: Study name and number of each trial whose trainer runs on and is assumed to measure too, defaults to none.
    :return RecoveryProjection: Studies with their settled rows, or the original capture when
        no settlement is needed.
    """
    running = sum(len(study.get_trials(deepcopy=False, states=(_RUNNING,))) for study in studies)
    if not running:
        return RecoveryProjection(studies, running, 0)

    phase = next((each for each in experiment.phases if each.name == phase_name), None)
    projected = copy_studies_for_recovery(studies)
    stale = []
    for mirror in projected:
        outcomes = _unique_trial_outcomes(mirror.study_name, mirror.get_trials(deepcopy=False))
        for trial in mirror.get_trials(deepcopy=False, states=(_RUNNING,)):
            outcome = outcomes.get(trial.number)
            settlement = _stale_trial_settlement(trial, outcome, _experiment_dir(experiment))
            stale.append((mirror, trial, outcome, settlement))
    pending = 0
    for mirror, trial, outcome, settlement in stale:
        unread = settlement.state == "EVIDENCE_PENDING"
        pending += unread
        if unread or (mirror.study_name, trial.number) in awaited:
            finish_assumed(experiment, phase, mirror, trial)
            continue
        if outcome is None:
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
    return RecoveryProjection(projected, running, pending)


def project_left_trials(
    captured: TrainingPool,
    running: Collection[str],
    layers: Mapping[str, ParentLayer],
    *,
    reached: Collection[str] | None = None,
) -> TrainingPool:
    """Assume every trainer the next run waits for measures inside the bounds.

    A child's selection can change which phase claims a trainer. Start each projection from the recorded trials and replace only groups with unfinished work. Every phase can still lend results.

    :param TrainingPool captured: The ledger before recovery, including removed phases.
    :param Collection[str] running: Phase names with RUNNING trials in that capture.
    :param Mapping[str, ParentLayer] layers: Parent values known so far.
    :param Collection[str] | None reached: Phase names that can take a result, including all by default.
    :return TrainingPool: The projected ledger, or the capture when nothing needs settling.
    """
    if not running:
        return captured
    experiment = captured.lineage.experiment
    studies: dict[str, Sequence[optuna.Study]] = dict(captured.lineage.by_phase)
    for name in running:
        found = studies[name]
        awaited: set[tuple[str, int]] = set()
        # Leave a damaged group as recorded. Recovery reports its own refusal.
        with contextlib.suppress(ValueError, PhaseSweepError):
            for study in found:
                for each in _awaited(captured, study, layers, reached=reached):
                    live = _live(experiment, name, each.training)[: each.slots]
                    awaited.update((study.study_name, trial.number) for trial, *_ in live)
            studies[name] = project_stale_trials(experiment, name, found, awaited=awaited).studies
    return training_pool(experiment, [study for group in studies.values() for study in group])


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
            f"Trials of phase {phase_name!r} could not be read: {as_sentence(exc)}",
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
            launched=launched,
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


def await_left_trainers(
    captured: TrainingPool,
    layers: Mapping[str, ParentLayer],
    cleanup_report: _PreflightCleanupReport,
    *,
    run_deadline: float | None,
    reached: Collection[str] | None = None,
) -> None:
    """Wait for the trainers a killed run left running, so that recovery reads their results.

    This only delays recovery, which settles their trials. Nothing has applied the per-trial
    timeout since the kill, so the wait applies it, and the run's deadline.

    :param TrainingPool captured: The ledger before recovery, including removed phases.
    :param Mapping[str, ParentLayer] layers: What each phase inherits before the run launches anything.
    :param _PreflightCleanupReport cleanup_report: The run's cleanup evidence.
    :param float | None run_deadline: Deadline of the whole run, if configured.
    :param Collection[str] | None reached: Phase names that can take a result, including all by default.
    :raises PhaseSweepShutdown: A shutdown signal ended the wait, and the trainers were stopped.
    """
    experiment = captured.lineage.experiment
    deadline = math.inf if run_deadline is None else run_deadline
    waiting: list[tuple[float, StaleProcessIdentity]] = []
    try:
        for ran_as, siblings in captured.lineage.by_phase.items():
            for study in siblings:
                unclaimed = {
                    row.number: row for row in study.get_trials(deepcopy=False, states=(_RUNNING,))
                }
                for each in _awaited(captured, study, layers, reached=reached):
                    phase = each.phase
                    for row in (*each.training, *each.ended):
                        unclaimed.pop(row.number)
                    left = _live(experiment, ran_as, each.training)
                    for trial, attempt, identity, age in left[: each.slots]:
                        producer = each.producer or _producing_phase(attempt, experiment)[0]
                        timeout = producer.timeout_seconds_per_trial
                        limit = math.inf if timeout is None else time.monotonic() + timeout - age
                        waiting.append((limit, identity))
                        facts = _configuration_tail(phase, trial.params)
                        note = "left by an earlier run; waiting for its result; Ctrl-C stops it"
                        head = [trial_name(phase, ran_as, trial.number), "RUNNING"]
                        run_report.info(progress_line(experiment, phase, head, [*facts, note]))
                # Every eligible borrower has had a chance to claim these trainers.
                # Stop dropped inputs and surplus draws before waiting for useful work.
                for _, attempt, _, _ in _live(experiment, ran_as, list(unclaimed.values())):
                    _resolve_attempt(attempt, confirm=True)
        for limit, identity in sorted(waiting, key=itemgetter(0)):
            while _stale_guardian_state(identity) != "gone" and time.monotonic() < deadline:
                if time.monotonic() >= limit:
                    # The signal of a live run's timeout, so that recovery records one.
                    _stop_stale_guardian(identity, TIMEOUT_CANCEL_SIGNAL)
                    break
                time.sleep(0.1)
    except PhaseSweepShutdown:
        # The run has claimed no generation yet, so no pass follows it to stop them.
        with contextlib.suppress(Exception):
            RecoveryPass(experiment, confirm=True, report=cleanup_report).registry()
        raise


class _Awaited(NamedTuple):
    """The RUNNING trials of one study whose results one phase can use."""

    phase: Phase
    #: Those whose trainers are not known to have ended by themselves.
    training: list[optuna.trial.FrozenTrial]
    #: Those whose trainers did.
    ended: list[optuna.trial.FrozenTrial]
    #: For how many of ``training`` the phase has a trial left.
    slots: int
    #: Phase whose timeout governs the trainer, or None to use the removed phase's saved config.
    producer: Phase | None = None


def continuing_phases(
    lineage: StudyLineage,
    study: optuna.Study,
    layers: Mapping[str, ParentLayer],
) -> list[Phase]:
    """Find the phases that go on from a study: those that ran it under another name, then the one of its name, unless another phase had that name then.

    :param StudyLineage lineage: Study ownership before any settlement.
    :param optuna.Study study: The study.
    :param Mapping[str, ParentLayer] layers: What the phases inherit; one left out goes on from none.
    :return list[Phase]: The phases.
    """
    experiment = lineage.experiment
    place = lineage.ran.get(study.study_name)
    found = [
        phase
        for phase in experiment.phases
        if phase.name in layers
        and place is not None
        and place[1] != phase.name
        and place in lineage.configs[-1][phase.name].line
    ]
    named = _study_phase(study.study_name)
    return found + [
        phase
        for phase in experiment.phases
        if phase.name in layers
        and named == (experiment.experiment, phase.name)
        and study.study_name not in lineage.others
    ]


def _awaited(
    captured: TrainingPool,
    study: optuna.Study,
    layers: Mapping[str, ParentLayer],
    *,
    reached: Collection[str] | None = None,
) -> Iterator[_Awaited]:
    """Find the RUNNING trials of one study that the next run waits for if their trainers still run.

    Continuing phases claim the trainers they still have room for. Other searches that draw the same inputs can use the rest, including those beyond a lowered target.

    :param TrainingPool captured: The ledger before recovery, including removed phases.
    :param optuna.Study study: Study whose RUNNING trials are inspected.
    :param Mapping[str, ParentLayer] layers: What the phases inherit before the run launches anything; one left out waits for nothing.
    :param Collection[str] | None reached: Phase names that can take a result, including all by default.
    :return Iterator[_Awaited]: What each such phase waits for or reads.
    """
    trials = study.get_trials(deepcopy=False, states=(_RUNNING,))
    if not trials:
        return
    lineage = captured.lineage
    experiment = lineage.experiment
    root = _experiment_dir(experiment)
    continuing = continuing_phases(lineage, study, layers)
    place = lineage.ran.get(study.study_name)
    if not continuing and (
        place is None or any(place in past.line for past in lineage.configs[-1].values())
    ):
        return
    # Try every eligible consumer before stopping a live trainer that exceeds a target.
    consumers = [(phase, False) for phase in continuing]
    consumers.extend(
        (phase, True)
        for phase in experiment.phases
        if phase not in continuing
        and phase.name in layers
        and (reached is None or phase.name in reached)
        and draws_known_points(phase)
    )
    for phase, borrowed in consumers:
        if not trials:
            break
        for inherited, group in _selections(study, layers[phase.name], trials):
            drawn, remaining = _drawn_running(
                captured, phase, study, inherited, group, borrowed=borrowed
            )
            training: list[optuna.trial.FrozenTrial] = []
            ended: list[optuna.trial.FrozenTrial] = []
            for trial in drawn:
                # Recovery words the refusal of a record that cannot be used.
                with contextlib.suppress(ValueError, ProcessCleanupUncertainError):
                    state = _stale_trial_settlement(trial, None, root).state
                    (training if state == "INTERRUPTED" else ended).append(trial)
            slots = max(0, remaining - len(ended))
            if len(training) > slots:
                named = _study_phase(study.study_name)
                assert named is not None
                overflow = {row.number for row, *_ in _live(experiment, named[1], training)[slots:]}
                training = [trial for trial in training if trial.number not in overflow]
            claimed = {trial.number for trial in (*training, *ended)}
            trials = [trial for trial in trials if trial.number not in claimed]
            producer = next(iter(continuing), None) if borrowed else phase
            yield _Awaited(phase, training, ended, slots, producer)


def _selections(
    study: optuna.Study, layer: ParentLayer, trials: list[optuna.trial.FrozenTrial]
) -> Iterator[tuple[JsonObject, list[optuna.trial.FrozenTrial]]]:
    """Group survivors by the parent selection that could use them.

    The producer may have searched or fixed a key the consumer inherits. Its
    trainer input records the value even when it inherited nothing.

    :param optuna.Study study: Study that holds the running trials.
    :param ParentLayer layer: Parent values the receiving phase uses, with open selections marked.
    :param list[optuna.trial.FrozenTrial] trials: The surviving trials.
    :return Iterator: Each possible selection and the trials it leaves eligible.
    """
    if not layer.marks or (record := _recorded_identity(study)) is None:
        yield layer.values, trials
        return
    groups: dict[str, tuple[JsonObject, list[optuna.trial.FrozenTrial]]] = {}
    for trial in trials:
        trained = trained_input(record["payload"], json_object(trial.params))
        if trained is not None and (selection := layer.selection(trained)) is not None:
            groups.setdefault(configuration_id(selection), (selection, []))[1].append(trial)
    yield from groups.values()


def _drawn_running(
    pool: TrainingPool,
    phase: Phase,
    study: optuna.Study,
    inherited: JsonObject,
    trials: list[optuna.trial.FrozenTrial],
    *,
    borrowed: bool,
) -> tuple[list[optuna.trial.FrozenTrial], int]:
    """Select the RUNNING trials whose input a phase draws, and count the trials it has left for them.

    :param TrainingPool pool: The attempts and ownership before recovery.
    :param Phase phase: Phase that goes on from ``study``.
    :param optuna.Study study: Study that holds the trials.
    :param JsonObject inherited: The parent selection under which these trials could be used.
    :param list[optuna.trial.FrozenTrial] trials: The trials.
    :param bool borrowed: Whether the phase uses this study like any other phase's.
    :return tuple[list[optuna.trial.FrozenTrial], int]: The trials, and how many the phase has left.
    """
    if _recorded_identity(study) is None:
        return trials, len(trials)
    continuous = distinct_trials(phase) is None
    lineage = pool.lineage
    experiment = lineage.experiment
    siblings = lineage.own(phase)
    name = lineage.phase_study_name(phase, inherited)
    addressed = study_named(siblings, name)
    draws = DrawHistory(() if addressed is None else addressed.get_trials(deepcopy=False))
    project_draws = (borrowed or draws_whole_groups(phase)) and (
        addressed is None or needs_results(addressed, experiment, phase, draws)
    )
    if study.study_name != name:
        # Another study takes a trial by the input it trained, running or finished.
        payload = _identity_payload(experiment, phase, inherited)
        drawn = redrawn_params(experiment, study, payload, phase, trials=trials)
        trials = [trial for trial in trials if trial.number in drawn]
        if borrowed and addressed is not None:
            # A free slot at another input cannot take a second score at this one.
            measured = {
                configuration_id(row.params)
                for row in draws.finished
                if row.state == optuna.trial.TrialState.COMPLETE
            }
            trials = [
                trial for trial in trials if configuration_id(drawn[trial.number]) not in measured
            ]
    remaining = (
        phase.n_trials
        if addressed is None
        else effective_budget(addressed, experiment, phase, draws=draws, for_launch=True).remaining
    )
    if trials and (remaining or project_draws) and study.study_name != name:
        from phasesweep.engine.adoption_plan import plan_adoption

        others, environment = reusable_studies(experiment, phase, inherited, addressed, siblings)
        if borrowed and environment is not None:
            # A phase may replay its own result from a different shell, but
            # another phase can only borrow a result it could take after exit.
            trials = [trial for trial in trials if same_cohort(environment, trial)]
            if not trials:
                return [], 0
        if project_draws:
            # A borrowed score can fill a failed draw even at a full target.
            # A surviving repeat must fit a group the edited phase can finish.
            named = _study_phase(study.study_name)
            assert named is not None
            live = _live(experiment, named[1], trials)
            (projected,) = project_stale_trials(
                experiment,
                named[1],
                [study],
                awaited={(study.study_name, row.number) for row, *_ in live},
            ).studies
            pool = training_pool(
                experiment,
                [
                    projected if other.study_name == study.study_name else other
                    for other in lineage.studies
                ],
            )
            others = [
                projected if other.study_name == study.study_name else other for other in others
            ]
        lending = lend(experiment, phase, inherited, pool, environment)
        plan = plan_adoption(
            experiment, phase, inherited, addressed, others, study_name=name, lending=lending
        )
        if project_draws:
            if plan is None:
                return [], 0
            rows = (*plan.complete.get_trials(deepcopy=False), *plan.later)
            taken = {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in rows}
            placed = [trial for trial in trials if trial.user_attrs.get(ATTEMPT_ID_ATTR) in taken]
            # A re-read or an adaptive draw can change which finite slots are free.
            # A continuous range needs an exact projected match.
            if not continuous and (
                plan.unread or (not draws_whole_space(phase) and draws_adaptively(phase))
            ):
                return trials, max(remaining, len(placed))
            return placed, len(placed)
        if plan is not None:
            remaining = sum(plan.most_launches)
    return trials, remaining


def work_is_left(experiment: Experiment, studies: Mapping[str, Sequence[optuna.Study]]) -> bool:
    """Say whether a killed run left a trainer that still runs or a result that no run has read, in any study of the ledger.

    :param Experiment experiment: Experiment supplying the artifact root.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every existing study of each phase.
    :return bool: Whether it did.
    """
    root = _experiment_dir(experiment)
    for name, study in ((name, study) for name, found in studies.items() for study in found):
        for trial in study.get_trials(deepcopy=False, states=(_RUNNING,)):
            # Recovery words the refusal of a record that cannot be used.
            with contextlib.suppress(ProcessCleanupUncertainError):
                # The guardian outlives a trainer that ended by itself for a moment.
                state = _stale_trial_settlement(trial, None, root).state
                if state == "EVIDENCE_PENDING" or (
                    state == "INTERRUPTED" and _live(experiment, name, [trial])
                ):
                    return True
    return False


def _live(
    experiment: Experiment, phase_name: str, trials: Sequence[optuna.trial.FrozenTrial]
) -> list[tuple[optuna.trial.FrozenTrial, _AttemptRecord, StaleProcessIdentity, float]]:
    """Find the trials whose trainer runs on under a live guardian.

    :param Experiment experiment: Experiment supplying the artifact root.
    :param str phase_name: Phase that owns the trials, in the config or not.
    :param Sequence[optuna.trial.FrozenTrial] trials: RUNNING trials.
    :return list[tuple[optuna.trial.FrozenTrial, _AttemptRecord, StaleProcessIdentity, float]]: Each
        with its attempt, its processes and the seconds since its trainer's launch.
    """
    left = []
    for trial, record, identity, decision in _left_processes(experiment, phase_name, trials):
        if decision.action == "guardian":
            # The identity is written once, just before the trainer starts.
            launched = (record.attempt_dir / PROCESS_IDENTITY_FILE).stat().st_mtime
            left.append((trial, record, identity, time.time() - launched))
    return left


def _left_processes(
    experiment: Experiment, phase_name: str, trials: Sequence[optuna.trial.FrozenTrial]
) -> Iterator[
    tuple[optuna.trial.FrozenTrial, _AttemptRecord, StaleProcessIdentity, StaleProcessDecision]
]:
    """Inspect the process identities of stale trials without signalling or writing.

    :param Experiment experiment: Experiment supplying the artifact root.
    :param str phase_name: Phase that owns the trials, in the config or not.
    :param Sequence[optuna.trial.FrozenTrial] trials: RUNNING trials.
    :return Iterator: Each readable trial attempt, its process identity and cleanup decision.
    """
    root = _experiment_dir(experiment)
    for trial in trials:
        # Recovery words the refusal of a record that cannot be used.
        with contextlib.suppress(ValueError, ProcessCleanupUncertainError):
            record = _trial_attempt(trial, phase_name, root)
            identity = read_stale_process_identity(
                record.attempt_dir, expected_attempt_id=record.attempt_id
            )
            decision = stale_trial_process_decision(identity, subject=_attempt_subject(record))
            yield trial, record, identity, decision
