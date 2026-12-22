"""Experiment execution and publication orchestration."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import phasesweep.engine.artifacts as artifact_io
import phasesweep.engine.attempts as attempt_ops
import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.generation as generation_ops
import phasesweep.engine.guards as guard_ops
import phasesweep.engine.ledger as ledger_ops
import phasesweep.engine.locking as locking_ops
import phasesweep.engine.paths as path_ops
import phasesweep.engine.publication as publication_ops
import phasesweep.engine.resume as resume_ops
from phasesweep._metadata import __version__
from phasesweep.config.common import VisibleParamsPolicy, _validate_safe_name
from phasesweep.config.models import (
    Experiment,
    Phase,
    _metric_semantics_payload,
    experiment_warnings,
)
from phasesweep.config.search import sampler_warnings, search_space_warnings, space_contains
from phasesweep.engine.artifact_roots import _artifact_path_mode
from phasesweep.engine.errors import (
    IncompleteJournalRecordError,
    PhaseTimeoutError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
)
from phasesweep.engine.inherited_measurement import measured_inheritance
from phasesweep.engine.optuna import _trial_count_state, study_named, taken_rows
from phasesweep.engine.phase import _run_phase
from phasesweep.engine.preview import (
    PhasePreview,
    RecordedStudies,
    _dry_run_total_line,
    _placeholder_winner,
    _preview_ledger,
    _preview_phase,
    place_held_warnings,
)
from phasesweep.engine.progress import start_warnings_over
from phasesweep.engine.state import (
    GENERATION_ID_ATTR,
    PhaseCounts,
    Winner,
    _finished_trials,
    _interrupted_reruns,
    _recorded_trial_dir,
    _stands_under_winner,
    _unreplaced_attempts,
    _winning_trials,
)
from phasesweep.engine.trial_dirs import producing_attempts, reused_checkpoint_warnings
from phasesweep.errors import (
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    operator_step,
    recover_run_command,
)
from phasesweep.formats import GENERATION_SUMMARY_SCHEMA_VERSION
from phasesweep.plan_report import DryRunOutlook, PhaseOutlook, PlanReport
from phasesweep.run_report import (
    duration_text,
    progress_line,
    report,
    run_totals,
    winner_line,
)
from phasesweep.runtime.console import WarningHold, held_warnings
from phasesweep.runtime.files import lock_dir_override_notice, require_supported_runtime
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    defer_shutdown_signals,
    service_pending_shutdown,
    signal_handler_scope,
)
from phasesweep.runtime.terminal import PhaseWarning
from phasesweep.tracking.records import MLFLOW_GENERATION_ID_MAX_LENGTH

if TYPE_CHECKING:
    from phasesweep.tracking.session import DeliveryTally

log = logging.getLogger("phasesweep.engine.run")


@dataclass(frozen=True)
class TerminalReport:
    """One engine invocation's primary outcome and independent cleanup evidence.

    ``failure_stage`` is ``"execution"`` after the generation is claimed, else ``"preflight"``.
    """

    generation_id: str
    primary_error: BaseException | None
    cleanup_confirmed: bool
    recovered_attempt_ids: frozenset[str]
    uncertain_attempt_ids: frozenset[str]
    recovered_attempt_generations: Mapping[str, str] = field(default_factory=dict)
    cleanup_error: BaseException | None = None
    failure_stage: str | None = None
    winners: Mapping[str, Winner] | None = None
    replayed_generation_id: str | None = None
    published_without_launch: bool = False
    phase_counts: Mapping[str, PhaseCounts] = field(default_factory=dict)


class PublicationHook(Protocol):
    """Sidecar transaction around an experiment publication commit."""

    def prepare(
        self,
        *,
        experiment: Experiment,
        generation_id: str,
        winners: Mapping[str, Winner],
        summary: Mapping[str, object],
    ) -> None:
        """Prepare sidecar state before the publication pointer advances.

        :param Experiment experiment: Experiment configuration being published.
        :param str generation_id: Generation ready to commit.
        :param Mapping[str, Winner] winners: Winners of that generation.
        :param Mapping[str, object] summary: Validated generation summary.
        """
        ...

    def committed(self, *, generation_id: str) -> None:
        """Record that the publication pointer advanced to the prepared generation.

        :param str generation_id: Generation whose pointer commit completed.
        """
        ...


def _trainer_default_warnings(experiment: Experiment) -> Iterator[str]:
    """Warn per grid phase whose only obstacle to taking its parent's winner is a searched key left to the trainer's default.

    The one judge of a take (:func:`phasesweep.engine.inherited_measurement.measured_inheritance`) decides it from the config alone, with stand-in winners and no environment, as a dry run does before the parent runs: it finds a parent whose winner trained the phase's start, and a key no config layer sets leaves no cell to take it with. A grid that leaves out the value of another searched key draws no such cell. Only a grid is named: it draws every cell, so one at the trainer's default is certain to train again, while a random draw lands there by chance and the sentence would mostly be noise.

    :param Experiment experiment: Validated experiment.
    :return Iterator[str]: One sentence per such phase naming every such key.
    """
    stand_ins: dict[str, Winner] = {}
    for phase in experiment.phases:
        inherited = {parent: stand_ins[parent] for parent in phase.inherits}
        stand_ins[phase.name] = _placeholder_winner(phase, inherited)
        if phase.sampler.type != "grid":
            continue
        found = measured_inheritance(experiment, phase, inherited, environment=None)
        if (
            found is None
            or found.cells is not None
            or not all(
                space_contains(phase.search_space[key], value)
                for key, value in found.baselines.items()
            )
        ):
            continue
        unset = found.defaults
        one = len(unset) == 1
        keys = unset[0] if one else f"{', '.join(unset[:-1])} and {unset[-1]}"
        yield (
            f"Phase {phase.name!r}: search_space {keys} {'has' if one else 'have'} no value "
            "in trainer_config or an inherited phase, so a grid cell at the trainer's "
            f"{'default' if one else 'defaults'} trains again what its parent measured; set "
            f"{keys} in trainer_config before the first trial."
        )


def plan_warnings(experiment: Experiment) -> list[str]:
    """List every config warning ``validate``, ``run --dry-run`` and a run's start print, each once.

    Each is judged from the config alone, so ``validate`` reads no ledger and no environment for them.

    :param Experiment experiment: Validated experiment.
    :return list[str]: The experiment-wide warnings, the grid phases a trainer default alone keeps from taking a parent's winner, then each phase's sampler and search-space warnings.
    """
    return [
        *experiment_warnings(experiment),
        *_trainer_default_warnings(experiment),
        *(
            warning
            for phase in experiment.phases
            for warning in (*sampler_warnings(phase), *search_space_warnings(phase))
        ),
    ]


def log_plan_warnings(experiment: Experiment) -> None:
    """Log each plan warning once: to the console and ``run.log`` for a run, into the held plan for ``validate`` and a dry run.

    :param Experiment experiment: Validated experiment.
    """
    for warning in plan_warnings(experiment):
        log.warning("%s", warning)


def run_experiment(
    experiment: Experiment,
    *,
    from_phase: str | None = None,
    dry_run: bool = False,
    terminal_callback: Callable[[TerminalReport], None] | None = None,
    publication_hook: PublicationHook | None = None,
    generation_id: str | None = None,
    config_file: Path | None = None,
    visible_params_at_launch: VisibleParamsPolicy | None = None,
) -> dict[str, Winner]:
    """Run the ordered phases and return their winners.

    :param Experiment experiment: Parsed experiment config.
    :param str | None from_phase: Resume phase, or None to start at the first phase.
    :param bool dry_run: Preview remaining trial counts and one command per phase.
    :param Callable[[TerminalReport], None] | None terminal_callback: Callback on the outcome.
    :param PublicationHook | None publication_hook: Sidecar around the publication commit.
    :param str | None generation_id: Invocation identity, generated if omitted.
    :param Path | None config_file: Sweep config file, left out of each trial's recorded trainer code state.
    :param VisibleParamsPolicy | None visible_params_at_launch: MCP launch policy recorded
        with a claimed generation, or ``None`` for an invocation without one.
    :return dict[str, Winner]: Winners in declaration order; a dry run may return placeholders.
    :raises NoFeasibleTrialError: A phase exhausted its failure limit or has no feasible trial.
    :raises UnsafeProcessCleanupError: A trial's process group may still be alive.
    :raises ProcessCleanupUncertainError: Post-failure cleanup was not confirmed.
    :raises TrackingTargetUnavailableError: Completed training is pending on a silent tracker.
    :raises PhaseSweepShutdown: A shutdown arrived before or during the run or its MLflow mirroring.
    :raises TrialEvidenceMissingError: A candidate's evidence or objective source changed.
    :raises ConfigError: A file occupies a required directory path.
    :raises RunRequestError: The supplied generation id already exists.
    :raises ConcurrentSweepError: Another sweep runs on this machine and the config does not
        set ``allow_concurrent_sweeps``.
    :raises PhaseSweepError: Preflight, storage, publication, or recovery refused the run.
    :raises RuntimeError: An engine invariant failed.
    :raises ValueError: The generation ID is unsafe or too long for MLflow, or the resume
        phase is unknown.
    :raises ResumeWinnerMissingError: A skipped phase has no published winner.
    """
    start_warnings_over()
    # Raise outside validation callbacks that may discard an asynchronous exception.
    with defer_shutdown_signals():
        experiment = Experiment.model_validate(experiment)
    if from_phase is not None and from_phase not in {phase.name for phase in experiment.phases}:
        raise ValueError(f"Unknown --from-phase value {from_phase!r}.")
    if dry_run:
        with held_warnings() as hold:
            log_plan_warnings(experiment)
            return _run_experiment_inner(
                experiment, from_phase=from_phase, ledger=None, generation=None, hold=hold
            )
    # The fresh-tree checks below read the binding before the lock, so the lock's refusal of an
    # obstructed path (:func:`locking_ops._experiment_lock`) is made here first; the lock
    # operation diagnoses access.
    refusal = locking_ops.unwritable_launch_directory(experiment, check_access=False)
    if refusal is not None:
        raise refusal
    binding_path = path_ops._artifact_root_binding_path(experiment)
    environments_preflighted = _artifact_path_mode(binding_path) == 0
    if environments_preflighted:
        if from_phase is not None:
            # An unbound root publishes nothing, so a tree moved away from its journal would be
            # told to run its skipped phases first; the lock refuses it below for any other run.
            ledger_ops.refuse_missing_tree(experiment)
        resume_ops._preflight_skipped_winners(
            experiment, from_phase=from_phase, run_deadline=None, studies=None
        )
        resume_ops._preflight_missing_reached_phase_environments(
            experiment, {}, from_phase=from_phase
        )
    require_supported_runtime()

    requested_generation_id = (
        None if generation_id is None else _validate_safe_name("generation", generation_id)
    )
    if (
        experiment.mlflow is not None
        and requested_generation_id is not None
        and len(requested_generation_id) > MLFLOW_GENERATION_ID_MAX_LENGTH
    ):
        raise ValueError(
            f"MLflow generation IDs can have at most {MLFLOW_GENERATION_ID_MAX_LENGTH} characters."
        )
    # The experiment lock comes first, so a second run of the same experiment is refused as
    # busy before the sweep guard could name the experiment as the sweep it competes with.
    with (
        signal_handler_scope(),
        locking_ops._experiment_lock(experiment),
        locking_ops.sweep_marker(experiment, generation_id=requested_generation_id),
        contextlib.ExitStack() as run_stack,
    ):
        try:
            claimed = ledger_ops.claim_ledger(
                ledger_ops.validate_ledger(experiment), from_phase=from_phase
            )
        except StudyStorageUnavailableError as exc:
            unknown = f"Could not check artifact ownership: {exc}"
            for_mcp = f"for an MCP run, then run {recover_run_command()}"
            if isinstance(exc, IncompleteJournalRecordError):
                raise ProcessCleanupUncertainError.rewrap(
                    exc, unknown, remediation=f"{operator_step(exc).rstrip('.')}; {for_mcp}."
                ) from exc
            raise ProcessCleanupUncertainError(
                unknown,
                action=OperatorAction.RESTORE_LEDGER,
                remediation=f"Restore or repair the storage ledger; {for_mcp}.",
            ) from exc
        if not environments_preflighted:
            resume_ops._preflight_missing_reached_phase_environments(
                experiment, claimed.studies, from_phase=from_phase
            )
        run_stack.enter_context(artifact_io._file_log_handler(path_ops._run_log_path(experiment)))
        # The line carries no command line or ``--set`` value, which can hold credentials.
        run_started = time.monotonic()
        log.info(
            "Run started: experiment %s, pid %d%s",
            experiment.experiment,
            os.getpid(),
            "" if from_phase is None else f", from phase {from_phase}",
        )
        override = lock_dir_override_notice()
        if override is not None:
            log.info("Run uses %s", override)
        # The banner is already printed, so these reach the terminal before the first trial line
        # and stay in ``run.log`` for a run that no one watches.
        log_plan_warnings(experiment)
        generation = generation_ops.InvocationGeneration(
            experiment,
            requested_id=requested_generation_id,
            from_phase=from_phase,
            config_file=config_file,
            visible_params_at_launch=visible_params_at_launch,
        )
        generation_id = generation.generation_id
        terminal_error: BaseException | None = None
        winners: dict[str, Winner] | None = None
        cleanup = attempt_ops._PreflightCleanupReport()
        tracking: DeliveryTally | None = None
        if experiment.mlflow is not None:
            from phasesweep.tracking.session import DeliveryTally

            tracking = DeliveryTally()
        try:
            run_deadline = (
                time.monotonic() + experiment.timeout_seconds_per_run
                if experiment.timeout_seconds_per_run is not None
                else None
            )
            existing_studies = guard_ops._preflight_existing_studies(
                claimed,
                cleanup_report=cleanup,
                from_phase=from_phase,
            )
            if cleanup.unreadable_evidence:
                raise attempt_ops._pending_evidence_refusal(cleanup.unreadable_evidence)
            resume_ops._reject_fixed_targets_without_study(
                experiment,
                from_phase=from_phase,
                existing_studies=existing_studies,
            )
            preloaded_winners = resume_ops._preflight_skipped_winners(
                experiment,
                from_phase=from_phase,
                run_deadline=run_deadline,
                studies=existing_studies,
            )
            resume_ops._preflight_reached_fingerprint(
                experiment,
                from_phase=from_phase,
                preloaded_winners=preloaded_winners,
                existing_studies=existing_studies,
            )
            winners = _run_experiment_inner(
                experiment,
                from_phase=from_phase,
                ledger=claimed,
                generation=generation,
                preloaded_winners=preloaded_winners,
                run_deadline=run_deadline,
                publication_hook=publication_hook,
                tracking=tracking,
            )
        except BaseException as exc:
            terminal_error = exc
            control_error: BaseException | None = None
            if generation.claimed:
                reconciliation = attempt_ops._PreflightCleanupReport()
                if isinstance(
                    exc, (TrackingTargetUnavailableError, PhaseTimeoutError, WorkerPreparationError)
                ):
                    reconciliation.unreadable_tracker = str(exc)
                try:
                    guard_ops._preflight_existing_studies(
                        claimed,
                        cleanup_report=reconciliation,
                        from_phase=from_phase,
                        after_run=True,
                    )
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as cleanup_exc:
                    control_error = cleanup_exc
                    terminal_error = cleanup_exc
                except Exception as cleanup_exc:
                    reconciliation.mark_uncertain_if_unconfirmed(cleanup_exc)
                    log.exception("failed to reconcile all existing studies after run termination")
                cleanup.recovered_attempt_ids.update(reconciliation.recovered_attempt_ids)
                cleanup.recovered_attempt_generations.update(
                    reconciliation.recovered_attempt_generations
                )
                cleanup.uncertain_attempt_ids.update(reconciliation.uncertain_attempt_ids)
                cleanup.cleanup_confirmed = reconciliation.cleanup_confirmed
                cleanup.error = reconciliation.error
            cleanup.mark_uncertain_if_unconfirmed(exc)
            primary_error = control_error or exc
            primary_cleanup_uncertain = cleanup.mark_uncertain_if_unconfirmed(primary_error)
            # Keeps a more specific publication_failed record and pointer intact.
            generation.record_failure(type(primary_error).__name__)
            if tracking is not None:
                _deliver_run_closeout(
                    experiment, claimed, generation, cleanup, tracking, error=primary_error
                )
            if (
                not cleanup.cleanup_confirmed
                and not isinstance(
                    primary_error,
                    (ProcessCleanupUncertainError, StudyStorageUnavailableError),
                )
                and not primary_cleanup_uncertain
                and control_error is None
            ):
                if isinstance(cleanup.error, ProcessCleanupUncertainError):
                    # The subclass says where cleanup can be proven, such as outside a sandbox.
                    raise type(cleanup.error).rewrap(
                        cleanup.error,
                        "The run failed and subsequent process cleanup could not be confirmed. "
                        f"{cleanup.error}",
                    ) from primary_error
                raise ProcessCleanupUncertainError(
                    "The run failed and subsequent process cleanup could not be confirmed.",
                    action=OperatorAction.RUN_RECOVER_RUN,
                ) from primary_error
            if control_error is not None:
                raise control_error from exc
            raise
        else:
            if tracking is not None:
                _deliver_run_closeout(experiment, claimed, generation, cleanup, tracking)
            log.info(
                "Run finished: experiment %s, pid %d, %s, %s",
                experiment.experiment,
                os.getpid(),
                run_totals(generation.phase_counts),
                duration_text(time.monotonic() - run_started),
            )
        finally:
            if terminal_callback is not None:
                try:
                    terminal_callback(
                        TerminalReport(
                            generation_id=generation_id,
                            primary_error=terminal_error,
                            cleanup_confirmed=cleanup.cleanup_confirmed,
                            recovered_attempt_ids=frozenset(cleanup.recovered_attempt_ids),
                            uncertain_attempt_ids=frozenset(cleanup.uncertain_attempt_ids),
                            recovered_attempt_generations=MappingProxyType(
                                dict(cleanup.recovered_attempt_generations)
                            ),
                            cleanup_error=cleanup.error,
                            failure_stage=(
                                None
                                if terminal_error is None
                                else "execution"
                                if generation.claimed
                                else "preflight"
                            ),
                            winners=None if winners is None else MappingProxyType(dict(winners)),
                            replayed_generation_id=(
                                None if winners is None else generation.replayed_generation_id
                            ),
                            published_without_launch=(
                                winners is not None and generation.published_without_launch
                            ),
                            phase_counts=MappingProxyType(
                                {} if winners is None else dict(generation.phase_counts)
                            ),
                        )
                    )
                except BaseException:
                    log.exception("terminal callback failed; the engine outcome is unchanged")
    try:
        service_pending_shutdown()
    except PhaseSweepShutdown as exc:
        exc.published_result_committed = True
        raise
    assert winners is not None
    return dict(winners)


def _deliver_run_closeout(
    experiment: Experiment,
    ledger: ledger_ops.ValidatedLedger,
    generation: generation_ops.InvocationGeneration,
    cleanup: attempt_ops._PreflightCleanupReport,
    tally: DeliveryTally,
    *,
    error: BaseException | None = None,
) -> None:
    """Report delivery without replacing the engine's authoritative outcome.

    :param Experiment experiment: MLflow-backed experiment.
    :param ledger_ops.ValidatedLedger ledger: The closed run's ledger.
    :param generation_ops.InvocationGeneration generation: The closed run's generation.
    :param attempt_ops._PreflightCleanupReport cleanup: Cleanup evidence for the terminal callback.
    :param DeliveryTally tally: The run's MLflow delivery tally.
    :param BaseException | None error: The engine's primary error, when it failed.
    :raises PhaseSweepShutdown: A shutdown cut short delivery after a successful run.
    """
    from phasesweep.tracking.publication import deliver_closeout, report_delivery
    from phasesweep.tracking.session import SYNC_TRACKING_STEP

    generation_id = generation.generation_id
    if error is not None and not cleanup.cleanup_confirmed:
        report_delivery(experiment, generation_id, tally)
        return
    try:
        deliver_closeout(
            experiment,
            ledger,
            generation_id,
            error=error,
            published=error is None and generation.claimed,
            tally=tally,
        )
    except ProcessCleanupUncertainError as exc:
        cleanup.mark_uncertain(exc)
        if error is not None:
            log.exception("MLflow failure delivery cleanup could not be confirmed")
        else:
            log.exception(
                "An MLflow tracking worker of generation %s's run may still be running. Run %s "
                "to retry its cleanup and delivery.",
                generation_id,
                SYNC_TRACKING_STEP,
            )
    except (PhaseSweepShutdown, KeyboardInterrupt) as exc:
        if error is None:
            if isinstance(exc, PhaseSweepShutdown):
                cleanup.mark_uncertain_if_unconfirmed(exc)
                exc.published_result_committed = True
            raise
        cleanup.mark_uncertain_if_unconfirmed(exc)
        log.info("MLflow failure delivery stopped by a shutdown")
    except BaseException as exc:
        if error is not None:
            log.exception("MLflow failure delivery did not complete; preserving the original error")
        elif isinstance(exc, Exception):
            log.exception(
                "MLflow delivery records of generation %s's run were not all saved. Run %s to "
                "rebuild them.",
                generation_id,
                SYNC_TRACKING_STEP,
            )
        else:
            raise


def _phase_counts(
    ledger: ledger_ops.ValidatedLedger,
    experiment: Experiment,
    phase: Phase,
    study_name: str,
    generation_id: str,
    winner: Winner,
) -> PhaseCounts | None:
    """Count a finished phase's trials by recorded state.

    :param ledger_ops.ValidatedLedger ledger: The run's ledger.
    :param Experiment experiment: Config whose bounds judge the measured trials.
    :param Phase phase: The phase that just ended.
    :param str study_name: The study the phase ran in.
    :param str generation_id: This run's generation.
    :param Winner winner: The phase's winner.
    :return PhaseCounts | None: The counts, or ``None`` when the phase's trials cannot be read.
    """
    try:
        studies = ledger_ops.read_every_phase_study(ledger, [phase.name])[phase.name]
        study = study_named(studies, study_name)
        standing = _winning_trials(winner.trial_number, winner.attempt_id, winner.repeats)
        root = path_ops._experiment_dir(experiment)
        producers = producing_attempts(
            studies if study is None else ledger_ops.producer_studies_for(study, studies), root=root
        )
        for warning in reused_checkpoint_warnings(producers, standing, root):
            log.warning(PhaseWarning(phase.name, warning))
    except (PhaseSweepError, OSError) as exc:
        log.warning(
            PhaseWarning(phase.name, f"Could not count its trials for the run summary: {exc}")
        )
        return None
    trials = [] if study is None else study.get_trials(deepcopy=False)
    taken = {} if study is None else taken_rows(study)
    states = Counter(_trial_count_state(trial, experiment) for trial in trials)
    standing_dirs = (
        _recorded_trial_dir(trial, root)
        for trial in sorted(trials, key=lambda trial: trial.number)
        if _stands_under_winner(trial, standing)
    )
    return PhaseCounts(
        complete=states["COMPLETE"],
        infeasible=states["INFEASIBLE"],
        failed=states["FAIL"],
        interrupted=len(_unreplaced_attempts(trials, interrupted=True)),
        # A taken row keeps its lender's generation, so it is counted apart from the earlier ones.
        earlier=len(
            _finished_trials(
                trial
                for trial in trials
                if trial.number not in taken
                and trial.user_attrs.get(GENERATION_ID_ATTR) != generation_id
            )
        ),
        taken=len(_finished_trials(trial for trial in trials if trial.number in taken)),
        winner_dirs=tuple(directory for directory in standing_dirs if directory is not None),
        reruns=_interrupted_reruns(trials, standing, producers=producers, root=root),
    )


def _run_experiment_inner(
    experiment: Experiment,
    *,
    from_phase: str | None,
    ledger: ledger_ops.ClaimedLedger | None,
    generation: generation_ops.InvocationGeneration | None,
    preloaded_winners: dict[str, Winner] | None = None,
    run_deadline: float | None = None,
    publication_hook: PublicationHook | None = None,
    tracking: DeliveryTally | None = None,
    hold: WarningHold | None = None,
) -> dict[str, Winner]:
    """Execute the phase sequence under the caller's locks and signal handlers.

    :param Experiment experiment: Parsed experiment config.
    :param str | None from_phase: Resume point whose earlier winners are loaded from disk.
    :param ledger_ops.ClaimedLedger | None ledger: Claimed ledger, or None for a dry run.
    :param generation_ops.InvocationGeneration | None generation: Unclaimed generation, or None.
    :param dict[str, Winner] | None preloaded_winners: Validated winners of skipped phases.
    :param float | None run_deadline: Monotonic deadline for the whole run.
    :param PublicationHook | None publication_hook: Optional publication sidecar.
    :param DeliveryTally | None tracking: The run's MLflow delivery tally, if any.
    :param WarningHold | None hold: A dry run's collection of the warnings the preview logs, which
        the plan shows, or None for a live run.
    :return dict[str, Winner]: Phase winners, or dry-run placeholders and replayed winners.
    :raises TimeoutError: The run deadline expired before a phase started.
    :raises PublicationAccessError: A recorded dry-run publication is inaccessible.
    :raises PublicationIntegrityError: A recorded dry-run publication fails validation.
    :raises PhaseSweepError: Dry-run inspection found a launch refusal.
    """
    dry_run = ledger is None
    skip_until = from_phase is not None
    winners: dict[str, Winner] = {}
    recorded: RecordedStudies | None = None
    previews: list[PhasePreview] = []
    outlooks: list[PhaseOutlook] = []
    preview_context = ""

    if dry_run:
        busy = locking_ops.preview_busy(experiment, counts=True)
        if busy is not False:
            preview_context = "as a hypothetical restart, "
        recorded = _preview_ledger(experiment, from_phase=from_phase, active=busy is True)
        preloaded_winners = resume_ops._preflight_skipped_winners(
            experiment,
            from_phase=from_phase,
            run_deadline=None,
            studies=None if recorded is None else recorded.studies,
        )
    for phase in experiment.phases:
        using_preloaded_winner = (
            skip_until and phase.name != from_phase and preloaded_winners is not None
        )
        if (
            not using_preloaded_winner
            and run_deadline is not None
            and time.monotonic() >= run_deadline
        ):
            raise resume_ops._run_deadline_refusal(experiment, phase.name)
        if (
            using_preloaded_winner
            and preloaded_winners is not None
            and phase.name not in preloaded_winners
        ):
            why = "no published or required winner"
            if dry_run:
                outlooks.append(PhaseOutlook(phase.name, f"skipped: {why}"))
            else:
                report.info(progress_line(experiment, phase, (), note=why, note_label="skipped:"))
            continue
        inherited = {p: winners[p] for p in phase.inherits}

        if skip_until and phase.name != from_phase:
            assert preloaded_winners is not None
            winners[phase.name] = preloaded_winners[phase.name]
            if generation is not None:
                generation.save_winner(phase.name, winners[phase.name])
            why = "using its validated earlier winner"
            if dry_run:
                outlooks.append(PhaseOutlook(phase.name, f"skipped: {why}"))
            else:
                report.info(progress_line(experiment, phase, (), note=why, note_label="skipped:"))
            continue
        skip_until = False

        if ledger is None:
            outlooks.append(PhaseOutlook(phase.name))
            previews.append(_preview_phase(experiment, phase, inherited, recorded, outlooks[-1]))
            winner = previews[-1].winner
        else:
            assert generation is not None
            winner = _run_phase(
                experiment,
                phase,
                inherited,
                generation=generation,
                ledger=ledger,
                run_deadline=run_deadline,
                tracking=tracking,
            )
            study_name = fingerprint_ops.phase_study_name(
                experiment, phase, fingerprint_ops._inherited_override_payload(phase, inherited)
            )
            counts = _phase_counts(
                ledger, experiment, phase, study_name, generation.generation_id, winner
            )
            if counts is not None:
                generation.phase_counts[phase.name] = counts
        if generation is not None:
            generation.save_winner(phase.name, winner)
            report.info(winner_line(experiment, phase, winner))
        winners[phase.name] = winner

    if generation is None:
        dry_warnings: list[str] = []
        if hold is not None:
            place_held_warnings(hold, outlooks, dry_warnings)
        total = f"{preview_context}{_dry_run_total_line(previews)}"
        outlook = DryRunOutlook(outlooks, dry_warnings, total)
        report.info(PlanReport(experiment, "run --dry-run", outlook))
        return winners

    if not generation.claimed:
        published_id = generation_ops._publication_holds(experiment, winners)
        if published_id is not None:
            log.info(
                "No trial launched and generation %s already publishes these winners.",
                published_id,
            )
            generation.replay(published_id)
            return winners
        generation.published_without_launch = True
    generation_id = generation.claim()
    summary_path = path_ops._generation_summary_path(experiment, generation_id)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": GENERATION_SUMMARY_SCHEMA_VERSION,
        "experiment": experiment.experiment,
        "generation_id": generation_id,
        "phasesweep_version": __version__,
        "config_fingerprint": fingerprint_ops._experiment_semantic_fingerprint(experiment),
        "metric": _metric_semantics_payload(experiment.metric),
        "phase_plan": [
            {"name": phase.name, "comment": phase.comment} for phase in experiment.phases
        ],
        "phases": [publication_ops.summary_phase_entry(pname, w) for pname, w in winners.items()],
        "artifacts": publication_ops._generation_artifact_manifest(experiment, generation_id),
    }
    if experiment.override_format == "argparse":
        summary["trainer_config"] = experiment.trainer_config
    artifact_io._write_yaml_atomic(summary_path, summary)
    generation_ops._publish_generation(
        experiment,
        generation_id,
        from_phase=from_phase,
        winners=winners,
        publication_hook=publication_hook,
    )
    log.info("Wrote %s", summary_path)

    return winners
