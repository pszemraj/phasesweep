"""Active-attempt registry and stale-process resolution."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import optuna

from phasesweep.config.common import SAFE_NAME_PATTERN
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingTargetUnavailableError,
    TrialEvidenceMissingError,
    tracker_unreadable,
)
from phasesweep.engine.ledger import open_registry_study
from phasesweep.engine.optuna import (
    _counted_outcome,
    _study_phase,
    _trial_target,
    tpe_feasibility,
)
from phasesweep.engine.paths import _attempt_dir, _attempts_dir, _experiment_dir, _phase_dir
from phasesweep.engine.progress import _warn_deferred_extraction, log_trial_line
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    CLEANUP_RECOVERED_TRIALS_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    OVERRIDES_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_OUTCOME_ATTR,
    RecoveredTrialState,
    _completed_trainer_duration,
    _finished_trials,
    _parsed_trial_outcome,
    _ParsedTrialOutcome,
    _recorded_trial_dir,
    _required_trial_dir,
    _trial_attempt_dir,
    _trial_lifecycle,
    _trial_outcome_payload,
    _unique_trial_outcomes,
)
from phasesweep.errors import (
    FRESH_STUDY,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    operator_step,
)
from phasesweep.formats import ATTEMPT_REGISTRY_SCHEMA_VERSION, TRACKING_RECEIPT_SCHEMA_VERSION
from phasesweep.runtime.files import private_atomic_write_text, storage_locator
from phasesweep.runtime.json import json_required, json_text, strict_json_loads, versioned_object
from phasesweep.runtime.process import (
    AttemptLifecycle,
    _record_attempt_exited,
    read_attempt_lifecycle,
)
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    cleanup_stale_trial_process,
    group_members_command,
    read_stale_process_identity,
    recorded_process_check,
    stale_trial_process_decision,
)
from phasesweep.runtime.shutdown import PhaseSweepShutdown, servicing_shutdown_signal
from phasesweep.runtime.terminal import PhaseWarning

if TYPE_CHECKING:
    from phasesweep.engine.trial import TrialResult
    from phasesweep.engine.trial_dirs import DirectoryHistory
    from phasesweep.evidence.baseline import EvidenceBaseline
    from phasesweep.evidence.evaluation import GateResult
    from phasesweep.evidence.models import Gate

log = logging.getLogger(__name__)


@dataclass
class _PreflightCleanupReport:
    """Cleanup evidence accumulated while inspecting all existing phase studies."""

    cleanup_confirmed: bool = True
    recovered_attempt_ids: set[str] = field(default_factory=set)
    recovered_attempt_generations: dict[str, str] = field(default_factory=dict)
    reaped_running_trials: int = 0
    cleanup_recovered_trials: int = 0
    results_to_read: int = 0
    """Finished trainers whose evidence a confirmed pass would read."""
    retained_results: int = 0
    """Stale trials settled with a recorded measurement in a confirmed pass."""
    uncertain_attempt_ids: set[str] = field(default_factory=set)
    unreceipted_attempt_ids: set[str] = field(default_factory=set)
    """Recovered tracking operations whose cleanup receipt could not be written."""
    unreadable_evidence: dict[str, str] = field(default_factory=dict)
    """Completed attempts left RUNNING because their tracker gave no answer, each with its
    failure."""
    unreadable_tracker: str | None = None
    """First reason a tracker cannot be read in this pass: an extraction's failure, or the run
    that just stopped on an unreadable tracker or a spent wallclock budget. Once set, later
    extractions in the pass skip their read, so an outage costs one read and a spent budget
    none."""
    error: BaseException | None = None
    process_actions: dict[_AttemptRecord, bool] = field(default_factory=dict)
    """Inspected attempts mapped to whether their live group needs termination."""
    inspection_messages: dict[_AttemptRecord, str] | None = None
    """Deferred preview messages, replaced when a study requires stricter inspection."""
    settled_studies: dict[str, optuna.Study] = field(default_factory=dict)
    """Studies a scan settled a trial in, by name; a registry scan's may belong to a phase the
    config no longer names, so recovery can refresh that phase's ``trials.csv``."""

    def mark_uncertain(self, error: BaseException) -> None:
        """Record the first cleanup uncertainty and fail the aggregate closed."""
        self.cleanup_confirmed = False
        if self.error is None:
            self.error = error

    def mark_uncertain_if_unconfirmed(self, error: BaseException) -> bool:
        """Mark the report uncertain for a cleanup refusal or a shutdown that left its groups unconfirmed.

        :param BaseException error: The error that ended or interrupted the work.
        :return bool: Whether ``error`` left cleanup unconfirmed, so the report was marked.
        """
        unconfirmed = isinstance(error, ProcessCleanupUncertainError) or (
            isinstance(error, PhaseSweepShutdown) and not error.report.cleanup_confirmed
        )
        if unconfirmed:
            self.mark_uncertain(error)
        return unconfirmed

    def record_generations(self, attempts: Mapping[str, _AttemptRecord]) -> None:
        """Record the producing generation of each attempt that has one.

        :param Mapping[str, _AttemptRecord] attempts: Attempts whose trials this pass made
            terminal or confirmed clean, keyed by id.
        """
        self.recovered_attempt_generations.update(
            {
                attempt_id: record.generation_id
                for attempt_id, record in attempts.items()
                if record.generation_id is not None
            }
        )


def _pending_evidence_refusal(pending: Mapping[str, str]) -> TrackingTargetUnavailableError:
    """Refuse new work while completed training waits for its tracker to answer.

    :param Mapping[str, str] pending: Pending attempts mapped to their tracker failure.
    :return TrackingTargetUnavailableError: Refusal naming the count and the first failure.
    """
    first = next(iter(pending.values())).rstrip(".")
    return tracker_unreadable(
        f"{len(pending)} completed trial(s) finished training, but the tracker could not be "
        f"read: {first}."
    )


def _active_attempt_persistence_error(
    action: str, subject: str, path: Path, exc: Exception
) -> ActiveAttemptPersistenceError:
    """Refuse a launch whose attempt record could not be written.

    :param str action: What could not be done, such as ``register``.
    :param str subject: The record and its trial or phase.
    :param Path path: Where the write failed.
    :param Exception exc: The write failure, whose text names the OS error.
    :return ActiveAttemptPersistenceError: Error raised before any trainer starts.
    """
    return ActiveAttemptPersistenceError(
        f"Could not {action} {subject} at {path}: {exc}. No trainer was started."
    )


def _trial_attempt(
    trial: optuna.trial.FrozenTrial, phase_name: str, root: Path, trial_dir: Path | None = None
) -> _AttemptRecord:
    """Return the attempt a trial recorded.

    :param optuna.trial.FrozenTrial trial: Trial whose attempt is read.
    :param str phase_name: Phase that owns ``trial``.
    :param Path root: The artifact root where the tree is now.
    :param Path | None trial_dir: The trial's directory when it recorded none yet, defaults to
        the recorded one.
    :raises ProcessCleanupUncertainError: The trial's directory or attempt ID attribute is
        missing or invalid.
    :return _AttemptRecord: The trial's attempt.
    """
    attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
    try:
        directory = _required_trial_dir(trial, root) if trial_dir is None else trial_dir
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError(
                f"its {ATTEMPT_ID_ATTR!r} user attribute is missing or invalid ({attempt_id!r})"
            )
    except ValueError as exc:
        raise ProcessCleanupUncertainError(
            f"Cannot recover trial {trial.number} of phase {phase_name!r}: {exc}.",
            action=OperatorAction.RESTORE_LEDGER,
        ) from exc
    generation_id = trial.user_attrs.get(GENERATION_ID_ATTR)
    return _AttemptRecord(
        attempt_id=attempt_id,
        attempt_dir=_attempt_dir(directory.parent, attempt_id),
        trial_dir=directory,
        generation_id=generation_id if isinstance(generation_id, str) and generation_id else None,
        phase_name=phase_name,
        trial_number=trial.number,
    )


def _register_tracking_operation(
    experiment: Experiment, *, operation_id: str, generation_id: str, directory: Path
) -> None:
    """Register a supervised tracker operation with no active Optuna trial.

    :param Experiment experiment: Local experiment namespace.
    :param str operation_id: Process identity.
    :param str generation_id: Producing generation.
    :param Path directory: Process lifecycle directory.
    """
    entry = {
        "schema_version": ATTEMPT_REGISTRY_SCHEMA_VERSION,
        "kind": "tracking",
        "attempt_id": operation_id,
        "experiment": experiment.experiment,
        "phase": "tracking",
        "attempt_dir": str(directory),
        "generation_id": generation_id,
    }
    private_atomic_write_text(_attempts_dir(experiment) / f"{operation_id}.json", json_text(entry))


# Under the tracking root, each generation's receipts for tracking operations whose cleanup was
# confirmed. A receipt outlives the operation's registry entry, so ``recover-run`` can attribute
# the cleanup to its generation after another pass retired the entry.
_TRACKING_RECEIPTS_DIR = "cleanup-receipts"


def _tracking_cleanup_receipts(experiment: Experiment) -> dict[str, str]:
    """Read the tracking operations whose cleanup was confirmed, skipping damaged receipts with a warning.

    :param Experiment experiment: Local experiment namespace.
    :return dict[str, str]: Operation ids mapped to their producing generation ids.
    """
    from phasesweep.tracking.session import tracking_root

    receipts: dict[str, str] = {}
    for path in sorted(tracking_root(experiment).glob(f"*/{_TRACKING_RECEIPTS_DIR}/*.json")):
        try:
            payload = versioned_object(
                strict_json_loads(path.read_text(encoding="utf-8")),
                record="the receipt",
                version=TRACKING_RECEIPT_SCHEMA_VERSION,
            )
        except (OSError, ValueError) as exc:
            log.warning("Ignoring unreadable tracking cleanup receipt %s: %s", path, exc)
            continue
        generation_id = path.parent.parent.name
        if not (
            set(payload) == {"schema_version", "operation_id", "generation_id", "cleanup_confirmed"}
            and payload["operation_id"] == path.stem
            and payload["generation_id"] == generation_id
            and payload["cleanup_confirmed"] is True
        ):
            log.warning("Ignoring malformed tracking cleanup receipt %s.", path)
            continue
        receipts[path.stem] = generation_id
    return receipts


def _register_active_attempt(
    experiment: Experiment,
    *,
    attempt_id: str,
    phase_name: str,
    study_name: str,
    trial_number: int,
    trial_dir: Path,
    attempt_dir: Path,
    generation_id: str,
) -> None:
    """Durably register a newly allocated attempt, with what recovery needs after config changes, before anything launches.

    :param Experiment experiment: Experiment supplying the registry root.
    :param str attempt_id: Immutable attempt identity and entry filename.
    :param str phase_name: Producing phase name.
    :param str study_name: Fully qualified Optuna study name.
    :param int trial_number: Optuna trial number bound to the attempt.
    :param Path trial_dir: The trainer's directory.
    :param Path attempt_dir: Attempt directory holding lifecycle and process identity.
    :param str generation_id: Engine invocation identity.
    :raises ActiveAttemptPersistenceError: The entry could not be written, so
        no trainer was started or GPU lease consumed.
    """
    entry_path = _attempts_dir(experiment) / f"{attempt_id}.json"
    try:
        entry = {
            "schema_version": ATTEMPT_REGISTRY_SCHEMA_VERSION,
            "kind": "trial",
            "attempt_id": attempt_id,
            "experiment": experiment.experiment,
            "phase": phase_name,
            "study_name": study_name,
            "trial_number": trial_number,
            "trial_dir": str(trial_dir),
            "attempt_dir": str(attempt_dir),
            "generation_id": generation_id,
        }
        private_atomic_write_text(entry_path, json_text(entry))
    except OSError as exc:
        raise _active_attempt_persistence_error(
            "register", f"attempt {attempt_id} for phase {phase_name!r}", entry_path, exc
        ) from exc


def _retire_active_attempt(experiment: Experiment, attempt_id: str) -> None:
    """Best-effort removal of a registry entry whose trial is durably terminal; the next preflight retires a leftover.

    :param Experiment experiment: Experiment supplying the registry root.
    :param str attempt_id: Attempt whose trial reached a terminal state.
    """
    with contextlib.suppress(OSError):
        (_attempts_dir(experiment) / f"{attempt_id}.json").unlink()


def _attempt_registry_entries(experiment: Experiment) -> list[Path]:
    """List the attempt registry's entries in name order.

    :param Experiment experiment: Experiment whose registry is inspected.
    :return list[Path]: Sorted JSON entry paths; empty when no registry exists.
    :raises ProcessCleanupUncertainError: The registry exists and cannot be listed.
    """
    attempts_dir = _attempts_dir(experiment)
    try:
        names = sorted(name for name in os.listdir(attempts_dir) if name.endswith(".json"))
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise ProcessCleanupUncertainError(
            f"Attempt registry {attempts_dir} cannot be listed: {exc}",
            action=OperatorAction.RESTORE_TREE,
        ) from exc
    return [attempts_dir / name for name in names]


def _unusable_entry_error(
    entry_path: Path, problem: str, *, kind: str = "Attempt"
) -> ProcessCleanupUncertainError:
    """Refuse recovery over a registry entry it cannot use, with the check that clears it.

    :param Path entry_path: Registry entry that recovery cannot use.
    :param str problem: What is wrong with the entry.
    :param str kind: ``Attempt`` or ``Tracking operation``, defaults to ``Attempt``.
    :return ProcessCleanupUncertainError: Error routed to restoring the tree, whose fix line
        is the process check and the deletion.
    """
    return ProcessCleanupUncertainError(
        f"{kind} registry entry {entry_path} {problem}.",
        action=OperatorAction.RESTORE_TREE,
        remediation=recorded_process_check(
            f"the {PROCESS_IDENTITY_FILE} in the directory under {entry_path.parent.parent} "
            f"whose name ends in {entry_path.stem}"
        ),
    )


class _RegisteredAttempt(NamedTuple):
    """An attempt and, for a trainer, the study it belongs to in the tree's journal."""

    record: _AttemptRecord
    study_name: str | None = None


def _load_attempt_entry(entry_path: Path, experiment: Experiment) -> _RegisteredAttempt:
    """Validate registry data once and return the typed recovery inputs.

    The entry records the absolute directories of its launch. They lie at fixed places in the
    tree, which may have moved or been copied since, so they are found under where the tree is
    now. The entry names no journal: its trial lives in the journal this tree is bound to.

    :param Path entry_path: Registry entry file to parse.
    :param Experiment experiment: Experiment whose tree holds the entry.
    :return _RegisteredAttempt: Attempt and any owning study.
    :raises ProcessCleanupUncertainError: The entry cannot establish the process to inspect.
    """
    from phasesweep.tracking.session import tracking_root

    try:
        payload = versioned_object(
            strict_json_loads(entry_path.read_text(encoding="utf-8")),
            record="the entry",
            version=ATTEMPT_REGISTRY_SCHEMA_VERSION,
        )
    except (OSError, ValueError) as exc:
        raise _unusable_entry_error(entry_path, f"cannot be read: {exc}") from exc
    kind = payload.get("kind")
    identity = ("attempt_id", "phase", "attempt_dir", "generation_id")
    try:
        attempt_id, phase, attempt_dir, generation_id = (
            json_required(payload[key], str, label=key) for key in identity
        )
        if kind == "tracking":
            if (
                payload.keys() != {"schema_version", "kind", "experiment", *identity}
                or not json_required(payload["experiment"], str, label="experiment")
                or not phase
                or not attempt_dir
                # These IDs become receipt path components.
                or not SAFE_NAME_PATTERN.fullmatch(attempt_id)
                or not SAFE_NAME_PATTERN.fullmatch(generation_id)
            ):
                raise ValueError
            operation_dir = tracking_root(experiment) / generation_id / "operations" / attempt_id
            return _RegisteredAttempt(
                _AttemptRecord(attempt_id, operation_dir, None, generation_id, phase, None)
            )
        if kind != "trial" or not generation_id or "experiment" not in payload:
            raise ValueError
        trial_dir = Path(json_required(payload["trial_dir"], str, label="trial_dir")).name
        # The phase and attempt ID become path components under the current tree.
        if (
            not attempt_dir
            or not trial_dir
            or not SAFE_NAME_PATTERN.fullmatch(phase)
            or not SAFE_NAME_PATTERN.fullmatch(attempt_id)
        ):
            raise ValueError
        phase_dir = _phase_dir(experiment, phase)
        return _RegisteredAttempt(
            _AttemptRecord(
                attempt_id,
                _attempt_dir(phase_dir, attempt_id),
                phase_dir / trial_dir,
                generation_id,
                phase,
                json_required(payload["trial_number"], int, label="trial_number"),
            ),
            json_required(payload["study_name"], str, label="study_name"),
        )
    except (KeyError, ValueError) as exc:
        label = "Tracking operation" if kind == "tracking" else "Attempt"
        raise _unusable_entry_error(entry_path, "is malformed", kind=label) from exc


def _attempt_process_resolution(attempt_dir: Path, lifecycle: AttemptLifecycle | None) -> str:
    """Classify what recovery may conclude about one interrupted attempt's process.

    :param Path attempt_dir: Attempt directory holding the process identity file.
    :param AttemptLifecycle | None lifecycle: Validated durable lifecycle, if present.
    :return str: ``"exited"`` for confirmed cleanup, ``"allocated"`` when launch provably
        never began, ``"payload_withheld"`` when no worker received its payload, or
        ``"identity"`` when the process identity must be validated.
    """
    if lifecycle is None:
        return "identity"
    if lifecycle.state == "exited" and lifecycle.cleanup_confirmed:
        return "exited"
    # Launch sends the payload only after writing the identity file, and under the experiment
    # lock the controller holding the payload pipe is dead; any identity file, even partial,
    # keeps the strict read.
    if (
        lifecycle.state in {"allocated", "launching"}
        and not (attempt_dir / PROCESS_IDENTITY_FILE).exists()
    ):
        return "allocated" if lifecycle.state == "allocated" else "payload_withheld"
    return "identity"


def _trial_requires_cleanup_recovery(trial: optuna.trial.FrozenTrial) -> bool:
    """Return whether a terminal trial records unconfirmed cleanup, by attribute or by ``unsafe_process_cleanup`` outcome.

    :param optuna.trial.FrozenTrial trial: Trial whose durable cleanup state is inspected.
    :return bool: Whether ordinary preflight must confirm cleanup before new work.
    """
    parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    unsafe_outcome = (
        parsed is not None
        and parsed.outcome == "fatal"
        and parsed.policy == "unsafe_process_cleanup"
    )
    return trial.user_attrs.get(CLEANUP_CONFIRMED_ATTR) is False or unsafe_outcome


def _settle_waiting(study: optuna.Study, number: int, cause: str) -> None:
    """Settle a queued rerun as never started, so it cannot launch.

    :param optuna.Study study: The study holding the WAITING rerun.
    :param int number: Its trial number.
    :param str cause: Why it does not launch.
    """
    trial = study.get_trials(deepcopy=False)[number]
    study._storage.set_trial_state_values(trial._trial_id, optuna.trial.TrialState.RUNNING)
    _record_stale_trial_outcome(study, trial, cause=cause)
    study.tell(number, state=optuna.trial.TrialState.FAIL)


def _record_stale_trial_outcome(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    outcome: str = "interrupted",
    *,
    metric: float | None = None,
    cause: str | None = None,
    policy: tuple[Phase, Experiment] | None = None,
) -> None:
    """Commit a newly recovered verdict in completion order, preserving any existing decision.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: Trial being settled.
    :param str outcome: Success, failure, or an interruption when no measurement exists.
    :param float | None metric: Measured objective of a success, also outside the bounds.
    :param str | None cause: Reason for a failure or interruption.
    :param tuple[Phase, Experiment] | None policy: Producing phase, whose failure limit applies to
        a new verdict, and its configuration, whose bounds judge a success for the streak.
    :raises StudySchemaMismatchError: The durable completion order is invalid.
    :raises StudyStorageUnavailableError: Recovery could not read or commit the decision.
    """
    from phasesweep.engine.study_policy import (
        _abort_decision,
        _load_phase_policy_state,
        _recorded_outcome_sequence,
    )

    try:
        # Validating the completion order first refuses a duplicate sequence even when this
        # trial already holds its verdict.
        max_sequence = _recorded_outcome_sequence(study)
        # The stored trial holds the constraint values the caller recorded after ``trial``.
        stored = study._storage.get_trial(trial._trial_id)
        if _parsed_trial_outcome(stored.user_attrs.get(TRIAL_OUTCOME_ATTR)) is not None:
            return
        abort = None
        if policy is not None:
            policy_phase, producing = policy
            state = _load_phase_policy_state(study, producing)
            abort = _abort_decision(
                policy_phase,
                trial.number,
                _counted_outcome(outcome, metric, stored, producing),
                completion_sequence=max_sequence,
                consecutive_failures=state.consecutive_failures,
                abort_recorded=state.abort is not None,
            )
        if outcome == "interrupted" and cause is None:
            cause = "stale RUNNING trial recovered after its orchestrator stopped"
        payload = _trial_outcome_payload(
            max_sequence + 1, outcome, metric=metric, cause=cause, abort=abort
        )
        optuna.Trial(study, trial._trial_id).set_user_attr(TRIAL_OUTCOME_ATTR, payload)
    except StudySchemaMismatchError:
        raise
    except Exception as exc:
        raise _settlement_error(study, trial, f"record its {outcome} outcome", exc) from exc


def _record_recovery_interruption(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    """Preserve a trainer interruption before recovery can signal its process group, unless the trainer already exited.

    :param optuna.Study study: Owning study used to persist interruption intent.
    :param optuna.trial.FrozenTrial trial: Trial whose current process slot is being terminated.
    :raises StudyStorageUnavailableError: Interruption intent could not be made durable.
    """
    # A completed trainer's slot now belongs to an evidence worker; stopping it keeps the result.
    if (
        trial.state == optuna.trial.TrialState.RUNNING
        and _completed_trainer_duration(trial, None) is None
    ):
        _record_stale_trial_outcome(study, trial)


def _settle_stale_attempt(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    record: _AttemptRecord | None,
    *,
    terminal: bool,
    context: str | None,
    evidence_action: OperatorAction,
    confirm: bool,
    experiment: Experiment,
    report: _PreflightCleanupReport,
) -> bool:
    """Resolve a stale trial's attempt, then confirm a terminal trial's cleanup or settle a RUNNING one, for the registry and study scans alike.

    :param optuna.Study study: Study containing ``trial``.
    :param optuna.trial.FrozenTrial trial: A RUNNING trial, or a cleanup-uncertain terminal one.
    :param _AttemptRecord | None record: The trial's attempt, ``None`` when it recorded none.
    :param bool terminal: Whether ``trial`` is terminal.
    :param str | None context: Discovery source named in refusals, or ``None`` when the attempt
        launched nothing to resolve.
    :param OperatorAction evidence_action: Remedy for invalid lifecycle or identity evidence.
    :param bool confirm: Clean the process group and settle the trial; False only inspects.
    :param Experiment experiment: Recovery invocation supplying the artifact root.
    :param _PreflightCleanupReport report: Collector of process actions, uncertain attempts and counts.
    :raises ProcessCleanupUncertainError: The process could not be proven gone.
    :raises StudyStorageUnavailableError: A settlement could not be recorded.
    :return bool: Whether the trial was settled, or would be; False while its finished training
        awaits extraction.
    """
    if record is not None and context is not None:
        try:
            report.process_actions[record] = _resolve_attempt(
                record,
                context=context,
                evidence_action=evidence_action,
                confirm=confirm,
                terminal=terminal,
                before_terminate=(
                    None if terminal else partial(_record_recovery_interruption, study, trial)
                ),
                inspection_messages=report.inspection_messages,
            )
        except ProcessCleanupUncertainError:
            report.uncertain_attempt_ids.add(record.attempt_id)
            raise
    if confirm and terminal:
        _record_cleanup_recovery(study, trial)
    elif confirm:
        # A registry entry is written before the trial's own identity attributes.
        ids = () if record is None else (record.attempt_id, record.generation_id)
        try:
            for key, value in zip((ATTEMPT_ID_ATTR, GENERATION_ID_ATTR), ids, strict=False):
                if value is not None and trial.user_attrs.get(key) is None:
                    optuna.Trial(study, trial._trial_id).set_user_attr(key, value)
        except Exception as exc:
            raise _settlement_error(study, trial, "restore its attempt identity", exc) from exc
        if not _fail_stale_running_trial(
            study, trial, record=record, experiment=experiment, report=report
        ):
            return False
        log.info(
            "Confirmed process cleanup for RUNNING trial %d in study %s",
            trial.number,
            study.study_name,
        )
    elif not terminal:
        settlement = _read_stale_settlement(study, trial, _experiment_dir(experiment))[2]
        if settlement.finished is not None:
            report.results_to_read += 1
    if confirm:
        report.settled_studies[study.study_name] = study
    if terminal:
        report.cleanup_recovered_trials += 1
    else:
        report.reaped_running_trials += 1
    return True


def _registry_attempt_fail_stale_trial(
    entry: _RegisteredAttempt,
    entry_path: Path,
    report: _PreflightCleanupReport,
    experiment: Experiment,
    *,
    confirm: bool,
) -> str:
    """Resolve a registered attempt's process and settle its trial in the journal the tree is bound to.

    The caller validated ``experiment``'s ledger against the tree's binding, so its storage is
    that journal. A copy of the tree settles its copied trial there, in its own journal, and
    never in the journal of the tree it was copied from.

    :param _RegisteredAttempt entry: Validated attempt and owning study.
    :param Path entry_path: Entry file, used only for diagnostics.
    :param _PreflightCleanupReport report: Collector of process actions and settlements.
    :param Experiment experiment: Validated config naming the tree, its journal and the polling
        settings.
    :param bool confirm: Clean the process and settle the trial; False only inspects.
    :return str: ``"inspected"`` without ``confirm``; ``"reaped"`` when the stale RUNNING
        trial became terminal; ``"recovered"`` when an interrupted pass already recorded that,
        or for a tracking operation; ``"terminal"`` when nothing needed to change;
        ``"unreachable"`` when the journal could not be read, or ``"pending"`` when
        completed training awaits extraction; the last two keep the entry for retry.
    :raises StudySchemaMismatchError: The registry and trial record conflicting generation
        identities, or the ledger holds unsupported PhaseSweep study state.
    :raises ProcessCleanupUncertainError: The process could not be proven gone, or a terminal
        trial lacks the identity needed to attribute confirmed cleanup to the attempt.
    :raises StudyStorageUnavailableError: A settlement could not be recorded.
    """
    # The entry alone identifies the attempt, so it resolves even when the producing phase has
    # left the config or the journal is unreachable.
    record = entry.record
    if not record.attempt_dir.is_dir():
        raise ProcessCleanupUncertainError(
            f"Attempt registry entry {entry_path} points at a missing attempt "
            f"directory {record.attempt_dir}; its process state cannot be verified.",
            action=OperatorAction.RESTORE_TREE,
        )
    study: optuna.Study | None = None
    trial: optuna.trial.FrozenTrial | None = None
    unreachable = False
    journal = storage_locator(experiment.resolved_storage)
    # An in-memory study dies with its orchestrator, whose own reconciliation settles it.
    if confirm and entry.study_name is not None and journal is not None:
        try:
            study = open_registry_study(journal, entry.study_name)
            trials = [] if study is None else study.get_trials(deepcopy=False)
        except StudySchemaMismatchError:
            raise
        except Exception:
            unreachable = True
        else:
            trial = next((t for t in trials if t.number == record.trial_number), None)
    stored_attempt_id = None if trial is None else trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if stored_attempt_id is not None and stored_attempt_id != record.attempt_id:
        # A missing id can follow registration before attrs; a conflicting id names another attempt.
        trial = None
    stored_generation_id = None if trial is None else trial.user_attrs.get(GENERATION_ID_ATTR)
    if trial is not None and stored_generation_id not in (None, record.generation_id):
        raise StudySchemaMismatchError(
            f"Attempt registry entry {entry_path} identifies generation "
            f"{record.generation_id!r}, but its trial {trial.number} in study "
            f"{entry.study_name!r} records {stored_generation_id!r}."
        )

    context = f"Attempt registry entry {entry_path}"
    if study is not None and trial is not None:
        # The entry's own trial settles as the study scan settles it, which a terminal trial
        # does only once both identities tie it to this entry.
        terminal = (
            stored_attempt_id is not None
            and stored_generation_id is not None
            and bool(_cleanup_uncertain_trials(study, [trial]))
        )
        if terminal or trial.state == optuna.trial.TrialState.RUNNING:
            settled = _settle_stale_attempt(
                study,
                trial,
                record,
                terminal=terminal,
                context=context,
                evidence_action=OperatorAction.RESTORE_TREE,
                confirm=True,
                experiment=experiment,
                report=report,
            )
            return "pending" if not settled else "recovered" if terminal else "reaped"

    def require_owning_ledger() -> None:
        """Keep a live attempt untouched until its owning ledger can be read."""
        if unreachable:
            raise StudyStorageUnavailableError(
                f"Cannot request cleanup for live attempt {record.attempt_id}: its study "
                "cannot be read. Nothing was signalled; retry when its ledger is available."
            )

    # No trial of this entry is RUNNING or awaits its cleanup, so none can record an interruption.
    report.process_actions[record] = _resolve_attempt(
        record,
        context=context,
        evidence_action=OperatorAction.RESTORE_TREE,
        confirm=confirm,
        before_signal=require_owning_ledger,
        inspection_messages=report.inspection_messages,
    )
    if not confirm:
        return "inspected"
    if entry.study_name is None:
        return "recovered"
    if unreachable:
        log.warning(
            PhaseWarning(
                record.phase_name,
                f"Attempt registry entry {entry_path}: the storage ledger cannot be read right "
                "now; the stale trial will be retried on a later run.",
                trial=record.trial_number,
            )
        )
        return "unreachable"
    if study is None or trial is None:
        return "terminal"
    recovered = trial.number in _cleanup_recovered_trial_numbers(study)
    if trial.state.is_finished() and (recovered or _trial_requires_cleanup_recovery(trial)):
        if stored_attempt_id is None or stored_generation_id is None:
            raise ProcessCleanupUncertainError(
                f"Attempt registry entry {entry_path} cannot be matched to terminal "
                f"trial {trial.number} in study {entry.study_name!r}: its attempt or "
                "generation identity is missing.",
                action=OperatorAction.RESTORE_LEDGER,
            )
        report.settled_studies[study.study_name] = study
        return "recovered"
    return "terminal"


def _preflight_active_attempts(
    experiment: Experiment,
    report: _PreflightCleanupReport,
    *,
    confirm: bool,
    retain_recovery_evidence: bool = False,
    tracking_only: bool = False,
    generation_id: str | None = None,
) -> dict[str, str]:
    """Resolve registered attempts independently of the current phase graph, settling trials in the tree's own journal.

    :param Experiment experiment: Experiment whose registry is scanned, its ledger already
        validated against the tree's binding.
    :param _PreflightCleanupReport report: Shared cleanup-evidence collector.
    :param bool confirm: Clean processes, repair studies, and retire resolved entries.
        False inspects evidence without signals or writes. Tracking entries require a
        durable cleanup receipt before retirement.
    :param bool retain_recovery_evidence: Keep uncommitted cleanup evidence for operator retries.
    :param bool tracking_only: Resolve only controller operations without Optuna trials.
    :param str | None generation_id: Limit recovery to entries registered under this generation, if given.
    :return dict[str, str]: Attempt ids mapped to producing generation ids.
    :raises ProcessCleanupUncertainError: A registered attempt could not be proven safe.
    """
    from phasesweep.tracking.session import tracking_root

    inspected: dict[str, str] = {}
    for entry_path in _attempt_registry_entries(experiment):
        entry = _load_attempt_entry(entry_path, experiment)
        tracking = entry.study_name is None
        if tracking_only and not tracking:
            continue
        entry_generation = entry.record.generation_id
        assert entry_generation is not None
        if generation_id is not None and entry_generation != generation_id:
            continue
        attempt_id = entry.record.attempt_id
        inspected[attempt_id] = entry_generation
        try:
            outcome = _registry_attempt_fail_stale_trial(
                entry, entry_path, report, experiment, confirm=confirm
            )
        except ProcessCleanupUncertainError as exc:
            report.uncertain_attempt_ids.add(attempt_id)
            report.mark_uncertain(exc)
            raise
        if outcome == "inspected":
            continue
        if outcome in {"reaped", "recovered"}:
            report.recovered_attempt_ids.add(attempt_id)
            report.recovered_attempt_generations[attempt_id] = entry_generation
        if tracking and outcome == "recovered":
            # The entry is the operation's only cleanup evidence, so no pass
            # may retire it before the originating generation holds a receipt.
            receipt = {
                "schema_version": TRACKING_RECEIPT_SCHEMA_VERSION,
                "operation_id": attempt_id,
                "generation_id": entry_generation,
                "cleanup_confirmed": True,
            }
            try:
                private_atomic_write_text(
                    tracking_root(experiment)
                    / entry_generation
                    / _TRACKING_RECEIPTS_DIR
                    / f"{attempt_id}.json",
                    json_text(receipt),
                    private_dir=False,
                )
            except OSError as exc:
                report.unreceipted_attempt_ids.add(attempt_id)
                log.warning(
                    PhaseWarning(
                        entry.record.phase_name,
                        f"Could not record the cleanup receipt for tracking operation "
                        f"{attempt_id}: {exc}. Its registry entry is retained for a later "
                        "pass.",
                    )
                )
            else:
                report.unreceipted_attempt_ids.discard(attempt_id)
        if (
            outcome not in {"unreachable", "pending"}
            and attempt_id not in report.unreceipted_attempt_ids
            and not (retain_recovery_evidence and outcome in {"reaped", "recovered"})
        ):
            with contextlib.suppress(OSError):
                entry_path.unlink()
    return inspected


@dataclass(frozen=True)
class _AttemptRecord:
    """One discovered attempt, which every discovery source builds before :func:`_resolve_attempt` acts.

    :ivar Path attempt_dir: Directory holding the lifecycle record and process identity.
    :ivar Path | None trial_dir: The trainer's directory, ``None`` for a tracking operation.
    :ivar str | None generation_id: Producing generation, ``None`` when none valid is recorded.
    """

    attempt_id: str
    attempt_dir: Path
    trial_dir: Path | None
    generation_id: str | None
    phase_name: str
    trial_number: int | None


def _resolve_attempt(
    record: _AttemptRecord,
    *,
    context: str,
    evidence_action: OperatorAction,
    confirm: bool,
    terminal: bool = False,
    before_signal: Callable[[], None] | None = None,
    before_terminate: Callable[[], None] | None = None,
    inspection_messages: dict[_AttemptRecord, str] | None = None,
) -> bool:
    """Inspect or clean one attempt using its durable lifecycle and process identity.

    :param _AttemptRecord record: Attempt identity and evidence directory to resolve.
    :param str context: Discovery source, including its registry path or study and trial.
    :param OperatorAction evidence_action: Remedy for invalid lifecycle or identity evidence.
    :param bool confirm: Clean the process group; False validates evidence without signalling.
    :param bool terminal: The attempt's trial is terminal, its run having recorded its cleanup
        as unconfirmed, defaults to False. That record outranks a lifecycle claim of exit, so
        only a launch that provably started no process settles without a valid identity, and a
        preview offers no result to wait for.
    :param Callable[[], None] | None before_signal: Confirm authority before requesting any signal.
    :param Callable[[], None] | None before_terminate: Preserve the owning trainer outcome before directly terminating a live group.
    :param dict[_AttemptRecord, str] | None inspection_messages: Collect one preview message per attempt instead of logging immediately.
    :raises ProcessCleanupUncertainError: Invalid or mismatched lifecycle/identity,
        or unconfirmed process cleanup.
    :raises StudyStorageUnavailableError: Recovery intent could not be recorded durably before signalling.
    :return bool: Whether this pass would directly signal a group, or did so when confirmed.
        A request to its guardian is reported separately.
    """
    context = (
        f"{context}: attempt={record.attempt_id} phase={record.phase_name!r} "
        f"attempt_dir={record.attempt_dir}"
    )
    label = f"Attempt {record.attempt_id} phase={record.phase_name!r} trial={record.trial_number}"

    def say(level: int, decision: str) -> None:
        """Log a decision under the attempt's phase and trial, which the console's columns name.

        :param int level: Level it is logged at.
        :param str decision: Operator-facing process or lifecycle decision.
        """
        text = f"Attempt {record.attempt_id}: {decision}"
        log.log(level, PhaseWarning(record.phase_name, text, trial=record.trial_number))

    def report(decision: str, *, level: int = logging.WARNING) -> None:
        """Defer a preview until all discovery sources have inspected the attempt.

        :param str decision: Operator-facing process or lifecycle decision.
        :param int level: Level a real run logs it at; a settled attempt that needed no signal is
            routine, so only a decision about a live process group warns.
        """
        if inspection_messages is None:
            say(level, decision)
        else:
            inspection_messages[record] = f"{label}: {decision}"

    def read_lifecycle() -> AttemptLifecycle | None:
        """Read this attempt's current lifecycle under the discovery source's error policy."""
        try:
            return read_attempt_lifecycle(record.attempt_dir, expected_attempt_id=record.attempt_id)
        except ValueError as exc:
            raise ProcessCleanupUncertainError(
                f"{context}: attempt lifecycle record is malformed or belongs to another attempt.",
                action=evidence_action,
            ) from exc

    lifecycle = read_lifecycle()
    resolution = _attempt_process_resolution(record.attempt_dir, lifecycle)
    if resolution == "payload_withheld":
        report(
            "lifecycle=launching with no process identity: no worker received "
            "its payload; settles without signalling.",
            level=logging.INFO,
        )
        return False
    if resolution == "allocated" or (resolution == "exited" and not terminal):
        assert lifecycle is not None
        report(
            f"lifecycle={lifecycle.state} ended_by={lifecycle.ended_by} "
            f"rc={lifecycle.return_code} confirms cleanup without signalling.",
            level=logging.INFO,
        )
        return False
    try:
        identity = read_stale_process_identity(
            record.attempt_dir, expected_attempt_id=record.attempt_id
        )
    except (OSError, ValueError) as exc:
        raise ProcessCleanupUncertainError(
            f"{context}: durable process identity is missing, malformed, partial, "
            "or belongs to another attempt.",
            action=evidence_action,
        ) from exc
    if not confirm:
        decision = stale_trial_process_decision(identity)
        action = {
            "terminate": "--confirm will terminate it if still alive before reconciling this attempt",
            "guardian": "--confirm will ask the guardian to settle before reconciling this attempt",
            "gone": "--confirm will reconcile this attempt without signalling",
            "refuse": "--confirm will refuse cleanup and leave this attempt unresolved",
        }[decision.action]
        if (
            decision.action in {"terminate", "guardian"}
            and not terminal
            and record.trial_number is not None
        ):
            action += (
                ". With persistent storage, wait for the trainer to exit successfully "
                "to keep its result"
            )
        report(
            f"training process group: {decision.reason} "
            f"(pid={identity.pid} pgid={identity.pgid}); {action}."
        )
        return decision.action == "terminate"
    terminated = False
    guardian_settled = False

    def confirm_guardian_exit() -> bool:
        """Read the verified guardian's final verdict before claiming cleanup."""
        nonlocal guardian_settled
        lifecycle = read_lifecycle()
        guardian_settled = (
            lifecycle is not None
            and lifecycle.state == "exited"
            and lifecycle.cleanup_confirmed is True
            and lifecycle.duration_seconds is not None
        )
        return guardian_settled

    def record_termination() -> None:
        """Preserve interruption intent before marking the group for termination."""
        nonlocal terminated
        if before_terminate is not None:
            before_terminate()
        terminated = True

    if not cleanup_stale_trial_process(
        identity,
        before_signal=before_signal,
        before_terminate=record_termination,
        guardian_completed=confirm_guardian_exit,
    ):
        raise ProcessCleanupUncertainError(
            f"{context}: process cleanup could not be confirmed (pid={identity.pid} "
            f"pgid={identity.pgid} guardian={identity.guardian_pid}). List the group's members with "
            f"{group_members_command(str(identity.pgid))}, then retry recovery."
        )
    if guardian_settled:
        say(logging.INFO, "lease guardian confirmed descendant cleanup.")
        return False
    # Recovery cleaned the group itself, with no guardian verdict to keep: it stopped the
    # attempt, or found it already gone without knowing how it ended. Either way it reruns.
    if unwritten := _record_attempt_exited(
        record.attempt_dir, attempt_id=record.attempt_id, ended_by="cancelled"
    ):
        say(logging.WARNING, unwritten)
    # Signalling a live group is worth a warning; a group that was already gone is routine.
    done = (
        "terminated training process group; confirmed process cleanup"
        if terminated
        else "confirmed process cleanup without signalling"
    )
    say(
        logging.WARNING if terminated else logging.INFO,
        f"{done} (pid={identity.pid} pgid={identity.pgid}).",
    )
    return terminated


class GateMeasurement(NamedTuple):
    """A trial's gate verdicts belong to the definitions of the study that recorded them."""

    trial: optuna.trial.FrozenTrial
    definitions: Sequence[Gate]
    original: bool


class ArtifactGateVerdicts(NamedTuple):
    """A reading's artifact gates for a finished attempt whose trial directory is gone or reused."""

    #: Gates the attempt's measurement judged under the same definition, with that verdict.
    measured: tuple[tuple[Gate, GateResult], ...]
    #: Gates the measurement never judged whose artifact is gone with the trial directory,
    #: which fail; empty while the directory stands.
    untested: tuple[Gate, ...]


def _recorded_gate_results(trial: optuna.trial.FrozenTrial) -> list[GateResult] | None:
    """Return the gate verdicts a trial's measurement recorded, in its gates' order.

    :param optuna.trial.FrozenTrial trial: The row that recorded the measurement.
    :return list[GateResult] | None: The verdicts, or ``None`` when none are recorded.
    """
    from phasesweep.evidence.evaluation import GateResult

    raw = trial.user_attrs.get(GATES_ATTR)
    if not isinstance(raw, str):
        return None
    try:
        items = strict_json_loads(raw)
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    results = []
    for item in items:
        if not isinstance(item, dict):
            return None
        gate_type, passed, detail = item.get("type"), item.get("passed"), item.get("detail")
        if (
            not isinstance(gate_type, str)
            or type(passed) is not bool
            or not isinstance(detail, str)
        ):
            return None
        results.append(GateResult(gate_type, passed is True, detail))
    return results


def artifact_gate_verdicts(
    record: _AttemptRecord,
    *,
    gates: Sequence[Gate],
    measurements: Sequence[GateMeasurement],
    reused: bool,
) -> ArtifactGateVerdicts | None:
    """Find the verdicts that stand once an attempt's trial directory is gone or a later launch reused it.

    Either way the artifact a gate tested may no longer be the one the attempt left, so prune
    and reuse follow one rule. Gates with retained files are read again. Otherwise the original
    measurement stands. A later reading can supply a missing pass, but a failed re-read may
    itself have run after pruning or reuse and says nothing about the original artifact. A gate
    no measurement judged fails while the directory is gone and, in a reused directory that
    stands, is tested against the next launch's stamps.

    :param _AttemptRecord record: The attempt, with its trial directory.
    :param Sequence[Gate] gates: The gates of the current reading.
    :param Sequence[GateMeasurement] measurements: Rows for this physical attempt.
    :param bool reused: A later launch reused the attempt's trial directory.
    :raises PhaseSweepError: The trial directory path could not be inspected.
    :raises OSError: The attempt's retained copies could not be inspected.
    :return ArtifactGateVerdicts | None: The recorded verdicts that stand and the gates the
        missing directory fails, or ``None`` when the attempt alone used its standing trial
        directory or no gate tests a trainer artifact.
    """
    from phasesweep.engine.trial_dirs import _unavailable_trial_directory
    from phasesweep.evidence.baseline import artifact_path
    from phasesweep.evidence.evaluation import retained_evidence_files
    from phasesweep.evidence.models import ArtifactSizeGate, JsonEqualsGate

    artifacts = [(gate, path) for gate in gates if (path := artifact_path(gate)) is not None]
    if not artifacts or record.trial_dir is None:
        return None
    gone = _unavailable_trial_directory(record.trial_dir) is not None
    if not gone and not reused:
        return None

    def key(gate: Gate) -> tuple[Gate, type[object]]:
        """Match the evaluator's numeric equality, including signed zero and JSON scalar types.

        :param Gate gate: A gate on a trainer artifact.
        :return tuple[Gate, type[object]]: The gate and the type its equality test requires.
        """
        return gate, type(gate.value) if isinstance(gate, JsonEqualsGate) else type(None)

    judged: dict[tuple[Gate, type[object]], GateResult] = {}
    for row in sorted(measurements, key=lambda row: not row.original):
        recorded = _recorded_gate_results(row.trial)
        if recorded is None or len(recorded) != len(row.definitions):
            continue
        pairs = list(zip(row.definitions, recorded, strict=True))
        if any(gate.type != result.gate_type for gate, result in pairs):
            continue
        for gate, result in pairs:
            if (row.original or result.passed) and artifact_path(gate) is not None:
                judged.setdefault(key(gate), result)
    measured: list[tuple[Gate, GateResult]] = []
    untested: list[Gate] = []
    for gate, path in artifacts:
        directory = isinstance(gate, ArtifactSizeGate) and gate.source == "directory"
        if not directory and retained_evidence_files(record.attempt_dir, path):
            continue
        verdict = judged.get(key(gate))
        if verdict is not None:
            measured.append((gate, verdict))
        elif gone:
            untested.append(gate)
    return ArtifactGateVerdicts(tuple(measured), tuple(untested))


def uncopied_value_files(record: _AttemptRecord, reading: Experiment) -> tuple[str, ...]:
    """Name the value files a reading reads that went with an attempt's trial directory.

    Prune keeps a copy of each file an earlier reading read, so a reading moved to another
    file has nothing left to read. The objective's envelope is read where the producing
    config's ``report_objective`` wrote it, which prune always keeps, so its file is never
    among them.

    :param _AttemptRecord record: The attempt, with its trial directory.
    :param Experiment reading: The configuration whose metric, constraints and observations
        are read.
    :raises PhaseSweepError: The trial directory path could not be inspected.
    :raises OSError: The attempt's retained copies could not be inspected.
    :return tuple[str, ...]: The files with no copy, sorted; empty while the directory exists.
    """
    from phasesweep.engine.trial_dirs import _unavailable_trial_directory
    from phasesweep.evidence.baseline import read_paths
    from phasesweep.evidence.evaluation import retained_evidence_files

    if record.trial_dir is None or _unavailable_trial_directory(record.trial_dir) is None:
        return ()
    return tuple(
        sorted(
            path.relative
            for path in read_paths(reading, None, objective_envelope=False)
            if path.kind == "value"
            and not retained_evidence_files(record.attempt_dir, path.relative)
        )
    )


def read_finished_attempt(
    history: DirectoryHistory,
    trial: optuna.trial.FrozenTrial,
    record: _AttemptRecord,
    *,
    producing: Experiment,
    reading: Experiment,
    gates: list[Gate],
    current: Experiment,
    trainer_duration: float,
    baseline: EvidenceBaseline,
    measurements: Sequence[GateMeasurement] | None = None,
    deadline: float | None = None,
    reader_generation_id: str | None = None,
) -> TrialResult:
    """Read a finished attempt's kept evidence after the fact, through the live extraction path.

    :param DirectoryHistory history: Physical launches, and the next launch's baseline, of the
        directory the attempt trained in.
    :param optuna.trial.FrozenTrial trial: The trial whose attempt finished.
    :param _AttemptRecord record: Its attempt, with a trial directory and generation.
    :param Experiment producing: The configuration that launched the attempt, which names its
        run and environment.
    :param Experiment reading: The configuration whose extractors and constraints apply.
    :param list[Gate] gates: The gates that apply: those of the phase whose study reads the
        attempt, which for a child's copy of its parent's winner is the child.
    :param Experiment current: The invocation's configuration, for the MLflow address and
        polling controls its recorded runs are read with; the producing configuration's apply
        when it names no MLflow tracker.
    :param float trainer_duration: The trainer's recorded wall-clock seconds.
    :param EvidenceBaseline baseline: The attempt's evidence baseline.
    :param Sequence[GateMeasurement] | None measurements: Recorded gate readings, or only the
        launching row when settling a running trial.
    :param float | None deadline: Absolute deadline for evidence extraction, defaults to None.
    :param str | None reader_generation_id: Generation re-reading a terminal trial, which
        registers its own remote reader. Recovery of a RUNNING trial already owns the attempt slot.
    :raises StudyStorageUnavailableError: The trial lacks its recorded trainer input or overrides.
    :return TrialResult: The extraction result.
    """
    from phasesweep.engine.trial import (
        ExecutedTrial,
        _environment_identity,
        extract_trial_result,
    )
    from phasesweep.evidence.evaluation import TrialContext
    from phasesweep.evidence.mlflow import compile_query as compile_mlflow_query
    from phasesweep.evidence.models import JsonEnvelopeExtractor, compile_wandb_query
    from phasesweep.runtime.process import ProcessResult
    from phasesweep.tracking.session import tracking_operation

    if record.trial_dir is None or record.generation_id is None:
        raise StudyStorageUnavailableError(
            f"Attempt {record.attempt_id} records no trial directory or generation to read."
        )
    environment = _environment_identity(
        producing, record.phase_name, require_wandb_online=False
    ).values
    if baseline.wandb_destination is not None:
        environment.update(baseline.wandb_destination.environment())
    producing_extractor = producing.metric.extractor
    trainer_input = trial.user_attrs.get(TRAINER_INPUT_ATTR)
    if (
        not isinstance(trainer_input, dict)
        or not isinstance(trainer_input.get("sha256"), str)
        or not isinstance(trial.user_attrs.get(OVERRIDES_ATTR), str)
    ):
        raise StudyStorageUnavailableError(
            f"Completed attempt {record.attempt_id} lacks its recorded trainer input or overrides."
        )
    if measurements is None:
        measurements = [GateMeasurement(trial, producing.phase(record.phase_name).gates, True)]
    artifacts = artifact_gate_verdicts(
        record, gates=gates, measurements=measurements, reused=history.next_launch is not None
    )
    # The recorded runs are read where the config now addresses them. A config that names no
    # tracker says nothing about the training, so they are read where they were written, and a
    # tracker that does not answer there leaves the evidence pending rather than failed.
    tracker = current.mlflow if current.mlflow is not None else producing.mlflow
    ctx = TrialContext(
        phase=record.phase_name,
        trial_id=trial.number,
        generation_id=record.generation_id,
        attempt_id=record.attempt_id,
        overrides_sha256=trainer_input["sha256"],
        trial_dir=record.trial_dir,
        attempt_dir=record.attempt_dir,
        mlflow_settings=None if tracker is None else tracker.target(),
        mlflow_query=compile_mlflow_query(reading, gates),
        wandb_query=compile_wandb_query(reading, gates),
        environment=environment,
        baseline=baseline,
        next_launch=history.next_launch,
        managed_envelope_path=(
            producing_extractor.path
            if isinstance(producing_extractor, JsonEnvelopeExtractor)
            else None
        ),
        earlier_attempts=history.earlier,
        measured_gates=() if artifacts is None else artifacts.measured,
    )
    worker: contextlib.AbstractContextManager[tuple[str, Path] | None] = contextlib.nullcontext()
    if reader_generation_id is not None and (ctx.mlflow_query or ctx.wandb_query):
        worker = tracking_operation(current, reader_generation_id)
    with worker as process_slot:
        ctx.worker_process = process_slot
        result = extract_trial_result(
            experiment=reading,
            executed=ExecutedTrial(ctx, ProcessResult(0, False, -1, trainer_duration)),
            gates=gates,
            rereading=reader_generation_id is not None,
            deadline=deadline,
        )
    return result


class _FinishedTraining(NamedTuple):
    """A stale attempt's training whose trainer exited 0, with what recovery extracts its result from."""

    generation_id: str
    trial_dir: Path
    trainer_duration: float
    baseline: EvidenceBaseline


class _StaleSettlement(NamedTuple):
    """How a trial whose processes are gone settles."""

    state: RecoveredTrialState
    finished: _FinishedTraining | None
    failure: str | None
    refused: str | None
    #: The exit status and trainer time of a failure, as its lifecycle recorded them.
    return_code: int | None = None
    duration_seconds: float | None = None


def _stale_trial_settlement(
    trial: optuna.trial.FrozenTrial | optuna.Trial,
    outcome: _ParsedTrialOutcome | None,
    root: Path,
) -> _StaleSettlement:
    """Decide how a RUNNING trial whose processes are gone settles, in recovery or a live shutdown.

    :param optuna.trial.FrozenTrial | optuna.Trial trial: The trial, with the attributes its
        launch recorded.
    :param _ParsedTrialOutcome | None outcome: Its unique committed outcome, if any.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :raises ProcessCleanupUncertainError: The trial's lifecycle record is unreadable.
    :return _StaleSettlement: The state; when the trial recorded no outcome, the finished
        training to extract, the trainer's failure reason, and the warning that finished
        training was refused, which only a caller that settles the trial logs.
    """
    from phasesweep.engine.trial import _trainer_failure_reason
    from phasesweep.evidence.baseline import read_evidence_baseline

    if outcome is not None:
        if outcome.metric is not None:
            return _StaleSettlement("EVIDENCE_PENDING", None, None, None)
        state: RecoveredTrialState = "INTERRUPTED" if outcome.outcome == "interrupted" else "FAIL"
        return _StaleSettlement(state, None, None, None)
    interrupted = _StaleSettlement("INTERRUPTED", None, None, None)
    try:
        attempt_dir = _trial_attempt_dir(trial, root)
    except ValueError:
        return interrupted
    if attempt_dir is None:
        return interrupted
    try:
        lifecycle = _trial_lifecycle(trial, root)
    except ValueError as exc:
        raise ProcessCleanupUncertainError(str(exc), action=OperatorAction.RESTORE_TREE) from exc
    trial_dir = _recorded_trial_dir(trial, root)
    generation_id = trial.user_attrs.get(GENERATION_ID_ATTR)
    trainer_duration = _completed_trainer_duration(trial, lifecycle)
    if (
        trainer_duration is not None
        and trial_dir is not None
        and isinstance(generation_id, str)
        and generation_id
    ):
        try:
            baseline = read_evidence_baseline(attempt_dir)
        except ValueError as exc:
            # Launch writes it before the trainer starts; without it no value file can be shown
            # to be this attempt's own, so the training is not accepted and the trial reruns.
            refused = f"Attempt {attempt_dir.name} cannot be recovered as finished: {exc}"
            return _StaleSettlement("INTERRUPTED", None, None, refused)
        finished = _FinishedTraining(generation_id, trial_dir, trainer_duration, baseline)
        return _StaleSettlement("EVIDENCE_PENDING", finished, None, None)
    failure = _trainer_failure_reason(trial, lifecycle, attempt_dir)
    if failure is None:
        return interrupted
    if lifecycle is None:
        return _StaleSettlement("FAIL", None, failure, None)
    return _StaleSettlement(
        "FAIL", None, failure, None, lifecycle.return_code, lifecycle.duration_seconds
    )


def _recover_completed_trial(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    finished: _FinishedTraining,
    *,
    record: _AttemptRecord,
    current: Experiment,
    report: _PreflightCleanupReport,
) -> bool:
    """Settle a stale trial whose trainer finished, from its evidence read under its producing config.

    :param optuna.Study study: Owning study whose trial is still RUNNING.
    :param optuna.trial.FrozenTrial trial: Stale trial with retained trainer evidence.
    :param _FinishedTraining finished: The training :func:`_stale_trial_settlement` accepted.
    :param _AttemptRecord record: The trial's attempt.
    :param Experiment current: Recovery invocation supplying the artifact root, and the MLflow
        address and polling controls when it names a tracker.
    :param _PreflightCleanupReport report: Collector for evidence the tracker gave no answer
        about.
    :return bool: True once the trial is settled, False when shutdown or an unreadable tracker
        leaves extraction pending.
    :raises WinnerIntegrityError: The producing configuration snapshot is unavailable or invalid.
    :raises StudySchemaMismatchError: The study's recorded outcomes cannot be replayed to
        decide the verdict's abort.
    :raises StudyStorageUnavailableError: The extracted evidence or its outcome could not be
        recorded.
    :raises ProcessCleanupUncertainError: The attempt or a source the rerun continued records
        a malformed directory.
    """
    from phasesweep.engine.ledger import phase_studies_for
    from phasesweep.engine.trial import record_trial_result, result_verdict
    from phasesweep.engine.trial_dirs import (
        DirectoryHistory,
        directory_history,
        directory_launches,
        producing_attempts,
    )

    warn_deferred = partial(
        _warn_deferred_extraction,
        record.attempt_id,
        record.phase_name,
        trial.number,
        persistent=True,
    )
    if servicing_shutdown_signal() is not None:
        warn_deferred()
        return False
    if report.unreadable_tracker is not None:
        # This pass already found a tracker unreadable or the run's budget spent; keep the
        # training without spending another read's timeout on it.
        report.unreadable_evidence.setdefault(record.attempt_id, report.unreadable_tracker)
        warn_deferred()
        return False
    experiment = _load_generation_experiment(_experiment_dir(current), finished.generation_id)
    phase = experiment.phase(record.phase_name)
    active_trial = optuna.Trial(study, trial._trial_id)
    try:
        active_trial.set_user_attr(DURATION_ATTR, finished.trainer_duration)
        active_trial.set_user_attr(RETURN_CODE_ATTR, 0)
    except Exception as exc:
        raise _settlement_error(study, trial, "record its trainer exit", exc) from exc
    history = DirectoryHistory()
    if finished.baseline.reused:
        root = _experiment_dir(current)
        attempts = producing_attempts(phase_studies_for(study), root=root)
        launches = directory_launches(attempts, root, directory=finished.trial_dir)
        history = directory_history(
            launches,
            finished.trial_dir,
            {other.number: other for other in study.get_trials(deepcopy=False)},
            trial,
            attempts,
            attempt_id=record.attempt_id,
            baseline=finished.baseline,
        )
    try:
        result = read_finished_attempt(
            history,
            trial,
            record,
            producing=experiment,
            reading=experiment,
            gates=phase.gates,
            current=current,
            trainer_duration=finished.trainer_duration,
            baseline=finished.baseline,
        )
    except PhaseSweepShutdown:
        warn_deferred()
        raise
    if servicing_shutdown_signal() is not None:
        warn_deferred()
        return False
    verdict = result_verdict(result)
    if verdict is None:
        assert result.failure_reason is not None
        # No answer says nothing about the training; the pass refuses new work once it is done.
        report.unreadable_evidence[record.attempt_id] = result.failure_reason
        if report.unreadable_tracker is None:
            report.unreadable_tracker = result.failure_reason
        log.warning(
            PhaseWarning(
                record.phase_name,
                f"Completed orphan attempt {record.attempt_id} stays pending; its tracker could "
                f"not be read: {result.failure_reason}",
                trial=trial.number,
            )
        )
        warn_deferred()
        return False
    # A failure is committed, so finished training is never trained again.
    try:
        for key, value in record_trial_result(active_trial.user_attrs, result).items():
            active_trial.set_user_attr(key, value)
        _record_stale_trial_outcome(
            study,
            trial,
            verdict.outcome,
            metric=verdict.metric,
            cause=verdict.cause,
            policy=(phase, experiment),
        )
        if verdict.cause is not None:
            active_trial.set_user_attr(FAILURE_REASON_ATTR, verdict.cause)
    except (StudySchemaMismatchError, StudyStorageUnavailableError):
        raise
    except Exception as exc:
        raise _settlement_error(study, trial, "record its extracted result", exc) from exc
    _tell_recovered_trial(study, trial, verdict.metric, (phase, experiment), report=report)
    return True


def _settlement_error(
    study: optuna.Study, trial: optuna.trial.FrozenTrial, step: str, exc: Exception
) -> StudyStorageUnavailableError:
    """Refuse a recovery whose write to the study failed; the next recovery retries the trial.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: Trial being settled.
    :param str step: What could not be done, such as ``record its outcome``.
    :param Exception exc: The storage failure.
    :return StudyStorageUnavailableError: The refusal, for the caller to raise.
    """
    return StudyStorageUnavailableError(
        f"Recovery of trial {trial.number} in study {study.study_name!r} could not {step}: {exc}"
    )


def _tell_recovered_trial(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    metric: float | None,
    line: tuple[Phase, Experiment] | None,
    *,
    report: _PreflightCleanupReport,
) -> None:
    """Make a stale trial whose outcome is durable terminal, and print its trial line.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: Trial to settle.
    :param float | None metric: Accepted objective, or None to mark the trial FAIL.
    :param tuple[Phase, Experiment] | None line: The phase and configuration the trial line is
        printed under and a measurement's feasibility is judged by, or None to print none.
    :param _PreflightCleanupReport report: Collector for measurements committed by recovery.
    :raises StudyStorageUnavailableError: The cleanup record or terminal transition failed.
    """
    _record_cleanup_recovery(study, trial)
    try:
        if metric is None:
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        else:
            if line is not None:
                # Recovery tells through a plain sampler, so it stores what TPE's would.
                stored = study._storage.get_trial(trial._trial_id)
                for key, value in tpe_feasibility(*line, stored).items():
                    study._storage.set_trial_system_attr(trial._trial_id, key, value)
            study.tell(trial.number, metric)
            report.retained_results += 1
    except Exception as exc:
        raise _settlement_error(
            study, trial, "make it terminal after its processes were confirmed gone", exc
        ) from exc
    if line is None:
        return
    phase, producing = line
    try:
        settled = study._storage.get_trial(trial._trial_id)
        trials = study.get_trials(deepcopy=False)
    except Exception:
        # The settlement is committed; a line that cannot be read never undoes it.
        log.debug("Recovered trial %d settled; its line could not be read.", trial.number)
        return
    log_trial_line(
        producing,
        phase,
        settled,
        trials,
        len(_finished_trials(trials)),
        recovered=True,
        target=_trial_target(phase, trials),
    )


def _fail_stale_running_trial(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    *,
    record: _AttemptRecord | None,
    experiment: Experiment,
    report: _PreflightCleanupReport,
) -> bool:
    """Settle a resolved RUNNING trial from its recorded measurement, its finished trainer's evidence, or its verdict.

    :param optuna.Study study: Study containing ``trial``.
    :param optuna.trial.FrozenTrial trial: Stale RUNNING trial whose attempt
        can no longer leak a process.
    :param _AttemptRecord | None record: Attempt record for recovering completed evidence.
    :param Experiment experiment: Recovery invocation supplying the artifact root and MLflow polling controls.
    :param _PreflightCleanupReport report: Collector for pending evidence and recorded measurements.
    :return bool: True when recovery made the trial terminal, False while its evidence stays pending.
    :raises WinnerIntegrityError: Completed trainer evidence requires an unavailable or invalid producing snapshot.
    :raises TrialEvidenceMissingError: Evidence for a recorded measurement is missing or has changed.
    :raises TrackingTargetUnavailableError: The tracker gave no answer and no report collects it.
    :raises StudyStorageUnavailableError: The outcome, the recovery ledger, or
        the terminal state could not be recorded; the trial is left RUNNING
        rather than committed without its outcome.
    """
    trial, outcome, settlement = _read_stale_settlement(study, trial, _experiment_dir(experiment))
    if settlement.refused is not None:
        owner = _study_phase(study.study_name)
        log.warning(
            settlement.refused
            if owner is None
            else PhaseWarning(owner[1], settlement.refused, trial=trial.number)
        )
    if outcome is not None and outcome.metric is not None:
        from phasesweep.engine.evidence import _EvidenceVerification

        if record is None or record.generation_id is None or record.trial_dir is None:
            raise TrialEvidenceMissingError(
                f"Trial {trial.number} in study {study.study_name!r} has a recorded measurement but no producing attempt to verify."
            )
        producing = _load_generation_experiment(_experiment_dir(experiment), record.generation_id)
        try:
            _EvidenceVerification(producing, producing.phase(record.phase_name)).verify_trial(
                trial,
                record.trial_dir,
                record.generation_id,
                record.attempt_id,
                outcome.metric,
                subject=f"Phase {record.phase_name!r} trial {trial.number}",
                verify_digest=True,
            )
        except TrialEvidenceMissingError as exc:
            if exc.action is not OperatorAction.RESTORE_TREE:
                raise
            raise TrialEvidenceMissingError.rewrap(
                exc, str(exc), remediation=f"{operator_step(exc).rstrip('.')}, or {FRESH_STUDY}."
            ) from exc
        _tell_recovered_trial(
            study,
            trial,
            outcome.metric,
            (producing.phase(record.phase_name), producing),
            report=report,
        )
        return True
    if settlement.finished is not None:
        # The trial records the attempt every discovery source builds its record from.
        assert record is not None
        return _recover_completed_trial(
            study, trial, settlement.finished, record=record, current=experiment, report=report
        )
    line = _record_unfinished_trial_outcome(
        study, trial, outcome, settlement, record=record, experiment=experiment
    )
    _tell_recovered_trial(study, trial, None, line, report=report)
    return True


def _read_stale_settlement(
    study: optuna.Study, trial: optuna.trial.FrozenTrial, root: Path
) -> tuple[optuna.trial.FrozenTrial, _ParsedTrialOutcome | None, _StaleSettlement]:
    """Read a stale RUNNING trial's stored row and committed outcome, and decide how it settles.

    Only reads, so an inspecting recovery pass reaches the decision a confirmed one acts on.

    :param optuna.Study study: Study containing ``trial``.
    :param optuna.trial.FrozenTrial trial: The stale trial.
    :param Path root: The artifact root where the tree is now.
    :raises StudySchemaMismatchError: The study's recorded outcomes are invalid.
    :raises StudyStorageUnavailableError: The row or its outcome could not be read.
    :raises ProcessCleanupUncertainError: The trial's lifecycle record is unreadable.
    :return tuple[optuna.trial.FrozenTrial, _ParsedTrialOutcome | None, _StaleSettlement]: The
        stored trial, its committed outcome if any, and its settlement.
    """
    try:
        stored = study._storage.get_trial(trial._trial_id)
        outcome = _unique_trial_outcomes(study.study_name, study.get_trials(deepcopy=False)).get(
            stored.number
        )
    except StudySchemaMismatchError:
        raise
    except Exception as exc:
        raise _settlement_error(study, trial, "read its recorded outcome", exc) from exc
    return stored, outcome, _stale_trial_settlement(stored, outcome, root)


def _record_unfinished_trial_outcome(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    outcome: _ParsedTrialOutcome | None,
    settlement: _StaleSettlement,
    *,
    record: _AttemptRecord | None,
    experiment: Experiment,
) -> tuple[Phase, Experiment] | None:
    """Record a stale unmeasured trial as its trainer's failure under the producing phase, or as interrupted.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: Stale trial being settled.
    :param _ParsedTrialOutcome | None outcome: The outcome the trial already recorded, if any.
    :param _StaleSettlement settlement: Verdict and available duration from the checked lifecycle.
    :param _AttemptRecord | None record: Its attempt, whose directory holds the lifecycle record.
    :param Experiment experiment: Recovery invocation supplying the artifact root.
    :raises WinnerIntegrityError: A failure's producing configuration snapshot is unavailable.
    :raises StudySchemaMismatchError: The durable completion order is invalid.
    :raises StudyStorageUnavailableError: The verdict could not be recorded.
    :return tuple[Phase, Experiment] | None: For a failure, the phase and configuration its
        trial line is printed under; ``None`` for an interruption.
    """
    if record is None or settlement.state != "FAIL":
        if outcome is None:
            _record_stale_trial_outcome(study, trial)
        return None
    line = None
    code, seconds = settlement.return_code, settlement.duration_seconds
    if outcome is None:
        reason = settlement.failure
        assert reason is not None
        # The failure counts under its producing phase's policy, known only with its generation.
        if record.generation_id is not None:
            line = _producing_phase(record, experiment)
        _record_stale_trial_outcome(study, trial, "failure", cause=reason, policy=line)
        if FAILURE_REASON_ATTR not in trial.user_attrs:
            try:
                optuna.Trial(study, trial._trial_id).set_user_attr(FAILURE_REASON_ATTR, reason)
            except Exception as exc:
                raise _settlement_error(study, trial, "record its failure reason", exc) from exc
    elif outcome.outcome != "failure":
        return None
    elif DURATION_ATTR not in trial.user_attrs or RETURN_CODE_ATTR not in trial.user_attrs:
        # A committed verdict did not need the lifecycle to classify its outcome.
        with contextlib.suppress(ValueError):
            lifecycle = read_attempt_lifecycle(
                record.attempt_dir, expected_attempt_id=record.attempt_id
            )
            if lifecycle is not None:
                code, seconds = lifecycle.return_code, lifecycle.duration_seconds
    # As after a live launch, the exit status says whether the trainer failed by itself.
    for key, value in ((RETURN_CODE_ATTR, code), (DURATION_ATTR, seconds)):
        if value is None or key in trial.user_attrs:
            continue
        try:
            optuna.Trial(study, trial._trial_id).set_user_attr(key, value)
        except Exception as exc:
            raise _settlement_error(study, trial, "record how its trainer ended", exc) from exc
    if line is None:
        # Without a generation the line is printed under the current config, which may no
        # longer have the phase. The line never blocks the settlement.
        with contextlib.suppress(PhaseSweepError, StopIteration):
            line = _producing_phase(record, experiment)
    return line


def _producing_phase(record: _AttemptRecord, experiment: Experiment) -> tuple[Phase, Experiment]:
    """Return the configuration that produced an attempt, and its phase there.

    :param _AttemptRecord record: The attempt, naming its generation and phase.
    :param Experiment experiment: Recovery invocation supplying the artifact root.
    :raises WinnerIntegrityError: The generation's configuration snapshot is unavailable.
    :raises StopIteration: That configuration has no such phase.
    :return tuple[Phase, Experiment]: The phase and configuration, the invocation's own when
        the attempt names no generation.
    """
    producing = experiment
    if record.generation_id is not None:
        producing = _load_generation_experiment(_experiment_dir(experiment), record.generation_id)
    return producing.phase(record.phase_name), producing


def _cleanup_recovered_trial_numbers(study: optuna.Study) -> set[int]:
    """Return trial numbers already consumed as cleanup recovery evidence.

    :param optuna.Study study: Study containing the cleanup recovery ledger.
    :return set[int]: Valid non-negative trial numbers recorded in the ledger.
    """
    raw = study.user_attrs.get(CLEANUP_RECOVERED_TRIALS_ATTR)
    if not isinstance(raw, list):
        return set()
    return {value for value in raw if type(value) is int and value >= 0}


def _cleanup_uncertain_trials(
    study: optuna.Study, trials: Sequence[optuna.trial.FrozenTrial]
) -> list[optuna.trial.FrozenTrial]:
    """Return the terminal trials whose cleanup no recovery has confirmed yet.

    :param optuna.Study study: Study whose cleanup recovery ledger is read.
    :param Sequence[optuna.trial.FrozenTrial] trials: The study's trials.
    :return list[optuna.trial.FrozenTrial]: Finished trials outside the ledger for which
        :func:`_trial_requires_cleanup_recovery` holds, in study order.
    """
    uncertain = [
        trial
        for trial in trials
        if trial.state.is_finished() and _trial_requires_cleanup_recovery(trial)
    ]
    recovered = _cleanup_recovered_trial_numbers(study) if uncertain else set()
    return [trial for trial in uncertain if trial.number not in recovered]


def _record_cleanup_recovery(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    """Persist confirmed trial cleanup before retiring its other authorities.

    :param optuna.Study study: Study whose cleanup recovery ledger should be updated.
    :param optuna.trial.FrozenTrial trial: Trial whose cleanup evidence was consumed.
    :raises StudyStorageUnavailableError: The ledger could not be read or written; MCP cleanup
        uncertainty stays set rather than being cleared without consuming the
        trial evidence.
    """
    try:
        recovered = sorted(_cleanup_recovered_trial_numbers(study) | {trial.number})
        study.set_user_attr(CLEANUP_RECOVERED_TRIALS_ATTR, recovered)
    except Exception as exc:
        raise _settlement_error(study, trial, "record its confirmed cleanup", exc) from exc
