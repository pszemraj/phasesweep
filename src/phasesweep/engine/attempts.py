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
    DrawHistory,
    _study_phase,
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
    LEFT_NOTHING_TO_SCORE_ATTR,
    LOST_RUN_REASON_PREFIX,
    OVERRIDES_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_OUTCOME_ATTR,
    RecoveredTrialState,
    _completed_trainer_duration,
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
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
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
    read_stale_process_identity,
    stale_trial_process_decision,
)
from phasesweep.runtime.shutdown import PhaseSweepShutdown, servicing_shutdown_signal
from phasesweep.runtime.terminal import PhaseWarning, plural

if TYPE_CHECKING:
    from phasesweep.engine.trial import TrialResult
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
    uncertain_attempt_ids: set[str] = field(default_factory=set)
    unreceipted_attempt_ids: set[str] = field(default_factory=set)
    """Recovered tracking operations whose cleanup receipt could not be written."""
    unreadable_evidence: dict[str, str] = field(default_factory=dict)
    """Completed attempts left RUNNING because their tracker gave no answer, each with its
    failure."""
    target_refusal: TrackingTargetUnavailableError | None = None
    """The MLflow target check's refusal that left such an attempt pending, with its step."""
    unreadable_tracker: str | None = None
    """First reason a tracker cannot be read in this pass: an extraction's failure, or the run
    that just stopped on an unreadable tracker or a spent wallclock budget. Once set, later
    extractions in the pass skip their read, so an outage costs one read and a spent budget
    none."""
    error: BaseException | None = None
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


def pending_evidence_text(pending: Mapping[str, str]) -> str:
    """Say that completed training waits for its tracker to answer, in a run and in recovery.

    :param Mapping[str, str] pending: Pending attempts mapped to their tracker failure.
    :return str: The count, the first failure and what the next run does.
    """
    first = next(iter(pending.values())).rstrip(".")
    result, them = ("its result", "it") if len(pending) == 1 else ("their results", "them")
    return (
        f"{plural(len(pending), 'trial')} finished training, but {result} could not be read: "
        f"{first}. The next run reads {them} without retraining."
    )


def _pending_evidence_refusal(
    pending: Mapping[str, str], refusal: TrackingTargetUnavailableError | None = None
) -> TrackingTargetUnavailableError:
    """Refuse new work while completed training waits for its tracker to answer.

    :param Mapping[str, str] pending: Pending attempts mapped to their tracker failure.
    :param TrackingTargetUnavailableError | None refusal: The target check's refusal behind the
        failure, whose action and step the refusal keeps, defaults to None.
    :return TrackingTargetUnavailableError: Refusal naming the count and the first failure.
    """
    text = pending_evidence_text(pending)
    if refusal is None:
        return tracker_unreadable(text)
    return TrackingTargetUnavailableError.rewrap(refusal, text)


def _active_attempt_persistence_error(path: Path, exc: Exception) -> ActiveAttemptPersistenceError:
    """Refuse a launch whose attempt record could not be written.

    :param Path path: Where the write failed.
    :param Exception exc: The write failure, whose text names the OS error.
    :return ActiveAttemptPersistenceError: Error raised before any trainer starts.
    """
    return ActiveAttemptPersistenceError(f"Could not write {path}: {exc}. No trainer was started.")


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
            raise ValueError(f"its {ATTEMPT_ID_ATTR} is missing or invalid ({attempt_id!r})")
    except ValueError as exc:
        raise ProcessCleanupUncertainError(
            f"Trial {trial.number} of phase {phase_name!r} has a damaged record: {exc}.",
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
    """Read the tracking operations whose cleanup was confirmed, skipping damaged receipts, which prove nothing.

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
        except (OSError, ValueError):
            continue
        generation_id = path.parent.parent.name
        if (
            set(payload) == {"schema_version", "operation_id", "generation_id", "cleanup_confirmed"}
            and payload["operation_id"] == path.stem
            and payload["generation_id"] == generation_id
            and payload["cleanup_confirmed"] is True
        ):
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
        raise _active_attempt_persistence_error(entry_path, exc) from exc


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


def _unusable_entry_error(entry_path: Path, problem: str) -> ProcessCleanupUncertainError:
    """Refuse recovery over a registry entry it cannot use.

    :param Path entry_path: Registry entry that recovery cannot use.
    :param str problem: What is wrong with the entry.
    :return ProcessCleanupUncertainError: Error routed to restoring the tree.
    """
    return ProcessCleanupUncertainError(
        f"{entry_path} cannot be read: {problem}, so the processes it records cannot be checked.",
        action=OperatorAction.RESTORE_TREE,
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
        raise _unusable_entry_error(entry_path, str(exc)) from exc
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
        recorded_dir = Path(json_required(payload["trial_dir"], str, label="trial_dir"))
        # The directory's phase and the attempt ID become path components under the current tree.
        if (
            not attempt_dir
            or not recorded_dir.name
            or not SAFE_NAME_PATTERN.fullmatch(recorded_dir.parent.name)
            or not SAFE_NAME_PATTERN.fullmatch(phase)
            or not SAFE_NAME_PATTERN.fullmatch(attempt_id)
        ):
            raise ValueError
        # A phase that goes on from its trials under a former name trains in that name's directory.
        phase_dir = _phase_dir(experiment, recorded_dir.parent.name)
        return _RegisteredAttempt(
            _AttemptRecord(
                attempt_id,
                _attempt_dir(phase_dir, attempt_id),
                phase_dir / recorded_dir.name,
                generation_id,
                phase,
                json_required(payload["trial_number"], int, label="trial_number"),
            ),
            json_required(payload["study_name"], str, label="study_name"),
        )
    except (KeyError, ValueError) as exc:
        raise _unusable_entry_error(entry_path, "a field is missing or invalid") from exc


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
        _outcome_with_abort,
        _recorded_outcome_sequence,
    )

    try:
        # The stored trial holds the constraint values the caller recorded after ``trial``.
        stored = study._storage.get_trial(trial._trial_id)
        if _parsed_trial_outcome(stored.user_attrs.get(TRIAL_OUTCOME_ATTR)) is not None:
            _recorded_outcome_sequence(study)
            return
        if outcome == "interrupted" and cause is None:
            cause = "the run ended while this trial was running"
        if policy is not None:
            policy_phase, producing = policy
            payload = _outcome_with_abort(
                policy_phase, producing, study, stored, outcome, metric=metric, cause=cause
            )
        else:
            payload = _trial_outcome_payload(
                _recorded_outcome_sequence(study) + 1, outcome, metric=metric, cause=cause
            )
        optuna.Trial(study, trial._trial_id).set_user_attr(TRIAL_OUTCOME_ATTR, payload)
    except StudySchemaMismatchError:
        raise
    except Exception as exc:
        raise _settlement_error(study, trial, exc) from exc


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
    launched: bool,
    confirm: bool,
    experiment: Experiment,
    report: _PreflightCleanupReport,
) -> bool:
    """Resolve a stale trial's attempt, then confirm a terminal trial's cleanup or settle a RUNNING one, for the registry and study scans alike.

    :param optuna.Study study: Study containing ``trial``.
    :param optuna.trial.FrozenTrial trial: A RUNNING trial, or a cleanup-uncertain terminal one.
    :param _AttemptRecord | None record: The trial's attempt, ``None`` when it recorded none.
    :param bool terminal: Whether ``trial`` is terminal.
    :param bool launched: Whether the attempt may have started a process to resolve.
    :param bool confirm: Clean the process group and settle the trial; False only inspects.
    :param Experiment experiment: Recovery invocation supplying the artifact root.
    :param _PreflightCleanupReport report: Collector of preview messages, uncertain attempts and counts.
    :raises ProcessCleanupUncertainError: The process could not be proven gone.
    :raises StudyStorageUnavailableError: A settlement could not be recorded.
    :return bool: Whether the trial was settled, or would be; False while its finished training
        awaits extraction.
    """
    if record is not None and launched:
        try:
            _resolve_attempt(
                record,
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
            raise _settlement_error(study, trial, exc) from exc
        if not _fail_stale_running_trial(
            study, trial, record=record, experiment=experiment, report=report
        ):
            return False
    elif not terminal:
        # Refuses a damaged record here, as the confirmed pass would.
        _read_stale_settlement(study, trial, _experiment_dir(experiment))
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
        or for a tracking operation; ``"terminal"`` when nothing needed to change; or
        ``"pending"`` when completed training awaits extraction, which keeps the entry for retry.
    :raises StudySchemaMismatchError: The registry and trial record conflicting generation
        identities, or the ledger holds unsupported PhaseSweep study state.
    :raises ProcessCleanupUncertainError: The process could not be proven gone, or a terminal
        trial lacks the identity needed to attribute confirmed cleanup to the attempt.
    :raises StudyStorageUnavailableError: The journal could not be read, before any process is
        signalled, or a settlement could not be recorded.
    """
    # The entry alone identifies the attempt, so it resolves even when the producing phase has
    # left the config.
    record = entry.record
    if not record.attempt_dir.is_dir():
        raise ProcessCleanupUncertainError(
            f"{_attempt_subject(record)}: its attempt record {record.attempt_dir} is missing, so "
            "its processes cannot be checked.",
            action=OperatorAction.RESTORE_TREE,
        )
    study: optuna.Study | None = None
    trial: optuna.trial.FrozenTrial | None = None
    journal = storage_locator(experiment.resolved_storage)
    # An in-memory study dies with its orchestrator, whose own reconciliation settles it.
    if confirm and entry.study_name is not None and journal is not None:
        # Read before the attempt is resolved: a live trainer is signalled only once its own
        # ledger can record the interruption.
        study = open_registry_study(journal, entry.study_name)
        trials = [] if study is None else study.get_trials(deepcopy=False)
        trial = next((t for t in trials if t.number == record.trial_number), None)
    stored_attempt_id = None if trial is None else trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if stored_attempt_id is not None and stored_attempt_id != record.attempt_id:
        # A missing id can follow registration before attrs; a conflicting id names another attempt.
        trial = None
    stored_generation_id = None if trial is None else trial.user_attrs.get(GENERATION_ID_ATTR)
    if trial is not None and stored_generation_id not in (None, record.generation_id):
        raise StudySchemaMismatchError(
            f"{_attempt_subject(record)} has a damaged record: its generation is "
            f"{stored_generation_id!r}, but {entry_path} names {record.generation_id!r}."
        )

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
                launched=True,
                confirm=True,
                experiment=experiment,
                report=report,
            )
            return "pending" if not settled else "recovered" if terminal else "reaped"

    # No trial of this entry is RUNNING or awaits its cleanup, so none can record an interruption.
    _resolve_attempt(record, confirm=confirm, inspection_messages=report.inspection_messages)
    if not confirm:
        return "inspected"
    if entry.study_name is None:
        return "recovered"
    if study is None or trial is None:
        return "terminal"
    recovered = trial.number in _cleanup_recovered_trial_numbers(study)
    if trial.state.is_finished() and (recovered or _trial_requires_cleanup_recovery(trial)):
        if stored_attempt_id is None or stored_generation_id is None:
            raise ProcessCleanupUncertainError(
                f"{_attempt_subject(record)} has a damaged record: its attempt or generation is "
                "missing.",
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
                log.debug(
                    "Could not record the cleanup receipt for tracking operation %s: %s. "
                    "Its registry entry is retained for a later pass.",
                    attempt_id,
                    exc,
                )
            else:
                report.unreceipted_attempt_ids.discard(attempt_id)
        if (
            outcome != "pending"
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


def _attempt_subject(record: _AttemptRecord) -> str:
    """Name an attempt in the refusals and preview lines of its recovery.

    :param _AttemptRecord record: The attempt.
    :return str: Such as ``Trial 3 of phase 'lr'``, or the run of a tracking operation.
    """
    if record.trial_number is None:
        return f"A tracker worker of run {record.generation_id}"
    return f"Trial {record.trial_number} of phase {record.phase_name!r}"


def _resolve_attempt(
    record: _AttemptRecord,
    *,
    confirm: bool,
    terminal: bool = False,
    before_terminate: Callable[[], None] | None = None,
    inspection_messages: dict[_AttemptRecord, str] | None = None,
) -> None:
    """Inspect or clean one attempt using its durable lifecycle and process identity.

    :param _AttemptRecord record: Attempt identity and evidence directory to resolve.
    :param bool confirm: Clean the process group; False validates evidence without signalling.
    :param bool terminal: The attempt's trial is terminal, its run having recorded its cleanup
        as unconfirmed, defaults to False. That record outranks a lifecycle claim of exit, so
        only a launch that provably started no process settles without a valid identity.
    :param Callable[[], None] | None before_terminate: Preserve the owning trainer outcome before directly terminating a live group.
    :param dict[_AttemptRecord, str] | None inspection_messages: Collect one preview message per attempt instead of logging immediately.
    :raises ProcessCleanupUncertainError: Invalid or mismatched lifecycle/identity,
        or unconfirmed process cleanup.
    :raises StudyStorageUnavailableError: Recovery intent could not be recorded durably before signalling.
    """
    subject = _attempt_subject(record)

    def report(decision: str, *, level: int = logging.INFO) -> None:
        """Log a decision under the attempt's phase and trial, or collect it for a preview.

        :param str decision: What became, or would become, of the attempt's processes.
        :param int level: Level a real run logs it at; only a process group this pass stopped
            warns, since one already gone is routine after an interruption.
        """
        if inspection_messages is None:
            log.log(level, PhaseWarning(record.phase_name, decision, trial=record.trial_number))
        else:
            inspection_messages[record] = f"{subject}: {decision}."

    def unreadable(exc: ValueError) -> ProcessCleanupUncertainError:
        """Refuse an attempt whose process record cannot be read.

        :param ValueError exc: The reader's error, which names the file.
        :return ProcessCleanupUncertainError: The refusal, for the caller to raise.
        """
        return ProcessCleanupUncertainError(
            f"{subject}: {exc}, so its processes cannot be checked.",
            action=OperatorAction.RESTORE_TREE,
        )

    def read_lifecycle() -> AttemptLifecycle | None:
        """Read this attempt's current lifecycle, refusing a damaged record."""
        try:
            return read_attempt_lifecycle(record.attempt_dir, expected_attempt_id=record.attempt_id)
        except ValueError as exc:
            raise unreadable(exc) from exc

    resolution = _attempt_process_resolution(record.attempt_dir, read_lifecycle())
    if resolution in {"payload_withheld", "allocated"} or (resolution == "exited" and not terminal):
        report("its processes are gone")
        return
    try:
        identity = read_stale_process_identity(
            record.attempt_dir, expected_attempt_id=record.attempt_id
        )
    except ValueError as exc:
        raise unreadable(exc) from exc
    if not confirm:
        action = stale_trial_process_decision(identity, subject=subject).action
        if action == "gone":
            report("its processes are gone")
        elif action == "refuse":
            report(f"process group {identity.pgid} cannot be checked")
        else:
            # Only a live guardian records how its trainer ends, and only a RUNNING trial, which
            # has an interruption to record, still waits for a result.
            kept = action == "guardian" and before_terminate is not None
            report(
                f"its processes are still running (process group {identity.pgid}); "
                f"--confirm stops them{', but its result is kept if it finishes first' * kept}"
            )
        return
    terminated = False
    guardian_settled = False

    def confirm_guardian_exit() -> bool:
        """Read the verified guardian's final verdict before claiming cleanup."""
        nonlocal guardian_settled, terminated
        lifecycle = read_lifecycle()
        if (
            lifecycle is None
            or lifecycle.state != "exited"
            or lifecycle.cleanup_confirmed is not True
            or lifecycle.duration_seconds is None
        ):
            return False
        guardian_settled = True
        # The request can find the trainer already finished, which only the guardian knows.
        terminated = lifecycle.ended_by == "cancelled"
        return True

    def record_termination() -> None:
        """Preserve interruption intent before marking the group for termination."""
        nonlocal terminated
        if before_terminate is not None:
            before_terminate()
        terminated = True

    if not cleanup_stale_trial_process(
        identity,
        subject=subject,
        before_terminate=record_termination,
        guardian_completed=confirm_guardian_exit,
    ):
        raise ProcessCleanupUncertainError(
            f"{subject}: process group {identity.pgid} could not be confirmed gone."
        )
    if not guardian_settled:
        # Recovery cleaned the group itself, with no guardian verdict to keep: it stopped the
        # attempt, or found it already gone without knowing how it ended. Either way it reruns.
        _record_attempt_exited(
            record.attempt_dir, attempt_id=record.attempt_id, ended_by="cancelled"
        )
    if terminated:
        report(f"process group {identity.pgid} was stopped", level=logging.WARNING)
    else:
        report(f"process group {identity.pgid} is gone")


class GateMeasurement(NamedTuple):
    """A trial's gate verdicts belong to the definitions of the study that recorded them."""

    trial: optuna.trial.FrozenTrial
    definitions: Sequence[Gate]
    original: bool


class ArtifactGateVerdicts(NamedTuple):
    """A reading's artifact gates for a finished attempt whose trial directory is gone."""

    #: Gates decided by an exact verdict or a stronger check that passed.
    measured: tuple[tuple[Gate, GateResult], ...]
    #: Gates the measurement never judged whose artifact is gone with the trial directory,
    #: which fail.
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


def _gate_key(gate: Gate) -> tuple[Gate, type[object]]:
    """Match the evaluator's numeric equality, including signed zero and JSON scalar types."""
    from phasesweep.evidence.models import JsonEqualsGate

    return gate, type(gate.value) if isinstance(gate, JsonEqualsGate) else type(None)


def recorded_artifact_gates(
    measurements: Sequence[GateMeasurement],
) -> dict[tuple[Gate, type[object]], GateResult]:
    """Collect the verdicts that will stand in for artifacts after pruning.

    :param Sequence[GateMeasurement] measurements: Readings of one physical attempt.
    :return dict: Original verdicts followed by passes on gates only later readings checked.
    """
    from phasesweep.evidence.baseline import artifact_path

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
                judged.setdefault(_gate_key(gate), result)
    return judged


def _implied_artifact_verdict(
    wanted: Gate, judged: Mapping[tuple[Gate, type[object]], GateResult]
) -> GateResult | None:
    """Prove a gate from passed checks of the same artifact.

    :param Gate wanted: The gate to decide for this reading.
    :param Mapping judged: Recorded verdicts for one physical attempt.
    :return GateResult | None: The proven pass and its supporting details, if any.
    """
    from phasesweep.evidence.evaluation import GateResult
    from phasesweep.evidence.models import ArtifactSizeGate, RequiredFileGate, Sha256Gate

    if isinstance(wanted, ArtifactSizeGate):
        artifact = (wanted.path, wanted.source, wanted.key)
        minimum, maximum = wanted.min_bytes or 0, wanted.max_bytes
    elif isinstance(wanted, RequiredFileGate):
        artifact = (wanted.path, "file", None)
        minimum, maximum = 0, None
    else:
        return None

    lower = upper = None
    for (checked, _), result in judged.items():
        if not result.passed:
            continue
        if (
            isinstance(checked, ArtifactSizeGate)
            and (checked.path, checked.source, checked.key) == artifact
        ):
            checked_min, checked_max = checked.min_bytes or 0, checked.max_bytes
        elif (
            isinstance(checked, RequiredFileGate | Sha256Gate)
            and (checked.path, "file", None) == artifact
        ):
            checked_min, checked_max = 0, None
        else:
            continue
        enough = checked_min >= minimum
        small = maximum is None or (checked_max is not None and checked_max <= maximum)
        if enough and small:
            return GateResult(wanted.type, True, result.detail)
        if enough:
            lower = lower or result
        if small:
            upper = upper or result
    if lower is None or upper is None:
        return None
    detail = lower.detail
    if upper.detail != detail:
        detail = f"{detail}, {upper.detail}"
    return GateResult(wanted.type, True, detail)


def artifact_gate_verdicts(
    record: _AttemptRecord,
    *,
    gates: Sequence[Gate],
    measurements: Sequence[GateMeasurement],
) -> ArtifactGateVerdicts | None:
    """Find the verdicts that stand once an attempt's trial directory is gone.

    Gates with retained files are read again. Otherwise the original measurement stands. A later
    reading can supply a missing pass, but a failed re-read may itself have run after pruning and
    says nothing about the original artifact. Only a gate without an exact verdict can
    use bounds proved by passing checks of the same artifact.

    :param _AttemptRecord record: The attempt, with its trial directory.
    :param Sequence[Gate] gates: The gates of the current reading.
    :param Sequence[GateMeasurement] measurements: Rows for this physical attempt.
    :raises PhaseSweepError: The trial directory path could not be inspected.
    :raises OSError: The attempt's retained copies could not be inspected.
    :return ArtifactGateVerdicts | None: The recorded verdicts that stand and the gates the
        missing directory fails, or ``None`` while the directory stands or when no gate tests a
        trainer artifact.
    """
    from phasesweep.engine.trial_dirs import _unavailable_trial_directory
    from phasesweep.evidence.baseline import artifact_path
    from phasesweep.evidence.evaluation import retained_evidence_files
    from phasesweep.evidence.models import ArtifactSizeGate

    artifacts = [(gate, path) for gate in gates if (path := artifact_path(gate)) is not None]
    if not artifacts or record.trial_dir is None:
        return None
    if _unavailable_trial_directory(record.trial_dir) is None:
        return None

    judged = recorded_artifact_gates(measurements)
    measured: list[tuple[Gate, GateResult]] = []
    untested: list[Gate] = []
    for gate, path in artifacts:
        directory = isinstance(gate, ArtifactSizeGate) and gate.source == "directory"
        if not directory and retained_evidence_files(record.attempt_dir, path):
            continue
        verdict = judged.get(_gate_key(gate))
        if verdict is None:
            verdict = _implied_artifact_verdict(gate, judged)
        if verdict is not None:
            measured.append((gate, verdict))
        else:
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
    earlier_attempts: tuple[tuple[str, str], ...],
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

    :param tuple[tuple[str, str], ...] earlier_attempts: ``(generation_id, attempt_id)`` of the
        attempts that trained in its directory before it, oldest first.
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
    :return TrialResult: The extraction result. A finished trial left nothing to score only
        when its launch or recovery found that too.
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
            f"{_attempt_subject(record)} has a damaged record: it names no trial directory or "
            "generation."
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
            f"{_attempt_subject(record)} has a damaged record: its trainer input or overrides are "
            "missing."
        )
    if measurements is None:
        measurements = [GateMeasurement(trial, producing.phase(record.phase_name).gates, True)]
    artifacts = artifact_gate_verdicts(record, gates=gates, measurements=measurements)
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
        managed_envelope_path=(
            producing_extractor.path
            if isinstance(producing_extractor, JsonEnvelopeExtractor)
            else None
        ),
        earlier_attempts=earlier_attempts,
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
            deadline=deadline,
        )
    if trial.state.is_finished() and trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is not True:
        # Evidence that is gone, or that only this reading asks for, owes no training.
        result.nothing_to_score = False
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
            refused = (
                f"finished training, but its start record is damaged ({exc}), so it runs again."
            )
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


def lost_mlflow_run(
    earlier_attempts: tuple[tuple[str, str], ...],
    record: _AttemptRecord,
    generation_id: str,
    *,
    reading: Experiment,
    gates: list[Gate],
    current: Experiment,
) -> str | None:
    """Say why a finished attempt's result can no longer be read, if the study's own store lacks its MLflow run.

    Asked only once a read got no answer, since evidence kept from an earlier read needs no tracker.
    No later read can find that run: its store was given up with ``sync-tracking --new-store``, or
    the run was removed from it for good. A store served by mistake is refused by the check.

    :param tuple[tuple[str, str], ...] earlier_attempts: ``(generation_id, attempt_id)`` of the
        attempts that trained in its directory before it, oldest first.
    :param _AttemptRecord record: The attempt.
    :param str generation_id: The generation that launched it.
    :param Experiment reading: The configuration whose evidence is wanted.
    :param list[Gate] gates: The gates that evidence has to pass.
    :param Experiment current: This invocation's configuration.
    :raises TrackingTargetUnavailableError: The target check refused the store or got no answer.
    :return str | None: The reason, or ``None`` when the result can still be read, needs no MLflow
        run, or ``current`` names no MLflow target to ask.
    """
    from phasesweep.engine.trial import _environment_identity
    from phasesweep.evidence.mlflow import compile_query
    from phasesweep.tracking.session import gone_runs

    if current.mlflow is None or compile_query(reading, gates) is None:
        return None
    environment = _environment_identity(
        current, current.phases[0].name, require_wandb_online=False
    ).values
    try:
        gone = gone_runs(
            current,
            [*earlier_attempts, (generation_id, record.attempt_id)],
            generation_id=generation_id,
            environment=environment,
            deadline=None,
        )
    except (OSError, ValueError):
        # A damaged local binding is for the read to judge.
        return None
    return f"{LOST_RUN_REASON_PREFIX}{gone[0]}, which no longer exists" if gone else None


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

    A result that went with its MLflow run is interrupted, so its configuration trains again.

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
    from phasesweep.engine.ledger import experiment_studies_for
    from phasesweep.engine.trial import (
        ResultVerdict,
        TrialResult,
        record_trial_result,
        result_verdict,
    )
    from phasesweep.engine.trial_dirs import (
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
        raise _settlement_error(study, trial, exc) from exc
    earlier_attempts: tuple[tuple[str, str], ...] = ()
    if finished.baseline.reused:
        root = _experiment_dir(current)
        attempts = producing_attempts(experiment_studies_for(study), root=root)
        launches = directory_launches(attempts, root, directory=finished.trial_dir)
        earlier_attempts = directory_history(
            launches,
            finished.trial_dir,
            {other.number: other for other in study.get_trials(deepcopy=False)},
            trial,
            attempts,
            attempt_id=record.attempt_id,
        )
    result = TrialResult(None, {}, 0, finished.trainer_duration)
    verdict: ResultVerdict | None = None
    try:
        result = read_finished_attempt(
            earlier_attempts,
            trial,
            record,
            producing=experiment,
            reading=experiment,
            gates=phase.gates,
            current=current,
            trainer_duration=finished.trainer_duration,
            baseline=finished.baseline,
        )
        verdict = result_verdict(result, study)
        if verdict is None:
            lost = lost_mlflow_run(
                earlier_attempts,
                record,
                finished.generation_id,
                reading=experiment,
                gates=phase.gates,
                current=current,
            )
            if lost is not None:
                verdict = ResultVerdict("interrupted", None, lost)
    except TrackingTargetUnavailableError as exc:
        report.target_refusal = exc
        result.failure_reason = str(exc)
    except PhaseSweepShutdown:
        warn_deferred()
        raise
    if servicing_shutdown_signal() is not None:
        warn_deferred()
        return False
    if verdict is None:
        assert result.failure_reason is not None
        # No answer says nothing about the training; the pass refuses new work once it is done.
        report.unreadable_evidence[record.attempt_id] = result.failure_reason
        if report.unreadable_tracker is None:
            report.unreadable_tracker = result.failure_reason
        return False
    # A failure is committed, so finished training is never trained again.
    try:
        for key, value in record_trial_result(
            active_trial.user_attrs,
            result,
            trial_dir=finished.trial_dir,
            attempt_id=record.attempt_id,
        ).items():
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
        raise _settlement_error(study, trial, exc) from exc
    _tell_recovered_trial(study, trial, verdict.metric, (phase, experiment))
    return True


def _settlement_error(
    study: optuna.Study, trial: optuna.trial.FrozenTrial, exc: Exception
) -> StudyStorageUnavailableError:
    """Refuse a recovery whose read or write of the study failed; the next one retries the trial.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: Trial being settled.
    :param Exception exc: The storage failure.
    :return StudyStorageUnavailableError: The refusal, for the caller to raise.
    """
    return StudyStorageUnavailableError(
        f"{_trial_subject(study, trial)} could not be recorded: {str(exc).rstrip('.')}. The next "
        "run recovers it."
    )


def _trial_subject(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> str:
    """Name a trial as :func:`_attempt_subject` does, by its study when that names no phase.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: The trial.
    :return str: Such as ``Trial 3 of phase 'lr'``.
    """
    owner = _study_phase(study.study_name)
    where = f"study {study.study_name!r}" if owner is None else f"phase {owner[1]!r}"
    return f"Trial {trial.number} of {where}"


def _tell_recovered_trial(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    metric: float | None,
    line: tuple[Phase, Experiment] | None,
) -> None:
    """Make a stale trial whose outcome is durable terminal, and print its trial line.

    :param optuna.Study study: Owning study.
    :param optuna.trial.FrozenTrial trial: Trial to settle.
    :param float | None metric: Accepted objective, or None to mark the trial FAIL.
    :param tuple[Phase, Experiment] | None line: The phase and configuration the trial line is
        printed under and a measurement's feasibility is judged by, or None to print none.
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
    except Exception as exc:
        raise _settlement_error(study, trial, exc) from exc
    if line is None:
        return
    phase, producing = line
    try:
        settled = study._storage.get_trial(trial._trial_id)
        trials = study.get_trials(deepcopy=False)
    except Exception:
        # The settlement is committed; a line that cannot be read never undoes it.
        return
    draws = DrawHistory(trials)
    log_trial_line(
        producing,
        phase,
        settled,
        trials,
        len(draws.finished),
        recovered=True,
        target=draws.target(phase),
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
    :param _PreflightCleanupReport report: Collector for pending evidence.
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
            f"{_trial_subject(study, trial)} {settlement.refused}"
            if owner is None
            else PhaseWarning(owner[1], settlement.refused, trial=trial.number)
        )
    if outcome is not None and outcome.metric is not None:
        from phasesweep.engine.evidence import _EvidenceVerification

        if record is None or record.generation_id is None or record.trial_dir is None:
            raise TrialEvidenceMissingError(
                f"{_trial_subject(study, trial)} has a damaged record: it has a result but no "
                "attempt that produced it."
            )
        producing = _load_generation_experiment(_experiment_dir(experiment), record.generation_id)
        _EvidenceVerification(producing, producing.phase(record.phase_name)).verify_trial(
            trial,
            record.trial_dir,
            record.generation_id,
            record.attempt_id,
            outcome.metric,
            subject=_attempt_subject(record),
            verify_digest=True,
        )
        _tell_recovered_trial(
            study,
            trial,
            outcome.metric,
            (producing.phase(record.phase_name), producing),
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
    _tell_recovered_trial(study, trial, None, line)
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
        raise _settlement_error(study, trial, exc) from exc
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
                raise _settlement_error(study, trial, exc) from exc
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
            raise _settlement_error(study, trial, exc) from exc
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
        raise _settlement_error(study, trial, exc) from exc
