"""Save, then send, the records that mirror a sweep's outcomes onto its MLflow runs."""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from phasesweep.engine.errors import (
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    TrackingSyncRefusedError,
    TrackingTargetUnavailableError,
    WinnerIntegrityError,
)
from phasesweep.errors import (
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    operator_step,
    uncounted_records,
)
from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION
from phasesweep.runtime.json import JsonObject, json_object, json_path
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    servicing_shutdown_signal,
    signal_handler_scope,
)
from phasesweep.runtime.terminal import REPORT_LOGGER, PhaseWarning, ReportText, plural
from phasesweep.tracking.mlflow import OperationRejectedError, read_projection
from phasesweep.tracking.projections import (
    _accepted_projection,
    _projection,
    _unaccepted_projection,
)
from phasesweep.tracking.records import (
    OUTCOME_TAG,
    WINNER_GENERATION_TAG_PREFIX,
    WINNER_TAG,
    validate_binding,
)
from phasesweep.tracking.session import (
    BINDING_FILE,
    DELIVERY_DIR,
    GENERATION_BINDING_FILE,
    PENDING_GENERATION_BINDING_FILE,
    SOURCE_FILE,
    SUMMARY_RECORD,
    SYNC_TRACKING_STEP,
    DeliveryTally,
    absent_runs,
    attempt_tracking_dir,
    attempt_tracking_records,
    call_tracking,
    count_text,
    delivery_record_path,
    gave_no_answer,
    give_up_store,
    pending_creation_records,
    prepare_generation,
    read_binding,
    read_inherits,
    read_record,
    record_generation,
    require_tracking_target,
    resolve_pending_creations,
    send_pending_text,
    summary_binding_path,
    tracking_root,
    write_record,
)

if TYPE_CHECKING:
    from optuna.trial import FrozenTrial

    from phasesweep.config.models import Experiment
    from phasesweep.engine.generation import _RecordedGeneration
    from phasesweep.engine.ledger import ValidatedLedger
    from phasesweep.engine.publication import ValidatedPublication
    from phasesweep.engine.repeats import RepeatsRecord
    from phasesweep.tracking.records import DeliveryRecord, Projection, PublishAction, RunBinding

log = logging.getLogger(__name__)
# Lines the console shows as the run's own report, not as warnings.
report = logging.getLogger(REPORT_LOGGER)


class _Delivery(NamedTuple):
    """The fields of a delivery record that sending and counting read, each checked."""

    record: JsonObject
    """The whole record, written back with its new state once delivered or dropped."""
    state: str
    """``pending``, ``delivered``, or ``dropped`` once its run is gone for good."""
    generation_id: str
    binding: JsonObject
    projection: JsonObject
    finish: str | None
    timestamp: int
    """The projection's metric timestamp, in milliseconds."""

    @property
    def pending(self) -> bool:
        """Return whether the record is still to be sent."""
        return self.state == "pending"

    @property
    def delivered(self) -> bool:
        """Return whether MLflow accepted the record, or its run already showed it."""
        return self.state == "delivered"


def _read_delivery(path: Path) -> _Delivery:
    """Read a delivery record and check every field delivery reads.

    :param Path path: Delivery record under ``tracking/<generation>/delivery``.
    :raises OSError: The record cannot be read.
    :raises ValueError: The record is not in the current format or has a malformed field.
    :return _Delivery: The record and its checked fields.
    """
    record = read_record(path)
    state, generation_id, finish = (record.get(k) for k in ("state", "generation_id", "finish"))
    binding, projection = record.get("binding"), record.get("projection")
    timestamp = projection.get("timestamp") if isinstance(projection, dict) else None
    bad = next(
        (
            key
            for key, ok in (
                ("state", state in ("pending", "delivered", "dropped")),
                ("generation_id", generation_id == record_generation(path)),
                ("finish", finish is None or isinstance(finish, str)),
                ("binding", isinstance(binding, dict)),
                ("projection", type(timestamp) is int),
            )
            if not ok
        ),
        None,
    )
    if bad is not None:
        raise ValueError(f"MLflow delivery record {path} has a malformed {bad!r}.")
    assert isinstance(generation_id, str) and isinstance(timestamp, int)
    assert isinstance(state, str) and (finish is None or isinstance(finish, str))
    return _Delivery(
        record,
        state,
        generation_id,
        json_object(binding),
        json_object(projection),
        finish,
        timestamp,
    )


def _send(
    experiment: Experiment,
    paths: list[Path],
    environment: Mapping[str, str],
    *,
    worker_generation: str | None,
    tally: DeliveryTally,
    counted: Collection[Path] = (),
    newest: Mapping[str, _Shown] | None = None,
    deadline: float | None = None,
    confirm: Callable[[str, list[RunBinding]], frozenset[str]] | None = None,
) -> None:
    """Upload pending records in order, marking each delivered, until a request gets no answer or a shutdown starts.

    :param Experiment experiment: Configured target.
    :param list[Path] paths: Delivery records, in sending order.
    :param Mapping[str, str] environment: Composed credentials and transport.
    :param str | None worker_generation: Generation the upload workers register under, or
        ``None`` for each record's own.
    :param DeliveryTally tally: The delivery this pass belongs to.
    :param Collection[Path] counted: Records whose delivery adds to ``tally.delivered``,
        defaults to none.
    :param Mapping[str, _Shown] | None newest: Newest reading per attempt, or ``None`` for one
        live trial's record, defaults to None.
    :param float | None deadline: Absolute run deadline every upload is cut at, defaults to None.
    :param Callable[[str, list[RunBinding]], frozenset[str]] | None confirm: For a pass, the
        target check that names which of the refused records' runs the experiment's own store
        lacks, given the generation its worker registers under; ``None`` keeps every refused
        record pending, defaults to None.
    :raises ProcessCleanupUncertainError: An upload worker's cleanup is uncertain.
    :raises TrackingTargetUnavailableError: ``confirm`` refused the store or got no answer.
    """
    refused: list[tuple[Path, _Delivery, BaseException]] = []
    for index, path in enumerate(paths):
        if not tally.sending:
            break
        delivery: _Delivery | None = None
        try:
            delivery = _read_delivery(path)
            if delivery.state == "dropped":
                continue
            if not delivery.delivered:
                attempt_id = delivery.binding.get("attempt_id")
                reading = (
                    newest.get(attempt_id)
                    if newest is not None and isinstance(attempt_id, str)
                    else None
                )
                action: PublishAction = {
                    "action": "publish",
                    "name": path.stem,
                    "binding": delivery.binding,
                    "projection": delivery.projection,
                    "finish": delivery.finish,
                    "historical": False,
                }
                if reading is not None and reading.generation_id != delivery.generation_id:
                    if path.stem.startswith("attempt-") and reading.content == _content(
                        delivery.projection, delivery.finish
                    ):
                        # One pending upload covers both readings. Apply the newest winner verdict.
                        action["current_winner"] = reading.winner
                    else:
                        action["historical"] = True
                call_tracking(
                    experiment,
                    worker_generation or delivery.generation_id,
                    action,
                    environment,
                    deadline,
                )
                # The record keeps its original reading for retries and history.
                write_record(path, {**delivery.record, "state": "delivered"})
        except ProcessCleanupUncertainError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:  # every gave_no_answer error included
            if (
                confirm is not None
                and delivery is not None
                and _to_confirm(experiment, delivery, exc)
            ):
                # The run may be gone; the pass asks the store once, at the end.
                refused.append((path, delivery, exc))
                continue
            later = len(paths) - index - 1
            waiting = f"{plural(later, 'later record')} must wait" if later else ""
            if tally.warn_failure(experiment, path, exc, waiting=waiting):
                break
            continue
        tally.refused.discard(path)
        if path in counted:
            tally.delivered += 1
    if refused and confirm is not None and tally.sending:
        _drop_gone(experiment, refused, worker_generation, tally, confirm)
        return
    # A pass that stopped sending asks nothing more; what it deferred stays pending.
    for path, _, failure in refused:
        tally.warn_failure(experiment, path, failure, waiting="")


def _to_confirm(experiment: Experiment, delivery: _Delivery, exc: BaseException) -> bool:
    """Tell whether a failed send waits for the pass's target check instead of being warned now.

    A refusal MLflow answered can mean the run is gone. So can any failure for a run recorded at
    another address, which the worker reports as unanswered because the address may name another
    store; only the target check tells the study's own store from another.

    :param Experiment experiment: Configured target.
    :param _Delivery delivery: The record whose send failed.
    :param BaseException exc: The send's error.
    :return bool: Whether the record waits for the target check.
    """
    assert experiment.mlflow is not None
    if isinstance(exc, PhaseSweepError) or servicing_shutdown_signal() is not None:
        return False
    if delivery.binding.get("tracking_uri") != experiment.mlflow.tracking_uri:
        return True
    return isinstance(exc, OperationRejectedError) and not gave_no_answer(exc)


def _drop_gone(
    experiment: Experiment,
    refused: list[tuple[Path, _Delivery, BaseException]],
    worker_generation: str | None,
    tally: DeliveryTally,
    confirm: Callable[[str, list[RunBinding]], frozenset[str]],
) -> None:
    """Drop the refused records whose runs the experiment's own store no longer holds.

    Such a run is gone for good, so its record could never be sent; a record whose run the store
    holds stays pending with its warning. A store the target check refuses, or one that gives no
    answer, ends the pass with that refusal alone, which names the store, and every record stays
    pending.

    :param Experiment experiment: Configured target.
    :param list[tuple[Path, _Delivery, BaseException]] refused: Records whose sends failed in
        this pass, with their errors.
    :param str | None worker_generation: Generation the workers register under, or ``None``
        for the first refused record's own.
    :param DeliveryTally tally: The delivery this pass belongs to.
    :param Callable[[str, list[RunBinding]], frozenset[str]] confirm: The pass's target check.
    :raises TrackingTargetUnavailableError: The target check refused the store or got no answer.
    """
    try:
        gone = confirm(
            worker_generation or refused[0][1].generation_id,
            [validate_binding(delivery.binding) for _, delivery, _ in refused],
        )
    except TrackingTargetUnavailableError:
        tally.sending = False
        raise
    dropped = 0
    for path, delivery, exc in refused:
        if delivery.binding.get("run_id") in gone:
            write_record(path, {**delivery.record, "state": "dropped"})
            tally.refused.discard(path)
            dropped += 1
        else:
            tally.warn_failure(experiment, path, exc, waiting="")
    if dropped:
        report.info(
            ReportText(
                f"MLflow: dropped {plural(dropped, 'record')} whose runs no longer exist in "
                "this experiment's MLflow store."
            )
        )


def _bind_summaries(
    experiment: Experiment,
    generation_ids: list[str],
    environment: Mapping[str, str],
    *,
    experiment_id: str | None,
    worker_generation: str | None,
    tally: DeliveryTally,
    deadline: float | None,
) -> None:
    """Create the summary run of each published generation that launched nothing.

    :param Experiment experiment: Configured target.
    :param list[str] generation_ids: From :func:`_unbound_summaries`.
    :param Mapping[str, str] environment: Composed credentials and transport.
    :param str | None experiment_id: The source experiment this pass resolved, or ``None``.
    :param str | None worker_generation: Invocation registering the workers, or ``None`` for
        each generation's own.
    :param DeliveryTally tally: The delivery this pass belongs to.
    :param float | None deadline: Absolute run deadline every request is cut at.
    :raises ProcessCleanupUncertainError: A creation worker's cleanup is uncertain.
    :raises TrackingTargetUnavailableError: The configured target refused the selector or does
        not hold the tree's runs.
    :raises PublicationIntegrityError: A generation's artifacts no longer validate.
    """
    from phasesweep.engine.publication import _validate_generation

    for generation_id in generation_ids:
        if not tally.sending:
            return
        publication = _validate_generation(experiment, generation_id)
        fingerprint = publication.summary.get("config_fingerprint")
        try:
            experiment_id = prepare_generation(
                experiment,
                generation_id=generation_id,
                environment=environment,
                deadline=deadline,
                config_fingerprint=fingerprint if isinstance(fingerprint, str) else None,
                worker_generation=worker_generation,
                experiment_id=experiment_id,
            )["experiment_id"]
        except (ProcessCleanupUncertainError, TrackingTargetUnavailableError):
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            intent = tracking_root(experiment) / generation_id / PENDING_GENERATION_BINDING_FILE
            if tally.warn_failure(experiment, intent, exc, waiting="the records must wait"):
                return


def _records(experiment: Experiment, scope: str | None, *, skip: str | None = None) -> list[Path]:
    """List the delivery records in scope grouped by generation ID, each summary record last.

    :param Experiment experiment: Configured experiment.
    :param str | None scope: One generation, or ``None`` for every generation.
    :param str | None skip: Generation left out, a live invocation's own.
    :return list[Path]: Records grouped by generation, sorted by generation ID.
    """
    records = tracking_root(experiment).glob(f"{scope or '*'}/{DELIVERY_DIR}/*.json")
    return sorted(
        (path for path in records if record_generation(path) != skip),
        key=lambda path: (record_generation(path), path.stem == SUMMARY_RECORD, path.name),
    )


def _pending_records(
    experiment: Experiment, scope: str | None, *, skip: str | None = None, shared: bool = False
) -> list[Path]:
    """List the records in scope still to be sent, generations oldest pending record first.

    :param Experiment experiment: Configured experiment.
    :param str | None scope: One generation, or ``None`` for every generation.
    :param str | None skip: Generation left out, a live invocation's own.
    :param bool shared: For a scoped delivery or count, take a delivered attempt record's
        earlier pending upload of the same content, which carries its reading.
    :raises OSError: A record cannot be read.
    :raises ValueError: A record is malformed.
    :return list[Path]: Undelivered records, each generation's as :func:`_records` orders them.
    """
    oldest: dict[str, int] = {}
    pending: list[Path] = []
    for path in _records(experiment, scope, skip=skip):
        delivery = _read_delivery(path)
        if not delivery.pending:
            if not delivery.delivered or not shared or scope is None:
                continue
            if not path.stem.startswith("attempt-"):
                continue
            earlier = sorted(
                (
                    (reading, candidate)
                    for candidate in tracking_root(experiment).glob(f"*/{DELIVERY_DIR}/{path.name}")
                    if candidate != path
                    and (reading := _read_delivery(candidate)).timestamp < delivery.timestamp
                    and reading.binding == delivery.binding
                ),
                key=lambda item: item[0].timestamp,
                reverse=True,
            )
            content = _content(delivery.projection, delivery.finish)
            # Take the newest earlier pending upload before the first reading of other content.
            for reading, candidate in earlier:
                if _content(reading.projection, reading.finish) != content:
                    break
                if reading.pending:
                    delivery, path = reading, candidate
                    break
            if not delivery.pending:
                continue
        generation_id = record_generation(path)
        oldest[generation_id] = min(
            oldest.get(generation_id, delivery.timestamp), delivery.timestamp
        )
        pending.append(path)
    # A stable sort keeps each generation's records in the order _records gives them.
    return sorted(pending, key=lambda path: oldest[record_generation(path)])


def _save_intent(
    experiment: Experiment,
    generation_id: str,
    name: str,
    binding: RunBinding,
    projection: Projection,
    *,
    finish: str | None = None,
    newest: _Shown | None = None,
) -> Path:
    """Save a delivery record unless it exists; one its run already shows is saved delivered.

    A reading older than its run's newest sends only its metrics, so it is sent unless it has
    none or repeats that reading; a reading that drops a winner tag the run shows is sent.

    :param Experiment experiment: Configured target.
    :param str generation_id: Generation whose reading the record carries.
    :param str name: Stable projection identity.
    :param RunBinding binding: Verified target run.
    :param Projection projection: Frozen upload payload.
    :param str | None finish: Terminal status for a managed run, defaults to None.
    :param _Shown | None newest: The attempt's newest record across generations, defaults to None.
    :return Path: The delivery record.
    """
    assert experiment.mlflow is not None
    path = delivery_record_path(experiment, generation_id, name)
    if not path.exists():
        older = newest is not None and newest.timestamp > projection["timestamp"]
        same = newest is not None and newest.content == _content(projection, finish)
        tagged = newest is None or not newest.winner or WINNER_TAG in projection["tags"]
        quiet = (older and (same or not projection["metrics"])) or (same and tagged)
        state: Literal["pending", "delivered"] = "delivered" if quiet else "pending"
        record: DeliveryRecord = {
            "schema_version": MLFLOW_RECORD_SCHEMA_VERSION,
            "generation_id": generation_id,
            "binding": binding,
            "projection": projection,
            "finish": finish,
            "state": state,
        }
        write_record(path, record)
    return path


class _Shown(NamedTuple):
    """The newest attempt record of a run: what MLflow shows once every record is sent."""

    timestamp: int
    content: JsonObject
    """The record's projection without its timestamp and winner tag, and its finish."""
    finish: str | None
    winner: bool
    """The record's generation selected the attempt, so its run carries the winner tag."""
    generation_id: str


def _content(projection: Mapping[str, object], finish: str | None) -> JsonObject:
    """Return what an attempt record sets on its run, apart from the timestamp and winner tag.

    :param Mapping[str, object] projection: The record's projection.
    :param str | None finish: The record's terminal status.
    :return JsonObject: Comparable content.
    """
    tags = projection.get("tags")
    return json_object(
        {
            "projection": {
                **{key: value for key, value in projection.items() if key != "timestamp"},
                "tags": {
                    key: value
                    for key, value in (tags.items() if isinstance(tags, dict) else ())
                    if key != WINNER_TAG
                },
            },
            "finish": finish,
        }
    )


def _shown_attempts(experiment: Experiment, attempt_ids: Collection[str]) -> dict[str, _Shown]:
    """Index the newest record of each given attempt across generations by attempt ID.

    :param Experiment experiment: Configured experiment.
    :param Collection[str] attempt_ids: Attempts whose records the caller saves or sends.
    :raises OSError: A record cannot be read.
    :raises ValueError: A record is malformed.
    :return dict[str, _Shown]: The newest record's timestamp, content and winner verdict per
        attempt that has a record.
    """
    root = tracking_root(experiment)
    newest: dict[str, tuple[str, _Delivery]] = {}
    for path in root.glob(f"*/{DELIVERY_DIR}/attempt-*.json"):
        attempt_id = path.stem.removeprefix("attempt-")
        if attempt_id not in attempt_ids:
            continue
        delivery = _read_delivery(path)
        if delivery.state == "dropped":
            # Its run is gone, so MLflow shows none of it.
            continue
        if attempt_id not in newest or delivery.timestamp > newest[attempt_id][1].timestamp:
            newest[attempt_id] = (record_generation(path), delivery)
    selected = {
        (generation, _read_delivery(path).binding.get("attempt_id"))
        for generation in {generation for generation, _ in newest.values()}
        for path in (root / generation / DELIVERY_DIR).glob("winner-*.json")
    }
    return {
        attempt_id: _Shown(
            delivery.timestamp,
            _content(delivery.projection, delivery.finish),
            delivery.finish,
            (generation, attempt_id) in selected,
            delivery.generation_id,
        )
        for attempt_id, (generation, delivery) in newest.items()
    }


def _generation_timestamp(experiment: Experiment, generation_id: str) -> int | None:
    """Return the timestamp for a record rebuilt for an ended generation.

    It is the newest timestamp of the generation's saved records, else its lifecycle record's
    mtime, so the rebuilt record never displaces a later generation's reading.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Ended generation.
    :raises OSError: A record or the lifecycle record cannot be read.
    :raises ValueError: A record is malformed.
    :return int | None: Milliseconds, or ``None`` to stamp now when the generation has neither.
    """
    from phasesweep.engine.paths import _generation_record_path

    saved = max(
        (_read_delivery(path).timestamp for path in _records(experiment, generation_id)),
        default=None,
    )
    if saved is not None:
        return saved
    try:
        return _generation_record_path(experiment, generation_id).stat().st_mtime_ns // 1_000_000
    except FileNotFoundError:
        return None


def publish_trial(
    experiment: Experiment,
    generation_id: str,
    trial: FrozenTrial,
    environment: Mapping[str, str],
) -> None:
    """Save and send the record of a terminal trial's bound run after confirmed cleanup.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Producing generation.
    :param FrozenTrial trial: Locally terminal trial with confirmed cleanup.
    :param Mapping[str, str] environment: Composed authentication environment.
    :raises ProcessCleanupUncertainError: The upload worker's cleanup is uncertain.
    """
    from optuna.trial import TrialState

    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.state import ATTEMPT_ID_ATTR

    attempt_id: object = trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if not isinstance(attempt_id, str) or not attempt_id:
        if trial.state == TrialState.COMPLETE:
            raise ValueError(f"Completed trial {trial.number} records no attempt id.")
        return
    directory = attempt_tracking_dir(_experiment_dir(experiment), generation_id, attempt_id)
    if not (directory / BINDING_FILE).is_file():
        return
    binding = read_binding(directory)
    paths = _save_attempt_intents(
        experiment,
        generation_id,
        [(directory, binding)],
        {binding["attempt_id"]: _AttemptTrial(trial, cleanup_confirmed=True)},
        ended=None,
    )
    try:
        _send(experiment, paths, environment, worker_generation=None, tally=DeliveryTally())
    except WorkerPreparationError as exc:
        log.warning("%s %s", exc, operator_step(exc))


def _unrecorded_attempts(
    experiment: Experiment, generation_id: str, directories: Iterable[Path] | None = None
) -> list[tuple[Path, RunBinding]]:
    """Read the bindings of the bound attempts that have no record in a generation yet.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Generation whose records are checked.
    :param Iterable[Path] | None directories: Attempt tracking directories to check, or ``None``
        for those of the attempts ``generation_id`` launched.
    :raises ValueError: A binding names another generation or attempt than its directory.
    :return list[tuple[Path, RunBinding]]: Tracking directory and binding of each such attempt.
    """
    if directories is None:
        bindings = attempt_tracking_records(experiment, BINDING_FILE, generation_id)
        directories = [path.parent for path in bindings]
    attempts: list[tuple[Path, RunBinding]] = []
    for directory in directories:
        if delivery_record_path(experiment, generation_id, f"attempt-{directory.name}").exists():
            continue
        binding = read_binding(directory)
        if (binding["generation_id"], binding["attempt_id"]) != (
            directory.parent.parent.name,
            directory.name,
        ):
            raise ValueError(f"MLflow binding in {directory} names another generation or attempt.")
        attempts.append((directory, binding))
    return attempts


class _AttemptTrial(NamedTuple):
    """An attempt's trial and positive cleanup confirmation from its controller or study."""

    trial: FrozenTrial
    cleanup_confirmed: bool


def _warn_unreadable_phase(phase: str, exc: Exception) -> None:
    """Warn that a phase's attempt outcomes stay unresolved because its study is unreadable.

    :param str phase: The phase.
    :param Exception exc: Why its study could not be read.
    """
    log.warning(
        PhaseWarning(
            phase,
            f"MLflow attempt outcomes are unresolved: its study is unreadable "
            f"({str(exc).rstrip('.')}).",
        )
    )


def _attempt_trials(ledger: ValidatedLedger, phases: Iterable[str]) -> dict[str, _AttemptTrial]:
    """Index the trial row that launched each attempt, with study-local cleanup confirmation.

    :param ValidatedLedger ledger: Ledger the trials were recorded in.
    :param Iterable[str] phases: Phase names whose studies are read.
    :return dict[str, _AttemptTrial]: Trials that carry an attempt id.
    """
    from phasesweep.engine.attempts import _cleanup_recovered_trial_numbers
    from phasesweep.engine.ledger import read_every_phase_study
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.trial_dirs import producing_attempts

    root = _experiment_dir(ledger.experiment)
    trials: dict[str, _AttemptTrial] = {}
    for phase in sorted(set(phases)):
        try:
            studies = read_every_phase_study(ledger, [phase])[phase]
            owners = producing_attempts(studies, root=root)
        except (StudyStorageUnavailableError, StudySchemaMismatchError) as exc:
            _warn_unreadable_phase(phase, exc)
            continue
        recovered = {study.study_name: _cleanup_recovered_trial_numbers(study) for study in studies}
        for attempt_id, owner in owners.items():
            trial = owner.trial
            trials[attempt_id] = _AttemptTrial(
                trial, trial.number in recovered[owner.study.study_name]
            )
    return trials


def _save_attempt_intents(
    experiment: Experiment,
    generation_id: str,
    attempts: list[tuple[Path, RunBinding]],
    trials: Mapping[str, _AttemptTrial],
    *,
    ended: str | None,
    shown: Mapping[str, _Shown] | None = None,
    timestamp: int | None = None,
    winners: Collection[str] = (),
    reading: Experiment | None = None,
) -> list[Path]:
    """Save the record of each attempt from its trial's outcome; skip attempts still unresolved.

    A trainer-owned run's failure is recorded only for a published generation, as a tag.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Generation whose rows ``trials`` holds.
    :param list[tuple[Path, RunBinding]] attempts: Tracking directory and binding of each
        attempt without a record of this generation.
    :param Mapping[str, _AttemptTrial] trials: The generation's rows by attempt id.
    :param str | None ended: Status for unaccepted managed runs of an ended invocation, or
        ``None`` to finish only trials that failed with confirmed cleanup.
    :param Mapping[str, _Shown] | None shown: Each attempt's newest record across generations,
        defaults to None.
    :param int | None timestamp: Metric timestamp of rebuilt records, or ``None`` for now.
    :param Collection[str] winners: Attempt IDs a published generation selected, defaults to none.
    :param Experiment | None reading: The config whose bounds judge the trials, or ``None`` for
        ``experiment``.
    :return list[Path]: The records saved, in attempt order.
    """
    from optuna.trial import TrialState

    from phasesweep.engine.attempts import _trial_requires_cleanup_recovery
    from phasesweep.engine.paths import _attempts_dir
    from phasesweep.engine.state import _trial_interrupted

    bounds = reading or experiment
    paths: list[Path] = []
    for directory, binding in attempts:
        attempt_id = binding["attempt_id"]
        found = trials.get(attempt_id)
        managed = binding["run_mode"] == "managed"
        finish: str | None
        if found is None:
            # An in-memory ledger ended with the invocation that held the trial, so only that
            # invocation's status can reach the run; a registry entry means its trainer may
            # still log to the run.
            entry = _attempts_dir(experiment) / f"{attempt_id}.json"
            if ended is None or experiment.persistent or not managed or entry.exists():
                continue
            projection, finish = _unaccepted_projection(binding, ended), ended
        elif found.trial.state == TrialState.COMPLETE:
            projection = _accepted_projection(found.trial, read_inherits(directory), bounds)
            if attempt_id in winners:
                projection["tags"][WINNER_TAG] = "true"
            finish = "FINISHED" if managed else None
        elif managed or winners:
            trial = found.trial
            settled = trial.state.is_finished() and (
                found.cleanup_confirmed or not _trial_requires_cleanup_recovery(trial)
            )
            if settled and _trial_interrupted(trial):
                status = "KILLED"
            elif ended is not None and (trial.state.is_finished() or not experiment.persistent):
                # A persistent study's RUNNING trial may still be accepted by recovery.
                status = ended
            elif settled:
                status = "FAILED"
            else:
                continue
            projection, finish = (
                _unaccepted_projection(binding, status),
                status if managed else None,
            )
        else:
            continue
        if timestamp is not None:
            projection["timestamp"] = timestamp
        paths.append(
            _save_intent(
                experiment,
                generation_id,
                f"attempt-{attempt_id}",
                binding,
                projection,
                finish=finish,
                newest=None if shown is None else shown.get(attempt_id),
            )
        )
    return paths


def _reading_attempts(
    experiment: Experiment, ledger: ValidatedLedger, publication: ValidatedPublication
) -> tuple[list[tuple[Path, RunBinding]], dict[str, _AttemptTrial]]:
    """Find the bound attempts a published generation read, with the rows it read them from.

    The rows are each selecting study's outcomes through its winner's frozen completion sequence.
    An attempt that several phases read shows one an accepted reading if any accepted it, its own
    phase's first, and else its own phase's rejection. One that only phases which took it read
    keeps the number and parameters of the trial that trained it, and has no row when all of them
    rejected it: a gate only those phases have never fails the run.

    :param Experiment experiment: Configured experiment.
    :param ValidatedLedger ledger: The experiment's ledger.
    :param ValidatedPublication publication: The generation's validated publication.
    :raises ValueError: An attempt's binding names another generation or attempt.
    :return tuple[list[tuple[Path, RunBinding]], dict[str, _AttemptTrial]]: Each attempt the
        generation read and records no outcome for, with its tracking directory and binding, and
        the row each attempt's run shows, by attempt ID.
    """
    from optuna.trial import TrialState

    from phasesweep.engine.attempts import _cleanup_recovered_trial_numbers
    from phasesweep.engine.ledger import parent_studies_for, read_every_phase_study
    from phasesweep.engine.optuna import study_named, taken_from
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.state import ATTEMPT_ID_ATTR, TRIAL_OUTCOME_ATTR, _parsed_trial_outcome
    from phasesweep.engine.trial_dirs import producing_attempts

    root = _experiment_dir(experiment)
    bound = {
        path.parent.name: path.parent
        for path in attempt_tracking_records(experiment, BINDING_FILE, None)
    }
    # The reading each run shows, ranked by whether it accepted the attempt, then whether the
    # phase that trained it made it.
    readings: dict[str, tuple[tuple[bool, bool], _AttemptTrial | None]] = {}
    for phase, winner in sorted(publication.winners.items()):
        try:
            studies = read_every_phase_study(ledger, [phase])[phase]
            producers = producing_attempts(parent_studies_for(studies), root=root)
        except (StudyStorageUnavailableError, StudySchemaMismatchError) as exc:
            _warn_unreadable_phase(phase, exc)
            continue
        study = study_named(studies, winner.study_name)
        sequence = winner.study_outcome_sequence
        if study is None or sequence is None:
            continue
        recovered = _cleanup_recovered_trial_numbers(study)
        for trial in study.get_trials(deepcopy=False):
            attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
            if not isinstance(attempt_id, str) or attempt_id not in bound:
                continue
            outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
            if outcome is None or outcome.sequence > sequence:
                continue
            accepted, own = trial.state == TrialState.COMPLETE, taken_from(phase, trial) is None
            if attempt_id in readings and readings[attempt_id][0] >= (accepted, own):
                continue
            shown: _AttemptTrial | None = None
            if own:
                shown = _AttemptTrial(trial, trial.number in recovered)
            elif accepted and (producer := producers.get(attempt_id)) is not None:
                # The run names the trial that trained it and shows the values this phase read.
                row = copy.copy(producer.trial)
                row.state, row.value = trial.state, trial.value
                row.user_attrs = trial.user_attrs
                shown = _AttemptTrial(row, trial.number in recovered)
            readings[attempt_id] = ((accepted, own), shown)
    attempts = _unrecorded_attempts(
        experiment, publication.generation_id, [bound[attempt_id] for attempt_id in readings]
    )
    return attempts, {key: shown for key, (_, shown) in readings.items() if shown is not None}


def _save_reading(
    experiment: Experiment,
    ledger: ValidatedLedger,
    generation_id: str,
    *,
    ended: bool,
) -> None:
    """Save the records a published generation's reading owes its MLflow runs, sending nothing.

    :param Experiment experiment: Configured experiment.
    :param ValidatedLedger ledger: The experiment's ledger, holding the generation's rows.
    :param str generation_id: Published generation.
    :param bool ended: The generation ended earlier, so rebuilt records take its timestamp.
    :raises PublicationAccessError: The summary or a manifest artifact cannot be read as the
        current user.
    :raises PublicationIntegrityError: The summary or a manifest-listed artifact fails validation.
    :raises WinnerIntegrityError: The generation's config snapshot cannot be read.
    :raises OSError: A delivery record cannot be written.
    """
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.provenance import _load_generation_experiment
    from phasesweep.engine.publication import _validate_generation

    publication = _validate_generation(experiment, generation_id)
    bindings = {
        name: validate_binding(json_path(winner.objective_provenance, "remote_capture", "binding"))
        for name, winner in publication.winners.items()
    }
    timestamp = _generation_timestamp(experiment, generation_id) if ended else None
    attempts, trials = _reading_attempts(experiment, ledger, publication)
    shown = _shown_attempts(
        experiment,
        {binding["attempt_id"] for _, binding in attempts}
        | {binding["attempt_id"] for binding in bindings.values()},
    )
    if attempts:
        _save_attempt_intents(
            experiment,
            generation_id,
            attempts,
            trials,
            ended=None,
            shown=shown,
            timestamp=timestamp,
            winners={binding["attempt_id"] for binding in bindings.values()},
            reading=_load_generation_experiment(_experiment_dir(experiment), generation_id),
        )
    for _, binding in attempts:
        attempt_id = binding["attempt_id"]
        if attempt_id in trials or (newest := shown.get(attempt_id)) is None:
            continue
        # Only phases that took this result read it, and all rejected it. Its run keeps the
        # reading it shows, without the winner tag.
        now = int(time.time() * 1000) if timestamp is None else timestamp
        projection = json_object(newest.content["projection"])
        _save_intent(
            experiment,
            generation_id,
            f"attempt-{attempt_id}",
            binding,
            read_projection({**projection, "timestamp": now}),
            finish=newest.finish,
            newest=newest,
        )
    # A rebuilt winner reference leaves the winner tag to a newer reading its run shows.
    superseded = {
        attempt_id
        for attempt_id, newest in shown.items()
        if timestamp is not None and newest.timestamp > timestamp
    }
    _save_generation_intents(experiment, publication, bindings, superseded=superseded)


def _repeats_reference(repeats: RepeatsRecord | None) -> dict[str, object]:
    """Name the reducer and member runs behind a repeat group's reduced winner metric.

    The reference's ``run_id`` is the last member's run, which never scored the reduced value alone.

    :param RepeatsRecord | None repeats: The winner's validated ``repeats`` block, if it has one.
    :return dict[str, object]: ``reduce`` and ``member_run_ids``, or nothing without repeats.
    """
    if repeats is None:
        return {}
    return {
        "reduce": repeats["reduce"],
        "member_run_ids": [
            validate_binding(
                json_path(member["objective_provenance"], "remote_capture", "binding")
            )["run_id"]
            for member in repeats["members"]
        ],
    }


def _save_generation_intents(
    experiment: Experiment,
    publication: ValidatedPublication,
    bindings: Mapping[str, RunBinding],
    *,
    superseded: Collection[str],
) -> None:
    """Save a published generation's winner records, and its summary record once that run is bound.

    :param Experiment experiment: Configured experiment.
    :param ValidatedPublication publication: The published generation's validated artifacts.
    :param Mapping[str, RunBinding] bindings: Each phase winner's run binding.
    :param Collection[str] superseded: Attempt IDs whose runs show a newer reading, whose
        winner references set no winner tag.
    :raises OSError: A delivery record cannot be written.
    """
    generation_id = publication.generation_id
    phases = publication.summary["phases"]
    assert isinstance(phases, list)  # manifest validation admitted only a list of mappings
    references = {
        item["name"]: json_object(
            {
                "run_id": bindings[item["name"]]["run_id"],
                "metric": item["metric"],
                "effective_overrides": item["effective_overrides"],
                **_repeats_reference(publication.winners[item["name"]].repeats),
            }
        )
        for item in phases
    }
    # The plan lists every configured phase, but a run started from a later phase publishes
    # winners for only some of them.
    published = [phase.name for phase in publication.phase_plan if phase.name in bindings]
    # A child that took its parent's winner has the parent's run as its own winner, and a tag
    # holds one value, so every record of that run names every phase it won.
    won = {
        run_id: ",".join(name for name in published if bindings[name]["run_id"] == run_id)
        for run_id in {bindings[name]["run_id"] for name in published}
    }
    winners = {
        name: _projection(
            metrics={},
            params={},
            tags={
                **({} if bindings[name]["attempt_id"] in superseded else {WINNER_TAG: "true"}),
                f"{WINNER_GENERATION_TAG_PREFIX}{generation_id}": won[bindings[name]["run_id"]],
                # A run a child took trained under another phase, which inherited other parents.
                **(
                    {
                        f"phasesweep.inherits.{parent}": bindings[parent]["run_id"]
                        for parent in publication.inherits[name]
                    }
                    if bindings[name]["phase"] == name
                    else {}
                ),
            },
            summary={"phase": name, **references[name]},
        )
        for name in published
    }
    for name, projection in winners.items():
        _save_intent(experiment, generation_id, f"winner-{name}", bindings[name], projection)
    parent_path = summary_binding_path(experiment, generation_id)
    if not parent_path.is_file():
        return
    _save_intent(
        experiment,
        generation_id,
        SUMMARY_RECORD,
        read_binding(parent_path.parent, parent_path.name),
        _projection(
            metrics={},
            params={},
            tags={f"phasesweep.winner.{name}": bindings[name]["run_id"] for name in references},
            summary=json_object({"generation_id": generation_id, "phases": references}),
        ),
        finish="FINISHED",
    )


def _generation_publication_record(
    experiment: Experiment, generation_id: str
) -> _RecordedGeneration:
    """Resolve the generation's state using the pointer first and its lifecycle record otherwise.

    :param Experiment experiment: Experiment that owns the generation.
    :param str generation_id: Generation to check.
    :return _RecordedGeneration: The state and error class, or a reason they could not be read.
    """
    from phasesweep.engine.generation import _recorded_generation, _RecordedGeneration
    from phasesweep.engine.paths import _generation_record_path
    from phasesweep.engine.publication import _read_pointer_target

    # The pointer commits first; the lifecycle record after it is best-effort.
    target = _read_pointer_target(experiment)
    if target is not None and target.generation_id == generation_id:
        return _RecordedGeneration("published", None)
    return _recorded_generation(_generation_record_path(experiment, generation_id))


def _published(experiment: Experiment, generation_id: str) -> bool:
    """Report whether the lifecycle record or last-success pointer names a generation published.

    :param Experiment experiment: Experiment that owns the generation.
    :param str generation_id: Generation to check.
    :return bool: Whether the generation is published.
    """
    return _generation_publication_record(experiment, generation_id).state == "published"


def _failure_status(error_class: str | None) -> str:
    """Name the MLflow status a failure class ends a run with: KILLED for an interruption.

    :param str | None error_class: Class name of the invocation's failure, if it recorded one.
    :return str: ``KILLED`` or ``FAILED``.
    """
    return (
        "KILLED"
        if error_class in {PhaseSweepShutdown.__name__, KeyboardInterrupt.__name__}
        else "FAILED"
    )


def _save_failure_summary(
    experiment: Experiment, generation_id: str, status: str, error_class: str | None
) -> Path:
    """Save the record that ends an unpublished generation's summary run with ``status``.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Generation whose summary run is bound.
    :param str status: ``FAILED`` or ``KILLED``.
    :param str | None error_class: Class name of the invocation's failure, or ``None`` when it
        recorded none.
    :return Path: The summary run's delivery record, unchanged when it already exists.
    """
    parent_path = summary_binding_path(experiment, generation_id)
    return _save_intent(
        experiment,
        generation_id,
        SUMMARY_RECORD,
        read_binding(parent_path.parent, parent_path.name),
        _projection(
            metrics={},
            params={},
            tags={OUTCOME_TAG: status},
            summary={"generation_id": generation_id, "status": status, "error_class": error_class},
        ),
        finish=status,
    )


def _save_failed(
    experiment: Experiment,
    generation_id: str,
    error: BaseException,
    ledger: ValidatedLedger,
) -> list[Path]:
    """Save the records that finish a failed, unpublished invocation's runs, sending nothing.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Failed invocation identity, whose cleanup is confirmed.
    :param BaseException error: The invocation's primary failure.
    :param ValidatedLedger ledger: The invocation's ledger, holding its trials.
    :return list[Path]: Every pending record of the generation; none when it bound no summary
        run or is published.
    """
    if not summary_binding_path(experiment, generation_id).is_file() or _published(
        experiment, generation_id
    ):
        return []
    error_class = type(error).__name__
    status = _failure_status(error_class)
    attempts = _unrecorded_attempts(experiment, generation_id)
    trials = _attempt_trials(ledger, {binding["phase"] for _, binding in attempts})
    _save_attempt_intents(experiment, generation_id, attempts, trials, ended=status)
    _save_failure_summary(experiment, generation_id, status, error_class)
    return _pending_records(experiment, generation_id)


def _rebuild_attempt_intents(
    experiment: Experiment,
    ledger: ValidatedLedger,
    generation_ids: Iterable[str],
    *,
    unresolved: dict[str, TrackingSyncRefusedError],
    recorded: Mapping[str, _RecordedGeneration],
) -> None:
    """Save the attempt records an interrupted or failed invocation never saved, from its own rows.

    :param Experiment experiment: Configured experiment.
    :param ValidatedLedger ledger: The experiment's validated ledger, holding the attempts' trials.
    :param Iterable[str] generation_ids: Ended generations whose attempts are checked.
    :param dict[str, TrackingSyncRefusedError] unresolved: Collects per-generation errors.
    :param Mapping[str, _RecordedGeneration] recorded: Lifecycle states by generation.
    """
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.provenance import _load_generation_experiment

    unrecorded = {
        generation_id: attempts
        for generation_id in generation_ids
        if (attempts := _unrecorded_attempts(experiment, generation_id))
    }
    if not unrecorded:
        return
    phases = {binding["phase"] for attempts in unrecorded.values() for _, binding in attempts}
    trials = _attempt_trials(ledger, phases)
    shown = _shown_attempts(
        experiment, {b["attempt_id"] for attempts in unrecorded.values() for _, b in attempts}
    )
    for generation_id, attempts in unrecorded.items():
        rows = [trials[b["attempt_id"]].trial for _, b in attempts if b["attempt_id"] in trials]
        reading = None
        if any(row.value is not None for row in rows):
            try:  # Claiming the generation froze its config, which judges its measured attempts.
                reading = _load_generation_experiment(_experiment_dir(experiment), generation_id)
            except WinnerIntegrityError as exc:
                error = TrackingSyncRefusedError(
                    f"MLflow attempt outcomes are unresolved: {exc}",
                    action=OperatorAction.RESTORE_TREE,
                    remediation=f"Restore the config snapshot, then run {SYNC_TRACKING_STEP}.",
                )
                error.__cause__ = exc
                unresolved[generation_id] = error
                continue
        # A persistent ledger still holds the trials.
        ended = (
            None
            if experiment.persistent
            else _ended_status(experiment, generation_id, unresolved, recorded)
        )
        _save_attempt_intents(
            experiment,
            generation_id,
            attempts,
            trials,
            ended=None if ended is None else ended[0],
            shown=shown,
            timestamp=_generation_timestamp(experiment, generation_id),
            reading=reading,
        )


def _ended_status(
    experiment: Experiment,
    generation_id: str,
    unresolved: dict[str, TrackingSyncRefusedError],
    recorded: Mapping[str, _RecordedGeneration],
) -> tuple[str, str | None] | None:
    """Name the status and failure class that end an ended generation's runs.

    A published generation's later-bound runs end FAILED, as they never had a trainer, and a
    generation with no terminal lifecycle record ends KILLED.

    :param Experiment experiment: Configured experiment.
    :param str generation_id: Ended generation.
    :param dict[str, TrackingSyncRefusedError] unresolved: Collects an unreadable lifecycle record.
    :param Mapping[str, _RecordedGeneration] recorded: Lifecycle states by generation.
    :return tuple[str, str | None] | None: The status and failure class, or ``None`` when the
        generation is unresolved.
    """
    from phasesweep.engine.paths import _generation_record_path

    if generation_id in unresolved:
        return None
    record = recorded[generation_id]
    if record.problem is not None:
        path = _generation_record_path(experiment, generation_id)
        unresolved[generation_id] = TrackingSyncRefusedError(
            f"MLflow terminal outcome is unresolved: generation record {path} is {record.problem}.",
            action=OperatorAction.RESTORE_TREE,
            remediation=f"Restore the generation record, then run {SYNC_TRACKING_STEP}.",
        )
        return None
    if record.state in {"failed", "publication_failed", "published"}:
        return _failure_status(record.error_class), record.error_class
    return "KILLED", None


def _delivery_generations(experiment: Experiment, scope: str | None, skip: str | None) -> list[str]:
    """Name the generations in scope that may owe MLflow records, sorted by generation ID.

    These are generations with a bound summary run, and published generations that have
    tracking state or whose validated publication read its evidence from MLflow.

    :param Experiment experiment: Configured experiment.
    :param str | None scope: One generation, or ``None`` for every generation.
    :param str | None skip: Generation left out, a live invocation's own.
    :return list[str]: Generation IDs, without ``skip``.
    """
    from phasesweep.engine.paths import _experiment_dir, _generations_dir
    from phasesweep.engine.publication import _validate_generation

    root = tracking_root(experiment)
    bound = {
        parent.parent.name for parent in root.glob(f"{scope or '*'}/{GENERATION_BINDING_FILE}")
    }
    tracked = {path.name for path in root.glob(scope or "*") if path.is_dir()} - bound
    published = {name for name in tracked if _published(experiment, name)}
    if (root / SOURCE_FILE).is_file():
        known = bound | tracked | {skip}
        for directory in _generations_dir(_experiment_dir(experiment)).glob(scope or "*"):
            name = directory.name
            if name in known or not directory.is_dir() or not _published(experiment, name):
                continue
            try:
                publication = _validate_generation(experiment, name)
            except PhaseSweepError:
                # Status also counts through here. Only a validated publication identifies
                # the evidence source of a generation without any tracking records.
                continue
            evidence = publication.metric.get("objective_evidence")
            if isinstance(evidence, Mapping) and evidence.get("kind") == "mlflow":
                published.add(name)
    return sorted((bound | published) - {skip})


def _unbound_summaries(experiment: Experiment, generation_ids: Iterable[str]) -> list[str]:
    """Name the published generations whose summary run is neither bound nor being created.

    :param Experiment experiment: Configured experiment.
    :param Iterable[str] generation_ids: Generations to check.
    :return list[str]: Those generations, in the order given.
    """
    return [
        generation_id
        for generation_id in generation_ids
        if not summary_binding_path(experiment, generation_id).is_file()
        and not (
            tracking_root(experiment) / generation_id / PENDING_GENERATION_BINDING_FILE
        ).exists()
        and _published(experiment, generation_id)
    ]


def _stage_outstanding(
    experiment: Experiment,
    ledger: ValidatedLedger,
    generation_ids: list[str],
    *,
    unresolved: dict[str, TrackingSyncRefusedError],
) -> None:
    """Save every record ended generations still owe their MLflow runs, sending nothing.

    :param Experiment experiment: Configured experiment whose target the tree recorded.
    :param ValidatedLedger ledger: The experiment's validated ledger, holding the attempts' trials.
    :param list[str] generation_ids: Ended generations from :func:`_delivery_generations`.
    :param dict[str, TrackingSyncRefusedError] unresolved: Collects each generation whose
        outcomes stay unsaved; a generation already in it is skipped.
    :raises OSError: A record cannot be read or written.
    :raises PublicationIntegrityError: A published generation's artifacts no longer validate.
    """
    # One lifecycle read per generation, and only an outcome that needs it reports it unreadable.
    recorded = {
        generation_id: _generation_publication_record(experiment, generation_id)
        for generation_id in generation_ids
        if generation_id not in unresolved
    }
    published = [name for name, record in recorded.items() if record.state == "published"]
    ended = [name for name in generation_ids if name not in published]
    rebuilt = ended if experiment.persistent else generation_ids
    _rebuild_attempt_intents(experiment, ledger, rebuilt, unresolved=unresolved, recorded=recorded)
    for generation_id in ended:
        # A summary-run record already saved is kept, its lifecycle record unread.
        if (
            summary_binding_path(experiment, generation_id).is_file()
            and not delivery_record_path(experiment, generation_id, SUMMARY_RECORD).exists()
            and (status := _ended_status(experiment, generation_id, unresolved, recorded))
        ):
            _save_failure_summary(experiment, generation_id, *status)
    for generation_id in published:
        _save_reading(experiment, ledger, generation_id, ended=True)


def _deliver_outstanding(
    experiment: Experiment,
    ledger: ValidatedLedger,
    *,
    scope: str | None,
    skip: str | None,
    worker_generation: str | None,
    tally: DeliveryTally,
    errors: list[TrackingSyncRefusedError],
    resolve: bool = False,
    own: list[Path] | None = None,
    published: bool = False,
    deadline: float | None = None,
) -> None:
    """Stage, then search, create and send what every ended generation in scope owes MLflow.

    The caller holds the experiment lock. Nothing is requested when nothing is pending or
    ``tally`` has stopped sending, and a closing run's own records are sent last.

    :param Experiment experiment: Configured MLflow-backed experiment.
    :param ValidatedLedger ledger: The experiment's validated ledger, holding the attempts' trials.
    :param str | None scope: One generation, or ``None`` for every generation.
    :param str | None skip: Generation left out, a live invocation's own.
    :param str | None worker_generation: Generation the workers register under, or ``None`` for
        each record's own.
    :param DeliveryTally tally: The delivery this pass belongs to.
    :param list[TrackingSyncRefusedError] errors: Collects local record failures.
    :param bool resolve: Check the target before the first request, for a caller that has not
        checked it in this invocation, defaults to False. A creation search always checks it.
    :param list[Path] | None own: A closing run's own saved records, defaults to None.
    :param bool published: The closing run ``skip`` names published its generation, defaults
        to False.
    :param float | None deadline: Absolute run deadline every request is cut at, defaults to
        None.
    :raises TrackingTargetUnavailableError: The target did not resolve or is not where the
        tree's runs are; nothing else is sent.
    :raises ProcessCleanupUncertainError: A search or upload worker's cleanup is uncertain.
    :raises PublicationIntegrityError: A published generation's artifacts no longer validate.
    """
    from phasesweep.engine.trial import _environment_identity

    assert experiment.mlflow is not None
    unresolved: dict[str, TrackingSyncRefusedError] = {}
    try:
        generations = _delivery_generations(experiment, scope, skip)
        _stage_outstanding(experiment, ledger, generations, unresolved=unresolved)
        if published and skip is not None:
            _save_reading(experiment, ledger, skip, ended=False)
            own = _pending_records(experiment, skip)
        creations = pending_creation_records(experiment, scope, skip=skip)
        # A closing run that published without launching has its summary run created here too.
        summaries = [*generations, *([skip] if skip is not None and own is not None else [])]
        unbound = [] if creations else _unbound_summaries(experiment, summaries)
        own_pending = [path for path in own or [] if _read_delivery(path).pending]
        pending = _pending_records(experiment, scope, skip=skip, shared=True)
        if not tally.sending or not (creations or unbound or pending or own_pending):
            return
        environment = _environment_identity(experiment, experiment.phases[0].name).values
        experiment_id = None
        # A send reaches a recorded run by its ID and a summary creation checks the target
        # itself, but a creation search acts on the configured experiment. A miss in
        # another store would retire the intent even though the run exists.
        if resolve or creations:
            owner = worker_generation or record_generation(creations[0])
            _, experiment_id = require_tracking_target(
                experiment,
                generation_id=owner,
                environment=environment,
                deadline=deadline,
                resolve_only=True,
            )
        if creations:
            left = "left pending" if skip is None else "left by earlier runs"
            report.info(ReportText(f"MLflow: checking {count_text(0, len(creations))} {left}."))
            resolve_pending_creations(
                experiment,
                environment,
                scope,
                skip=skip,
                worker_generation=worker_generation,
                errors=errors,
                tally=tally,
                deadline=deadline,
            )
            # An expired miss can leave a published generation needing a new summary run.
            unbound = _unbound_summaries(experiment, summaries)
        if unbound:
            _bind_summaries(
                experiment,
                unbound,
                environment,
                experiment_id=experiment_id,
                worker_generation=worker_generation,
                tally=tally,
                deadline=deadline,
            )
        if creations or unbound:
            # A run a search bound or a summary run just created gets its records now.
            _stage_outstanding(
                experiment,
                ledger,
                _delivery_generations(experiment, scope, skip),
                unresolved=unresolved,
            )
            if skip is not None and skip in unbound:
                _save_reading(experiment, ledger, skip, ended=False)
                own_pending = _pending_records(experiment, skip)
            pending = _pending_records(experiment, scope, skip=skip, shared=True)
        if tally.sending and (pending or own_pending):
            total = len(pending) + len(own_pending)
            earlier = " left pending" if skip is None else ""
            if skip is not None and pending:
                earlier = f", {len(pending)} of them" if own_pending else ""
                earlier += " left pending by earlier runs"
            report.info(ReportText(f"MLflow: sending {count_text(total, 0)}{earlier}."))
        sent = {_read_delivery(path).binding.get("attempt_id") for path in pending + own_pending}

        def confirm(owner: str, runs: list[RunBinding]) -> frozenset[str]:
            return absent_runs(
                experiment,
                runs,
                generation_id=owner,
                environment=environment,
                deadline=deadline,
                resolve_only=True,
            )

        _send(
            experiment,
            pending + own_pending,
            environment,
            worker_generation=worker_generation,
            tally=tally,
            counted=set(pending),
            newest=_shown_attempts(experiment, {item for item in sent if isinstance(item, str)}),
            deadline=deadline,
            confirm=confirm,
        )
    finally:
        errors.extend(unresolved.values())


def owed_summaries(experiment: Experiment, scope: str | None = None) -> tuple[list[str], list[str]]:
    """Name the generations in scope whose summary run still owes MLflow its record.

    :param Experiment experiment: MLflow-backed experiment.
    :param str | None scope: One generation, or ``None`` for every generation.
    :return tuple[list[str], list[str]]: The generations whose bound summary run has no record,
        and the published ones whose summary run is neither bound nor being created, each sorted.
    """
    generations = _delivery_generations(experiment, scope, None)
    unsaved = [
        generation_id
        for generation_id in generations
        if summary_binding_path(experiment, generation_id).is_file()
        and not delivery_record_path(experiment, generation_id, SUMMARY_RECORD).exists()
    ]
    return unsaved, _unbound_summaries(experiment, generations)


def deliver_ended_generations(
    experiment: Experiment,
    ledger: ValidatedLedger,
    generation_id: str,
    tally: DeliveryTally,
    *,
    recovering: bool = False,
    own: list[Path] | None = None,
    published: bool = False,
    deadline: float | None = None,
) -> None:
    """Deliver what every ended generation owes MLflow, turning each failure into a warning.

    :param Experiment experiment: MLflow-backed experiment.
    :param ValidatedLedger ledger: The caller's ledger, holding the trials the records describe.
    :param str generation_id: The calling run's generation, or for ``recover-run`` the run it
        recovers; workers register under it.
    :param DeliveryTally tally: The caller's delivery.
    :param bool recovering: The caller is ``recover-run``: ``generation_id``'s records are sent
        with the rest and the target is resolved first, defaults to False.
    :param list[Path] | None own: The calling run's own saved records, defaults to None.
    :param bool published: The calling run published its generation, defaults to False.
    :param float | None deadline: Absolute run deadline every request is cut at, defaults to
        None.
    :raises ProcessCleanupUncertainError: A search or upload worker's cleanup is uncertain.
    """
    skip = None if recovering else generation_id
    checked = not recovering and summary_binding_path(experiment, generation_id).is_file()
    errors: list[TrackingSyncRefusedError] = []
    try:
        _deliver_outstanding(
            experiment,
            ledger,
            scope=None,
            skip=skip,
            worker_generation=generation_id,
            tally=tally,
            errors=errors,
            resolve=not checked,
            own=own,
            published=published,
            deadline=deadline,
        )
    except ProcessCleanupUncertainError:
        raise
    except PhaseSweepError as exc:
        tally.sending = False
        log.warning("%s %s", exc, operator_step(exc))
    except (OSError, ValueError) as exc:
        tally.sending = False
        log.warning(
            "MLflow: records were not all sent (%s). Once that is resolved, run %s.",
            str(exc).rstrip("."),
            SYNC_TRACKING_STEP,
        )
    finally:
        for error in errors:
            log.warning("%s %s", error, operator_step(error))


def deliver_closeout(
    experiment: Experiment,
    ledger: ValidatedLedger,
    generation_id: str,
    *,
    error: BaseException | None = None,
    published: bool = False,
    tally: DeliveryTally | None = None,
) -> None:
    """Save a closing run's own MLflow records, send what is pending, and log the closing lines.

    A run that failed before its target check, found its tracker silent or is shutting down
    only saves.

    :param Experiment experiment: MLflow-backed experiment.
    :param ValidatedLedger ledger: The run's ledger, holding its trials and those it settled.
    :param str generation_id: The closing run's generation.
    :param BaseException | None error: The run's primary failure, defaults to None.
    :param bool published: A run that ended normally published ``generation_id``, defaults to
        False.
    :param DeliveryTally | None tally: The run's delivery so far, or ``None`` for a fresh one.
    :raises OSError: A failed run's own record cannot be read or written.
    :raises ProcessCleanupUncertainError: An upload worker's cleanup is uncertain.
    """
    # A run binds its summary run in its first target check.
    checked = summary_binding_path(experiment, generation_id).is_file()
    tally = DeliveryTally() if tally is None else tally
    tally.sending = error is None or (
        checked
        and not isinstance(
            error,
            (
                TrackingTargetUnavailableError,
                WorkerPreparationError,
                PhaseSweepShutdown,
                KeyboardInterrupt,
            ),
        )
    )
    try:
        own = [] if error is None else _save_failed(experiment, generation_id, error, ledger)
        deliver_ended_generations(
            experiment,
            ledger,
            generation_id,
            tally,
            own=own,
            published=error is None and published,
        )
    finally:
        report_delivery(experiment, generation_id, tally)


def report_delivery(
    experiment: Experiment,
    generation_id: str,
    tally: DeliveryTally,
    *,
    recovering: bool = False,
) -> None:
    """Log what live closeout or recovery delivered and what stays pending.

    :param Experiment experiment: MLflow-backed experiment.
    :param str generation_id: The live or recovered run's generation.
    :param DeliveryTally tally: The run's delivery, both passes.
    :param bool recovering: Whether delivery includes the recovered run's records, defaults to False.
    """
    try:
        counts = delivery_counts(experiment)
        earlier = counts.pending - delivery_counts(experiment, generation_id).pending
    except (OSError, ValueError) as exc:
        log.warning("MLflow: %s.", uncounted_records(exc))
        return
    if tally.delivered or tally.settled:
        done = count_text(tally.delivered, tally.settled, verbs=("delivered ", "settled "))
        left = "left pending" if recovering else "left pending by earlier runs"
        report.info(ReportText(f"MLflow: {done} {left}."))
    if counts.pending:
        log.warning(
            "MLflow: %s pending%s; results are saved locally. %s",
            count_text(counts.records, counts.creations),
            f" ({earlier} from earlier runs)" if earlier else "",
            send_pending_text(counts.pending, tally.refused),
        )


class DeliveryCounts(NamedTuple):
    """What a scope still owes MLflow, records and creations apart, and what it delivered."""

    records: int
    """Delivery records still to be sent."""
    creations: int
    """Unconfirmed run creations still to be settled by a search."""
    delivered: int
    """Delivery records MLflow accepted."""

    @property
    def pending(self) -> int:
        """Return everything still owed: the pending records and creations together."""
        return self.records + self.creations


def delivery_counts(
    experiment: Experiment,
    generation_id: str | None = None,
    *,
    shared: bool = False,
    live: str | None = None,
) -> DeliveryCounts:
    """Count pending delivery records and run creations, and delivered records.

    An ended run whose bound summary run has no delivery record adds one pending record.

    :param Experiment experiment: Local namespace.
    :param str | None generation_id: Optional generation filter.
    :param bool shared: Count the earlier uploads that a scoped sync also retries.
    :param str | None live: A run known to be live, whose summary run is saved at its closeout.
    :raises OSError: A record cannot be read.
    :raises ValueError: A record is malformed.
    :return DeliveryCounts: Pending records and creations, and delivered records.
    """
    states = [_read_delivery(path).state for path in _records(experiment, generation_id)]
    records = (
        len(_pending_records(experiment, generation_id, shared=True))
        if shared and generation_id is not None
        else states.count("pending")
    )
    # A published generation's summary run still to be created counts as an unconfirmed creation.
    unsaved, unbound = owed_summaries(experiment, generation_id)
    creations = len(pending_creation_records(experiment, generation_id)) + len(unbound)
    owed = records + sum(generation != live for generation in unsaved)
    # A dropped record's run is gone for good: it is owed nowhere and was delivered nowhere.
    return DeliveryCounts(owed, creations, len(states) - records - states.count("dropped"))


def require_mlflow_block(experiment: Experiment) -> None:
    """Refuse ``sync-tracking`` for a config without an ``mlflow`` block.

    The command checks this before it looks for a study, since a run of this config would add
    no block and the refusal stays true after it.

    :param Experiment experiment: The config the command was given.
    :raises TrackingSyncRefusedError: The config has no ``mlflow`` block.
    """
    if experiment.mlflow is None:
        raise TrackingSyncRefusedError(
            "sync-tracking needs an `mlflow` block, and this config has none.",
            remediation=(
                "Pass the config the sweep ran with; `phasesweep explain mlflow` describes the block."
            ),
        )


def sync_tracking(
    experiment: Experiment,
    generation_id: str | None = None,
    *,
    tally: DeliveryTally | None = None,
    new_store: bool = False,
) -> dict[str, int]:
    """Save and send what ended generations owe MLflow, without selecting or training.

    :param Experiment experiment: Matching source experiment configuration.
    :param str | None generation_id: Generation to deliver, or ``None`` for every generation.
    :param DeliveryTally | None tally: Receives what the requests met, or ``None`` for a fresh
        one.
    :param bool new_store: First give up the store that held the experiment's newest summary
        run, on the operator's word that it is gone for good, defaults to False.
    :raises ValueError: The generation name is unsafe, or a delivery record is malformed.
    :raises TrackingSyncRefusedError: The config has no ``mlflow`` block, no deliveries exist,
        or a local record is unreadable.
    :raises TrackingTargetUnavailableError: The target check refused summary creation or a
        creation search, or ``new_store`` found no configured experiment to continue in.
    :raises ArtifactRootConflictError: The tree records another owner or another format, or is
        a copy sharing what it writes or signals with its standing original; nothing is written.
    :raises StudySchemaMismatchError: The ledger holds unsupported study state; nothing is written.
    :raises StudyStorageUnavailableError: An unbound tree's ledger cannot be inspected.
    :raises ProcessCleanupUncertainError: A tracking worker's cleanup is uncertain.
    :raises PhaseSweepError: The MLflow SDK is not installed, or a published
        generation's artifacts no longer validate.
    :return dict[str, int]: Remaining pending and delivered counts in that scope.
    """
    from phasesweep.config.common import _validate_safe_name
    from phasesweep.engine.artifact_roots import refuse_copy_sharing_original
    from phasesweep.engine.cleanup import RecoveryPass
    from phasesweep.engine.ledger import validate_ledger
    from phasesweep.engine.locking import _experiment_lock
    from phasesweep.tracking.mlflow import require_mlflow_sdk

    if generation_id is not None:
        _validate_safe_name("generation", generation_id)
    require_mlflow_block(experiment)
    require_mlflow_sdk()
    with signal_handler_scope(), _experiment_lock(experiment):
        # Refuse a tree this checkout cannot own before anything here writes to it.
        ledger = validate_ledger(experiment)
        refuse_copy_sharing_original(experiment, ledger.recorded_root)
        # A later run registers its own workers even when they send an earlier run's records.
        RecoveryPass(experiment, confirm=True).registry(tracking_only=True)
        if new_store:
            from phasesweep.engine.trial import _environment_identity

            environment = _environment_identity(experiment, experiment.phases[0].name).values
            report.info(ReportText(give_up_store(experiment, environment)))
        root = tracking_root(experiment)
        had_creations = bool(pending_creation_records(experiment, generation_id))
        errors: list[TrackingSyncRefusedError] = []
        # The lock rules out a live invocation, so every unpublished generation here has ended.
        _deliver_outstanding(
            experiment,
            ledger,
            scope=generation_id,
            skip=None,
            worker_generation=None,
            tally=DeliveryTally() if tally is None else tally,
            errors=errors,
        )
        if (
            not errors
            and not had_creations
            and not _records(experiment, generation_id)
            and not any(root.glob(f"{generation_id or '*'}/operations"))
        ):
            raise TrackingSyncRefusedError(
                "No tracking deliveries exist for this scope.",
                remediation=(
                    f"Check --generation {generation_id!r} and pass the `--set` overrides the run "
                    "used; an MCP run's ID is its generation ID."
                    if generation_id is not None
                    else "Pass the config and `--set` overrides the sweep ran with; no run of this "
                    "experiment has saved an MLflow record yet."
                ),
            )
        counts = delivery_counts(experiment, generation_id, shared=True)
        if errors:
            detail = "\n".join(str(error) for error in errors)
            raise TrackingSyncRefusedError.rewrap(
                errors[0], f"{detail}\nDelivered records in scope: {counts.delivered}."
            ) from errors[0]
        return {"pending": counts.pending, "delivered": counts.delivered}
