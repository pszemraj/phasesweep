"""Durable MLflow run bindings and engine-facing supervised operations."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from phasesweep.engine.errors import TrackingSyncRefusedError, TrackingTargetUnavailableError
from phasesweep.errors import (
    FRESH_STUDY,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
)
from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION, SOURCE_SCHEMA_VERSION
from phasesweep.runtime.files import private_atomic_write_text, unlink_durably
from phasesweep.runtime.json import (
    JsonObject,
    json_list,
    json_map,
    json_path,
    json_required,
    json_text,
    strict_json_loads,
    versioned_object,
)
from phasesweep.runtime.reaper import PROCESS_IDENTITY_FILE, recorded_process_check
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import servicing_shutdown_signal
from phasesweep.runtime.terminal import command_line, plural
from phasesweep.tracking.mlflow import (
    OperationOutcomeUnknownError,
    OperationRejectedError,
    OperationUnavailableError,
    holds_run,
    identity_tags,
    request_operation,
    verify_remote,
)
from phasesweep.tracking.records import validate_binding, validate_identity

if TYPE_CHECKING:
    from phasesweep.config.models import Experiment
    from phasesweep.engine.state import Winner
    from phasesweep.tracking.mlflow import _SdkClient
    from phasesweep.tracking.records import (
        CreateAction,
        FindAction,
        PendingCreation,
        ResolveAction,
        RunBinding,
        RunIdentity,
        SourceRecord,
        TrackingAction,
    )

log = logging.getLogger(__name__)
BINDING_FILE = "mlflow-binding.json"
# The identity an attempt's run must carry, persisted before it launches.
EXPECTED_BINDING_FILE = "mlflow-expected.json"
GENERATION_BINDING_FILE = "generation-binding.json"
INHERITS_FILE = "mlflow-inherits.json"
_TRACKING_DIR = "tracking"
# Attempt metadata is owned by its generation, even when its payload cannot be read.
_TRACKING_ATTEMPTS_DIR = "attempts"
# The address the tree's bound runs were last found at and their experiment ID, under the
# tracking root.
SOURCE_FILE = "source.json"
# Delivery records live in this directory of their generation's tracking directory. The summary
# run's is named SUMMARY_RECORD, the others attempt-<attempt id> and winner-<phase>.
DELIVERY_DIR = "delivery"
SUMMARY_RECORD = "generation"
_PENDING_SUFFIX = ".pending.json"
PENDING_ATTEMPT_BINDING_FILE = Path(BINDING_FILE).with_suffix(_PENDING_SUFFIX).name
PENDING_GENERATION_BINDING_FILE = Path(GENERATION_BINDING_FILE).with_suffix(_PENDING_SUFFIX).name
_PARENT_LOCK = threading.RLock()
# MLflow stores the display name in a 250-character SQL column.
_MLFLOW_RUN_NAME_MAX_LENGTH = 250
# Failures that say nothing about a request's subject: MLflow gave no answer, or the worker's
# answer was lost.
_NO_ANSWER = (TimeoutError, OperationUnavailableError, OperationOutcomeUnknownError)


def sync_tracking_command(run_id: str | None = None) -> str:
    """Return the operator's command that sends a run's pending MLflow records.

    An MCP run has no ``--set`` overrides, so the config it launched with is the whole input.

    :param str | None run_id: MCP run whose records are sent, or ``None`` for every generation.
    :return str: The command with a ``CONFIG`` placeholder, without backticks.
    """
    scope = () if run_id is None else ("--generation", run_id)
    return command_line("sync-tracking", "CONFIG", *scope)


# The command that sends what a run left pending, as every line a run logs names it. These lines
# also reach run.log and an MCP runner's log, where the config path is not known, so they write
# CONFIG; the CLI prints the command as typed, overrides included, after a run that leaves work
# pending. Without the overrides a run used, sync-tracking's own refusals name them.
SYNC_TRACKING_STEP = f"`{sync_tracking_command()}`"
# The operator's word that the store holding the experiment's runs is gone for good; nothing else
# moves a study to another store, because a store served by mistake looks the same.
_NEW_STORE_COMMAND = command_line("sync-tracking", "CONFIG", "--new-store")


def _new_store_step(experiment: Experiment, resolves: bool) -> str:
    """Name the step past a store that is gone for good, in one hop from the store served now.

    :param Experiment experiment: The configured target, whose selector names the experiment.
    :param bool resolves: Whether the configured experiment resolves in the store served now;
        PhaseSweep never creates it, so otherwise the step starts with providing it.
    :return str: The sentence.
    """
    if resolves:
        return (
            f"If that store is gone for good, run `{_NEW_STORE_COMMAND}` to continue in the store "
            "served now; finished trials keep their recorded results."
        )
    return (
        f"If that store is gone for good, {_unresolved_experiment_step(experiment)}, then run "
        f"`{_NEW_STORE_COMMAND}` to continue there; finished trials keep their recorded results."
    )


def _unresolved_experiment_step(experiment: Experiment) -> str:
    """Say how the configured experiment comes to resolve in the store served now.

    MLflow assigns an experiment's ID when it creates one, so an ID that does not resolve is
    pointed at an existing experiment instead of created.

    :param Experiment experiment: The configured target.
    :return str: The clause, lower-case.
    """
    assert experiment.mlflow is not None
    if experiment.mlflow.experiment_id is not None:
        return (
            "set `mlflow.experiment_id` to an experiment of the store served now, or select one "
            "by `mlflow.experiment_name`"
        )
    return "create the experiment in the store served now"


# The step for a target check MLflow gave no answer to: a down server and a wrong URI look alike.
NO_ANSWER_STEP = "Start the MLflow server or correct `mlflow.tracking_uri`, then run again."


@dataclass
class DeliveryTally:
    """What one MLflow delivery has met: a run's two passes, recover-run's or sync-tracking's."""

    sending: bool = True
    """Whether requests may still be made; once False, later steps only save."""
    unanswered: str | None = None
    """Why MLflow gave no answer, once a request got none; sync-tracking's error states it."""
    delivered: int = 0
    """Records of ended generations delivered."""
    settled: int = 0
    """Unconfirmed run creations settled: bound to the run a search found, or retired."""
    refused: set[Path] = field(default_factory=set)
    """Records and creations MLflow last refused, each warned about once; they stay pending."""

    def warn_failure(
        self,
        experiment: Experiment,
        path: Path,
        exc: BaseException,
        *,
        state: str = "is pending",
        waiting: str,
    ) -> bool:
        """Record one failed request, warn about it, and say whether the pass ends here.

        A shutdown and a refusal this delivery already met are not warned about.

        :param Experiment experiment: The delivery's MLflow-backed experiment.
        :param Path path: The delivery record or creation intent the request was for.
        :param BaseException exc: The request's error.
        :param str state: What the warning says of ``path``, defaults to ``is pending``.
        :param str waiting: What else waits when MLflow gave no answer, or an empty string.
        :return bool: Whether the pass ends: on a shutdown or when MLflow gave no answer.
        :raises WorkerPreparationError: A confirmed non-send needs the local cache repaired.
        """
        if isinstance(exc, WorkerPreparationError):
            raise exc
        if servicing_shutdown_signal() is not None:
            self.sending = False
            return True
        also = ""
        if gave_no_answer(exc):
            self.sending = False
            self.unanswered = unready_target_text(experiment, exc)
            also = f" MLflow did not answer, so {waiting} too." if waiting else ""
        elif isinstance(exc, OperationRejectedError):
            if path in self.refused:
                return False
            self.refused.add(path)
        generation = record_generation(path)
        if path.name == PENDING_GENERATION_BINDING_FILE:
            name = f"the summary-run creation record of generation {generation}"
        elif path.name == PENDING_ATTEMPT_BINDING_FILE:
            name = (
                f"the run-creation record of attempt {path.parent.name} of generation {generation}"
            )
        elif path.stem == SUMMARY_RECORD:
            name = f"the summary record of generation {generation}"
        else:
            name = f"{path.stem.split('-', 1)[0]} record {path.stem} of generation {generation}"
        log.warning("MLflow: %s %s (%s).%s", name, state, str(exc).rstrip("."), also)
        return not self.sending


def gave_no_answer(exc: BaseException) -> bool:
    """Tell a request MLflow gave no answer to from one it answered with a failure.

    A creation no search could confirm is raised from the error that lost its answer.

    :param BaseException exc: The failed request's error.
    :return bool: Whether ``exc`` or its cause is a no-answer failure.
    """
    return isinstance(exc, _NO_ANSWER) or isinstance(exc.__cause__, _NO_ANSWER)


def record_generation(path: Path) -> str:
    """Name the generation that owns a delivery record or creation intent, from its location.

    :param Path path: A delivery record or a creation intent under the tracking root.
    :return str: The generation directory's name.
    """
    depth = {PENDING_GENERATION_BINDING_FILE: 0, PENDING_ATTEMPT_BINDING_FILE: 2}.get(path.name, 1)
    return path.parents[depth].name


def count_text(records: int, creations: int, *, verbs: tuple[str, str] = ("", "")) -> str:
    """Count delivery records and unconfirmed run creations in the words every MLflow line uses.

    :param int records: Delivery records.
    :param int creations: Unconfirmed run creations, the intents a search settles.
    :param tuple[str, str] verbs: Words put before the record count and the creation count.
    :return str: For example ``2 records and 1 unconfirmed run creation``; ``0 records`` when
        both are zero.
    """
    parts = [f"{verbs[0]}{plural(records, 'record')}"] if records or not creations else []
    if creations:
        parts.append(f"{verbs[1]}{plural(creations, 'unconfirmed run creation')}")
    return " and ".join(parts)


def refused_text(refused: Collection[Path]) -> str:
    """Say what MLflow refused in a delivery and where each cause was logged.

    :param Collection[Path] refused: The records and creation intents MLflow refused.
    :return str: A sentence with a leading space, or an empty string when none were refused.
    """
    if not refused:
        return ""
    creations = sum(path.name.endswith(_PENDING_SUFFIX) for path in refused)
    what = count_text(len(refused) - creations, creations, verbs=("", "the search for "))
    where = "its cause is in its warning" if len(refused) == 1 else "each cause is in its warning"
    return f" MLflow refused {what}; {where} above."


def send_pending_text(pending: int, refused: Collection[Path]) -> str:
    """Close a line that counted what stays pending with the step that sends it.

    :param int pending: Records and unconfirmed run creations still pending, at least one.
    :param Collection[Path] refused: What MLflow refused in this delivery.
    :return str: The sentence naming the sync-tracking command, then what MLflow refused.
    """
    them = "it" if pending == 1 else "them"
    return f"Send {them} with {SYNC_TRACKING_STEP}.{refused_text(refused)}"


def tracking_root(experiment: Experiment) -> Path:
    """Return mutable tracking state outside scientific generation manifests.

    :param Experiment experiment: Local experiment namespace.
    :return Path: Tracking state root.
    """
    from phasesweep.engine.paths import _experiment_dir

    return _experiment_dir(experiment) / _TRACKING_DIR


def attempt_tracking_dir(artifact_root: Path, generation_id: str, attempt_id: str) -> Path:
    """Locate an attempt's native run metadata in its generation's tracking state.

    :param Path artifact_root: Experiment's artifact directory.
    :param str generation_id: Generation that owns this attempt.
    :param str attempt_id: Attempt whose tracking metadata is addressed.
    :return Path: Directory for the native binding, expected identity and inheritance record.
    """
    return artifact_root / _TRACKING_DIR / generation_id / _TRACKING_ATTEMPTS_DIR / attempt_id


def attempt_tracking_records(
    experiment: Experiment, filename: str, generation_id: str | None
) -> list[Path]:
    """List one kind of MLflow attempt record in the requested generation scope.

    :param Experiment experiment: Experiment owning the tracking state.
    :param str filename: File name within each attempt's metadata directory.
    :param str | None generation_id: Generation to inspect, or ``None`` for all generations.
    :return list[Path]: Matching files in path order, without opening their payloads.
    """
    scope = generation_id or "*"
    return sorted(tracking_root(experiment).glob(f"{scope}/{_TRACKING_ATTEMPTS_DIR}/*/{filename}"))


def summary_binding_path(experiment: Experiment, generation_id: str) -> Path:
    """Locate a generation's summary-run binding; the summary run is bound once it is a file.

    :param Experiment experiment: Local experiment namespace.
    :param str generation_id: The generation.
    :return Path: The binding's path, whether or not it exists.
    """
    return tracking_root(experiment) / generation_id / GENERATION_BINDING_FILE


def delivery_record_path(experiment: Experiment, generation_id: str, name: str) -> Path:
    """Locate one delivery record of a generation.

    :param Experiment experiment: Local experiment namespace.
    :param str generation_id: The generation the record belongs to.
    :param str name: The record's name: :data:`SUMMARY_RECORD`, ``attempt-<attempt id>`` or
        ``winner-<phase>``.
    :return Path: The record's path, whether or not it exists.
    """
    return tracking_root(experiment) / generation_id / DELIVERY_DIR / f"{name}.json"


def write_record(path: Path, record: Mapping[str, object]) -> None:
    """Atomically persist private tracking state.

    :param Path path: Record destination.
    :param Mapping[str, object] record: JSON-compatible payload.
    """
    private_atomic_write_text(path, json_text(dict(record)), private_dir=False)


def read_record(path: Path, *, schema_version: int = MLFLOW_RECORD_SCHEMA_VERSION) -> JsonObject:
    """Read a current-format tracking record.

    :param Path path: Record to read.
    :param int schema_version: Required local record version, defaults to
        :data:`~phasesweep.formats.MLFLOW_RECORD_SCHEMA_VERSION`.
    :raises ValueError: The record does not use the current format.
    :return JsonObject: Decoded current-format record.
    """
    return versioned_object(
        strict_json_loads(path.read_text(encoding="utf-8")),
        record=f"MLflow tracking record {path}",
        version=schema_version,
    )


def read_binding(directory: Path, name: str = BINDING_FILE) -> RunBinding:
    """Load a local run binding.

    :param Path directory: Directory holding the binding.
    :param str name: Binding file name; an attempt's by default.
    :return RunBinding: Validated binding.
    """
    return validate_binding(read_record(directory / name))


def read_attempt_binding(
    directory: Path, *, generation_id: str, attempt_id: str, overrides_sha256: str
) -> RunBinding:
    """Read the native run bound to an attempt and its resolved overrides.

    :param Path directory: Directory holding the binding and expected launch identity.
    :param str generation_id: Generation that launched the attempt.
    :param str attempt_id: Attempt whose evidence is being read.
    :param str overrides_sha256: Digest of its resolved trainer input.
    :raises ValueError: The binding disagrees with the launch identity or the attempt.
    :return RunBinding: The verified binding.
    """
    binding = read_binding(directory)
    expected = read_record(directory / EXPECTED_BINDING_FILE)
    if (
        binding["generation_id"] != generation_id
        or binding["attempt_id"] != attempt_id
        or binding["overrides_sha256"] != overrides_sha256
        or any(binding.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("MLflow binding belongs to a different attempt or target.")
    return binding


def bind_mlflow_run(run_id: str) -> None:
    """Bind a trainer-created MLflow run to the current PhaseSweep attempt.

    Call once inside the trainer's active run, before logging evaluations.

    :param str run_id: Real run ID returned by the trainer's MLflow logger.
    :raises ValueError: The run conflicts with the current attempt or experiment.
    """
    from mlflow import MlflowClient

    directory = attempt_tracking_dir(
        Path(os.environ["PHASESWEEP_TRIAL_DIR"]).parent.parent,
        os.environ["PHASESWEEP_GENERATION_ID"],
        os.environ["PHASESWEEP_ATTEMPT_ID"],
    )
    expected = read_record(directory / EXPECTED_BINDING_FILE)
    if (
        expected["run_mode"] != "trainer"
        or expected["attempt_id"] != os.environ["PHASESWEEP_ATTEMPT_ID"]
        or expected["generation_id"] != os.environ["PHASESWEEP_GENERATION_ID"]
        or expected["overrides_sha256"] != os.environ["PHASESWEEP_OVERRIDES_SHA256"]
    ):
        raise ValueError("MLflow binding helper requires this trainer-owned attempt.")
    binding = validate_binding({**expected, "run_id": run_id})
    if (directory / BINDING_FILE).exists() and read_binding(directory) != binding:
        raise ValueError("This attempt is already bound to another MLflow run.")
    client: _SdkClient = MlflowClient(tracking_uri=binding["tracking_uri"])
    run = client.get_run(run_id)
    if run.info.experiment_id != expected["experiment_id"] or run.info.lifecycle_stage != "active":
        raise ValueError("Trainer MLflow run belongs to a different experiment.")
    if run.info.status != "RUNNING":
        raise ValueError("Bind the trainer's MLflow run while it is still RUNNING.")
    # A trainer can wait for a GPU after the controller checked its target.
    if not holds_run(client, read_binding(directory.parent.parent, GENERATION_BINDING_FILE)):
        raise ValueError("The MLflow store does not hold this generation's summary run.")
    tags = identity_tags(binding)
    if any(key in run.data.tags and run.data.tags[key] != value for key, value in tags.items()):
        raise ValueError("Trainer MLflow run already belongs to another attempt.")
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
    verify_remote(client.get_run(run_id), binding)
    write_record(directory / BINDING_FILE, binding)


def read_inherits(directory: Path) -> dict[str, str]:
    """Load the native run of each parent winner an attempt inherited.

    :param Path directory: Attempt's tracking directory.
    :raises ValueError: The record is not a mapping of phase names to run IDs.
    :return dict[str, str]: Run ID by parent phase name.
    """
    inherits = json_map(read_record(directory / INHERITS_FILE).get("inherits"), str)
    if inherits is None:
        raise ValueError("MLflow inherited-run record is malformed.")
    return inherits


def operation_deadline(experiment: Experiment, deadline: float | None = None) -> float:
    """Cap tracking work by its timeout and any remaining execution budget.

    :param Experiment experiment: Experiment with MLflow settings.
    :param float | None deadline: Existing absolute execution deadline.
    :return float: Absolute bounded operation deadline.
    """
    assert experiment.mlflow is not None
    stop = time.monotonic() + experiment.mlflow.timeout_seconds
    return min(stop, deadline) if deadline is not None else stop


@contextmanager
def tracking_operation(experiment: Experiment, generation_id: str) -> Iterator[tuple[str, Path]]:
    """Register a tracking worker, retiring the entry only once it never launched or exited clean.

    :param Experiment experiment: Registry owner.
    :param str generation_id: Producing generation.
    :raises ProcessCleanupUncertainError: The lifecycle record is unreadable and
        the body raised nothing; an exception the body raised propagates instead.
    :return Iterator[tuple[str, Path]]: Operation identity and process directory.
    """
    from phasesweep.engine.attempts import _register_tracking_operation, _retire_active_attempt
    from phasesweep.engine.paths import _attempts_dir
    from phasesweep.runtime.process import read_attempt_lifecycle, write_attempt_lifecycle

    operation_id = uuid4().hex
    directory = tracking_root(experiment) / generation_id / "operations" / operation_id
    directory.mkdir(parents=True, exist_ok=True)
    write_attempt_lifecycle(directory, attempt_id=operation_id, state="allocated")
    _register_tracking_operation(
        experiment, operation_id=operation_id, generation_id=generation_id, directory=directory
    )
    body_raised = False
    try:
        yield operation_id, directory
    except BaseException:
        body_raised = True
        raise
    finally:
        try:
            lifecycle = read_attempt_lifecycle(directory, expected_attempt_id=operation_id)
        except ValueError as exc:
            # The body's own failure may already say the worker is unresolved, so it wins.
            if not body_raised:
                entry_path = _attempts_dir(experiment) / f"{operation_id}.json"
                raise ProcessCleanupUncertainError(
                    f"Tracking operation {operation_id} has an unreadable lifecycle record in "
                    f"{directory} ({str(exc).rstrip('.')}); its worker may still be running. "
                    + recorded_process_check(
                        str(directory / PROCESS_IDENTITY_FILE), entry=str(entry_path)
                    ),
                    action=OperatorAction.RESTORE_TREE,
                ) from exc
            log.warning(
                "Tracking operation %s has an unreadable lifecycle record in %s (%s); "
                "its attempt registry entry is kept.",
                operation_id,
                directory,
                str(exc).rstrip("."),
            )
        else:
            if lifecycle is not None and (
                lifecycle.state == "allocated"
                or (lifecycle.state == "exited" and lifecycle.cleanup_confirmed)
            ):
                _retire_active_attempt(experiment, operation_id)


def call_tracking(
    experiment: Experiment,
    generation_id: str,
    request: TrackingAction,
    environment: Mapping[str, str],
    deadline: float | None = None,
) -> JsonObject:
    """Perform a registered tracking-only operation.

    :param Experiment experiment: Experiment with configured tracking.
    :param str generation_id: Operation's generation.
    :param TrackingAction request: Trusted SDK action.
    :param Mapping[str, str] environment: Composed credentials/transport.
    :param float | None deadline: Optional absolute run deadline.
    :return JsonObject: Successful worker response.
    """
    assert experiment.mlflow is not None
    with tracking_operation(experiment, generation_id) as (operation_id, directory):
        return request_operation(
            {"settings": experiment.mlflow.target(), **request},
            operation_id=operation_id,
            directory=directory,
            environment=environment,
            deadline=operation_deadline(experiment, deadline),
        )


def _create_bound(
    experiment: Experiment,
    identity: RunIdentity,
    path: Path,
    environment: Mapping[str, str],
    *,
    run_name: str,
    deadline: float | None,
    worker_generation: str | None = None,
    witness: RunBinding | None = None,
) -> RunBinding:
    """Bind or create an identity's run, saving the creation intent before the request is sent.

    A confirmed rejection or non-send removes this call's new intent. An older intent is
    removed only after a successful search confirms the run or finds none after its creation
    window; an unsuccessful search keeps it for a later call.

    :param Experiment experiment: Configured experiment.
    :param RunIdentity identity: Exact creation identity.
    :param Path path: Durable binding destination.
    :param Mapping[str, str] environment: Composed credentials and transport.
    :param str run_name: Display name for a newly created run, shortened from the front
        to fit the MLflow run name column.
    :param float | None deadline: Existing execution deadline.
    :param str | None worker_generation: Invocation registering the workers, defaulting to the
        identity's own generation.
    :param RunBinding | None witness: The generation's summary run, which the store must still
        hold before an attempt's run is created there, defaults to None. A summary run needs
        none: the target check that precedes it looks the tree's runs up.
    :raises OperationRejectedError: The worker reported that the request failed.
    :raises TrackingTargetUnavailableError: The server lacks ``witness``.
    :raises WorkerPreparationError: The worker cache could not be prepared; nothing was sent.
    :raises RuntimeError: The creation outcome is unresolved.
    :return RunBinding: Bound native run identity.
    """
    if path.exists():
        return read_binding(path.parent, path.name)
    # Keep the attempt or generation suffix in the display name.
    run_name = run_name[-_MLFLOW_RUN_NAME_MAX_LENGTH:]
    pending = path.with_suffix(_PENDING_SUFFIX)
    stop = operation_deadline(experiment, deadline)
    # Set once this call's own request is unconfirmed; from then on the call only searches.
    cause: BaseException | None = None
    while True:
        if cause is not None or pending.exists():
            found = None
            if time.monotonic() < stop:
                found = _settle_pending_creation(
                    experiment,
                    pending,
                    identity,
                    environment,
                    timeout_at=stop,
                    deadline=stop,
                    worker_generation=worker_generation,
                )
            if found is not None:
                return found
            if cause is not None or pending.exists():
                raise RuntimeError(
                    f"MLflow run creation for attempt {identity['attempt_id']} of generation "
                    f"{identity['generation_id']} is unresolved: an earlier request may still "
                    f"create the run. Run {SYNC_TRACKING_STEP} to reconcile it."
                ) from cause
        record: PendingCreation = {
            "schema_version": MLFLOW_RECORD_SCHEMA_VERSION,
            "identity": identity,
        }
        request: CreateAction = {"action": "create", "binding": identity, "run_name": run_name}
        if witness is not None:
            request["witness"] = witness
        write_record(pending, record)
        try:
            created = call_tracking(
                experiment,
                worker_generation or identity["generation_id"],
                request,
                environment,
                stop,
            )
        except (OperationRejectedError, WorkerPreparationError):
            # A refused or unsent request created nothing, so a later call may send it afresh.
            unlink_durably(pending)
            raise
        except (OperationOutcomeUnknownError, TimeoutError) as exc:
            cause = exc
            continue
        if witness is not None and created.get("witness_found") is False:
            unlink_durably(pending)
            # The worker looks the witness up only once the experiment resolved as recorded.
            raise _missing_run(experiment, witness, resolves=True)
        binding = validate_binding(created)
        write_record(path, binding)
        unlink_durably(pending)
        return binding


def _settle_pending_creation(
    experiment: Experiment,
    pending: Path,
    identity: RunIdentity,
    environment: Mapping[str, str],
    *,
    timeout_at: float,
    deadline: float | None,
    worker_generation: str | None,
) -> RunBinding | None:
    """Search read-only for the run a pending creation's request made; bind it, or retire an expired intent.

    An intent with no run is retired only when its request window ended before the search
    started, since a search inside the window may miss a run that appears later.

    :param Experiment experiment: Configured experiment.
    :param Path pending: The creation intent.
    :param RunIdentity identity: The intent's creation identity.
    :param Mapping[str, str] environment: Composed credentials and transport.
    :param float timeout_at: Absolute monotonic time the search stops polling at.
    :param float | None deadline: Existing execution deadline.
    :param str | None worker_generation: Invocation registering the search, or ``None`` for the
        identity's own generation.
    :raises ValueError: The lookup response was malformed.
    :return RunBinding | None: The bound run, or ``None`` when no run carries the identity.
    """
    expired = time.time() >= creation_window_end(experiment, pending)
    source = _read_source(experiment)
    found: JsonObject
    if source is not None and identity["experiment_id"] != source["experiment_id"]:
        # Only sync-tracking --new-store moves the tree to another experiment ID, so this request
        # went to the store given up, and no run in the store served now can carry it.
        found = {"found": False}
    else:
        # An expired request can no longer create its run, so one search answers it; polling
        # would spend the time the create that follows needs.
        request: FindAction = {
            "action": "find",
            "binding": identity,
            "timeout_at": time.monotonic() if expired else timeout_at,
        }
        found = call_tracking(
            experiment,
            worker_generation or identity["generation_id"],
            request,
            environment,
            deadline,
        )
    if found.get("found") is True:
        binding: RunBinding | None = validate_binding(found.get("binding"))
    elif found.get("found") is False and "binding" not in found:
        binding = None
    else:
        raise ValueError("MLflow lookup response did not say whether it found the run.")
    if binding is not None:
        write_record(pending.with_suffix("").with_suffix(".json"), binding)
    if binding is not None or expired:
        unlink_durably(pending)
    return binding


def pending_creation_records(
    experiment: Experiment, generation_id: str | None = None, *, skip: str | None = None
) -> list[Path]:
    """Find the creation intents that have yet to be reconciled.

    :param Experiment experiment: Local namespace.
    :param str | None generation_id: Generation filter, defaulting to every generation.
    :param str | None skip: Generation left out, a live invocation's own, defaults to none.
    :return list[Path]: Pending summary and attempt creation records, in that order.
    """
    scope = generation_id or "*"
    records = sorted(
        tracking_root(experiment).glob(f"{scope}/{PENDING_GENERATION_BINDING_FILE}")
    ) + attempt_tracking_records(experiment, PENDING_ATTEMPT_BINDING_FILE, generation_id)
    if skip is None:
        return records
    return [path for path in records if record_generation(path) != skip]


def creation_window_end(experiment: Experiment, pending: Path) -> float:
    """Say when the lost request of a pending creation can no longer create its run.

    :param Experiment experiment: MLflow-backed experiment, whose ``timeout_seconds`` bounds
        the request.
    :param Path pending: Pending creation intent, written as the request was sent.
    :return float: The window's end, as a ``time.time()`` value.
    """
    settings = experiment.mlflow
    assert settings is not None
    return pending.stat().st_mtime + settings.timeout_seconds


def resolve_pending_creations(
    experiment: Experiment,
    environment: Mapping[str, str],
    generation_id: str | None,
    *,
    skip: str | None,
    worker_generation: str | None,
    errors: list[TrackingSyncRefusedError],
    tally: DeliveryTally,
    deadline: float | None,
) -> None:
    """Search once for the run of each pending creation; bind it, or retire an expired intent.

    :param Experiment experiment: Configured experiment with a verified tracking target.
    :param Mapping[str, str] environment: Composed credentials and transport.
    :param str | None generation_id: Generation to resolve, or ``None`` for every generation.
    :param str | None skip: Generation left out of the scope, a live invocation's own.
    :param str | None worker_generation: Invocation registering the searches, or ``None`` for
        each record's own generation.
    :param list[TrackingSyncRefusedError] errors: Collects local record failures.
    :param DeliveryTally tally: The delivery this pass belongs to.
    :param float | None deadline: Absolute run deadline every search is cut at.
    :raises ProcessCleanupUncertainError: A search worker's cleanup is uncertain.
    """
    for pending in pending_creation_records(experiment, generation_id, skip=skip):
        if not tally.sending:
            return
        try:
            if pending.with_suffix("").with_suffix(".json").exists():
                unlink_durably(pending)
            else:
                identity = validate_identity(read_record(pending).get("identity"))
                if identity["generation_id"] != record_generation(pending):
                    raise ValueError("MLflow creation record belongs to a different generation.")
                try:
                    binding = _settle_pending_creation(
                        experiment,
                        pending,
                        identity,
                        environment,
                        timeout_at=time.monotonic(),
                        deadline=deadline,
                        worker_generation=worker_generation,
                    )
                except PhaseSweepError:
                    raise
                except (TimeoutError, ValueError, RuntimeError) as exc:
                    tally.warn_failure(
                        experiment,
                        pending,
                        exc,
                        state="is still unresolved",
                        waiting="later searches and uploads wait",
                    )
                    continue
                if binding is None and pending.exists():
                    continue
        except (OSError, ValueError) as exc:
            failure = TrackingSyncRefusedError(
                f"Could not reconcile local MLflow creation record {pending}: {exc}",
                action=OperatorAction.RESTORE_TREE,
            )
            failure.__cause__ = exc
            errors.append(failure)
            continue
        tally.settled += 1
        tally.refused.discard(pending)


def _missing_run(
    experiment: Experiment, witness: RunBinding, *, resolves: bool
) -> TrackingTargetUnavailableError:
    """Name the store the operator needs to serve before a launch can proceed.

    That store can be gone for good, so the refusal also names the one step that gives it up.

    :param Experiment experiment: The configured target.
    :param RunBinding witness: The recorded run missing from that target.
    :param bool resolves: Whether the configured experiment resolves in the store served now.
    :return TrackingTargetUnavailableError: A refusal with the steps that restore the target.
    """
    settings = experiment.mlflow
    assert settings is not None
    step = _new_store_step(experiment, resolves)
    if settings.tracking_uri == witness["tracking_uri"]:
        return TrackingTargetUnavailableError(
            f"MLflow at {settings.tracking_uri!r} no longer holds recorded run "
            f"{witness['run_id']}.",
            remediation=f"Serve the MLflow store that holds this experiment's runs and retry. {step}",
        )
    return TrackingTargetUnavailableError(
        f"MLflow at {settings.tracking_uri!r} does not hold run {witness['run_id']}, "
        f"which this experiment recorded at {witness['tracking_uri']!r}, so it is "
        "another server or store.",
        remediation=(
            f"Set `mlflow.tracking_uri` back to {witness['tracking_uri']!r}, or serve "
            f"the store that holds this experiment's runs at the new address. {step}"
        ),
    )


def _ask_target(
    experiment: Experiment,
    generation_id: str,
    request: ResolveAction,
    environment: Mapping[str, str],
    deadline: float | None,
    *,
    runs_in: str | None,
) -> JsonObject:
    """Send one resolve request, naming the experiment to restore when MLflow refuses the selector.

    :param Experiment experiment: MLflow-backed experiment.
    :param str generation_id: Generation the worker registers under.
    :param ResolveAction request: The resolve request.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Existing phase/run deadline.
    :param str | None runs_in: The experiment ID the tree's runs are in, or ``None`` before the
        tree recorded one.
    :raises TrackingTargetUnavailableError: MLflow refused the selector of a tree with runs.
    :return JsonObject: The worker's answer.
    """
    try:
        return call_tracking(experiment, generation_id, request, environment, deadline)
    except OperationRejectedError as exc:
        # A rejected selector applies to every delivery. An unanswered request keeps
        # the ordinary retry policy, and the first launch has no recorded target yet.
        if gave_no_answer(exc) or runs_in is None:
            raise
        raise TrackingTargetUnavailableError(
            unready_target_text(experiment, exc),
            remediation=(
                f"Set `mlflow.experiment_id: '{runs_in}'` or its name. "
                "Restore the experiment in MLflow if it was deleted."
            ),
        ) from exc


def _resolve_source(
    experiment: Experiment,
    *,
    generation_id: str,
    environment: Mapping[str, str],
    deadline: float | None,
    give_up: bool = False,
    probe: Sequence[RunBinding] = (),
) -> _TargetAnswer:
    """Resolve the configured experiment and hold it to the one the tree's runs are in.

    This is the one check of "same MLflow target". The selector's spelling and ``run_mode``
    are not part of it: a selector is the same experiment when it resolves to the experiment
    the tree's runs are in. A local server can restart on the same port with another
    database, so the store must still hold the tree's newest summary run, even at the same
    address. Only ``sync-tracking --new-store`` excuses a missing one: ``source.json`` then
    names it, and while it stays the newest and missing at that address, the experiment
    recorded beside it stands in for its own. A store that holds it withdraws the excuse.

    :param Experiment experiment: MLflow-backed experiment.
    :param str generation_id: Current invocation identity.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Existing phase/run deadline.
    :param bool give_up: Record a missing newest summary run as given up, on the operator's word
        that its store is gone for good, defaults to False.
    :param Sequence[RunBinding] probe: Recorded runs to look up in the same request, defaults
        to none.
    :raises TrackingTargetUnavailableError: The configured server lacks the tree's recorded run,
        rejects its experiment selector or resolves it to another experiment.
    :return _TargetAnswer: The resolved experiment ID, and which probed runs are gone.
    """
    settings = experiment.mlflow
    assert settings is not None
    with _PARENT_LOCK:
        recorded = _read_source(experiment)
        witness = _recorded_run(experiment)
        request: ResolveAction = {"action": "resolve"}
        if probe:
            request["probe"] = list(probe)
        # The tree's runs are in its newest summary run's experiment; source.json speaks for a
        # tree that bound none.
        runs_in = recorded["experiment_id"] if recorded is not None else None
        if witness is not None:
            request["witness"] = witness
            runs_in = witness["experiment_id"]
        resolved = _ask_target(
            experiment, generation_id, request, environment, deadline, runs_in=runs_in
        )
        given_up: str | None = None
        if witness is not None and resolved.get("witness_found") is not True:
            resolves = "experiment_id" in resolved
            if give_up and not resolves:
                provide = _unresolved_experiment_step(experiment)
                raise TrackingTargetUnavailableError(
                    f"The configured MLflow experiment ({_selector(experiment)}) does not exist "
                    f"at {settings.tracking_uri!r}, and PhaseSweep never creates one.",
                    remediation=(
                        "Create it in MLflow, then run this command again."
                        if settings.experiment_id is None
                        else f"{provide[:1].upper()}{provide[1:]}, then run this command again."
                    ),
                )
            if give_up:
                # The operator's word: the store served now takes the runs, in the experiment
                # that resolves there.
                runs_in = None
            elif (
                recorded is not None
                and recorded.get("given_up_run_id") == witness["run_id"]
                and recorded["tracking_uri"] == settings.tracking_uri
            ):
                runs_in = recorded["experiment_id"]
                if not resolves:
                    # Without the witness, the request meets the refusal of a missing experiment.
                    resolved = _ask_target(
                        experiment,
                        generation_id,
                        {"action": "resolve"},
                        environment,
                        deadline,
                        runs_in=runs_in,
                    )
            else:
                raise _missing_run(experiment, witness, resolves=resolves)
            given_up = witness["run_id"]
        experiment_id = json_required(resolved["experiment_id"], str, label="experiment_id")
        if runs_in is not None and experiment_id != runs_in:
            raise TrackingTargetUnavailableError(
                f"The configured MLflow experiment ({_selector(experiment)}) resolves to "
                f"experiment {experiment_id}, but this experiment's runs are in experiment "
                f"{runs_in}.",
                remediation=(
                    f"Set `mlflow.experiment_id: '{runs_in}'` (or that "
                    f"experiment's name) to continue, or {FRESH_STUDY}."
                ),
            )
        source: SourceRecord = {
            "schema_version": SOURCE_SCHEMA_VERSION,
            "tracking_uri": settings.tracking_uri,
            "experiment_id": experiment_id,
        }
        if given_up is not None:
            source["given_up_run_id"] = given_up
        if source != recorded:
            write_record(tracking_root(experiment) / SOURCE_FILE, source)
        # Only the study's own store, one holding its newest summary run or standing in for
        # it, says a recorded run is gone; a tree that bound none has no store to ask.
        absent = json_list(resolved.get("absent", []), str) if witness is not None else None
        return _TargetAnswer(experiment_id, frozenset(absent or ()))


class _TargetAnswer(NamedTuple):
    """What a target check established."""

    experiment_id: str
    """The resolved experiment ID."""
    absent: frozenset[str]
    """The probed runs the experiment's own store does not hold."""


def absent_runs(
    experiment: Experiment,
    runs: Sequence[RunBinding],
    *,
    generation_id: str,
    environment: Mapping[str, str],
    deadline: float | None,
    resolve_only: bool,
) -> frozenset[str]:
    """Check the target, and name the recorded runs that the experiment's own store lacks.

    A run its own store says does not exist is gone for good; a deleted run is still held.

    :param Experiment experiment: MLflow-backed experiment.
    :param Sequence[RunBinding] runs: Recorded runs to look up.
    :param str generation_id: Generation the worker registers under.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Existing phase/run deadline.
    :param bool resolve_only: The caller launches nothing, as :func:`require_tracking_target`
        takes it.
    :raises OSError: A resolve-only check could not access its local tracking records, or the
        request was cut at ``deadline``.
    :raises TrackingTargetUnavailableError: The target check refused the store or got no answer.
    :return frozenset[str]: The IDs of the runs that are gone.
    """
    with _target_refusals(experiment, deadline=deadline, resolve_only=resolve_only):
        return _resolve_source(
            experiment,
            generation_id=generation_id,
            environment=environment,
            deadline=deadline,
            probe=runs,
        ).absent


def gone_earlier_runs(
    experiment: Experiment,
    earlier_attempts: Sequence[tuple[str, str]],
    *,
    generation_id: str,
    environment: Mapping[str, str],
    deadline: float | None,
) -> list[str]:
    """Name the MLflow runs of earlier attempts in a trial directory that are gone for good.

    These are the runs a capture in that directory merges; asking costs one request, and none
    when no earlier attempt bound a run.

    :param Experiment experiment: MLflow-backed experiment.
    :param Sequence[tuple[str, str]] earlier_attempts: ``(generation_id, attempt_id)`` of the
        earlier attempts that trained in the directory, oldest first.
    :param str generation_id: The launching generation, whose workers register under it.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Existing phase/run deadline.
    :raises OSError: A binding could not be read, or the request was cut at ``deadline``.
    :raises ValueError: A binding is malformed.
    :raises TrackingTargetUnavailableError: The target check refused the store or got no answer.
    :return list[str]: The gone run IDs, oldest first.
    """
    from phasesweep.engine.paths import _experiment_dir

    root = _experiment_dir(experiment)
    runs = [
        read_binding(directory)
        for directory in (
            attempt_tracking_dir(root, generation, attempt)
            for generation, attempt in earlier_attempts
        )
        if (directory / BINDING_FILE).is_file()
    ]
    if not runs:
        return []
    absent = absent_runs(
        experiment,
        runs,
        generation_id=generation_id,
        environment=environment,
        deadline=deadline,
        resolve_only=False,
    )
    return [run["run_id"] for run in runs if run["run_id"] in absent]


def give_up_store(experiment: Experiment, environment: Mapping[str, str]) -> str:
    """Take the operator's word that the store holding the tree's newest summary run is gone.

    This is the target check allowed to give the missing run up: the store the config reaches
    now, at whatever address, takes the experiment's new runs, and finished trials keep their
    recorded results. A store that still holds the run gives nothing up and withdraws an earlier
    give-up. PhaseSweep never creates an MLflow experiment, so the configured one must already
    resolve there.

    :param Experiment experiment: MLflow-backed experiment whose lock the caller holds.
    :param Mapping[str, str] environment: Composed trainer environment.
    :raises TrackingTargetUnavailableError: MLflow gave no usable answer, refused the selector,
        or the configured experiment does not resolve in the store that lacks the run.
    :return str: One line saying what the check found.
    """
    settings = experiment.mlflow
    assert settings is not None
    witness = _recorded_run(experiment)
    if witness is None:
        return (
            "MLflow: this experiment has bound no summary run yet, so --new-store changes nothing."
        )
    with _target_refusals(experiment, deadline=None, resolve_only=True):
        experiment_id = _resolve_source(
            experiment,
            generation_id=witness["generation_id"],
            environment=environment,
            deadline=None,
            give_up=True,
        ).experiment_id
    source = _read_source(experiment)
    if source is None or source.get("given_up_run_id") != witness["run_id"]:
        return (
            f"MLflow at {settings.tracking_uri!r} still holds this experiment's newest summary run "
            f"{witness['run_id']}, so --new-store gives nothing up."
        )
    return (
        f"MLflow: new runs of this experiment go to experiment {experiment_id} at "
        f"{settings.tracking_uri!r}; the trials already finished keep their recorded results."
    )


def _read_source(experiment: Experiment) -> SourceRecord | None:
    """Read ``source.json``: where the tree's runs were last found and their experiment.

    :param Experiment experiment: MLflow-backed experiment.
    :raises OSError: ``source.json`` cannot be read.
    :raises ValueError: ``source.json`` does not use the current format.
    :return SourceRecord | None: The record, or ``None`` before the first resolution wrote it.
    """
    path = tracking_root(experiment) / SOURCE_FILE
    if not path.exists():
        return None
    record = read_record(path, schema_version=SOURCE_SCHEMA_VERSION)
    uri, experiment_id = record.get("tracking_uri"), record.get("experiment_id")
    given_up = record.get("given_up_run_id")
    if (
        not isinstance(uri, str)
        or not isinstance(experiment_id, str)
        or not isinstance(given_up, str | None)
    ):
        raise ValueError(f"MLflow tracking record {path} is malformed.")
    source: SourceRecord = {
        "schema_version": SOURCE_SCHEMA_VERSION,
        "tracking_uri": uri,
        "experiment_id": experiment_id,
    }
    if given_up is not None:
        source["given_up_run_id"] = given_up
    return source


def _recorded_run(experiment: Experiment) -> RunBinding | None:
    """Pick a run the tree recorded to identify its MLflow store.

    :param Experiment experiment: MLflow-backed experiment.
    :raises OSError: A summary binding cannot be read.
    :raises ValueError: A summary binding is malformed.
    :return RunBinding | None: The newest generation's summary run, or ``None`` when no
        generation bound one.
    """
    bound = sorted(
        tracking_root(experiment).glob(f"*/{GENERATION_BINDING_FILE}"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    return read_binding(bound[-1].parent, bound[-1].name) if bound else None


def _selector(experiment: Experiment) -> str:
    """Name the configured experiment selector as the config spells it.

    :param Experiment experiment: MLflow-backed experiment.
    :return str: ``experiment_id='…'`` or ``experiment_name='…'``.
    """
    settings = experiment.mlflow
    assert settings is not None
    if settings.experiment_id is not None:
        return f"experiment_id={settings.experiment_id!r}"
    return f"experiment_name={settings.experiment_name!r}"


def prepare_generation(
    experiment: Experiment,
    *,
    generation_id: str,
    environment: Mapping[str, str],
    deadline: float | None,
    config_fingerprint: str | None = None,
    worker_generation: str | None = None,
    experiment_id: str | None = None,
) -> RunBinding:
    """Resolve the source experiment and bind a generation's summary run once.

    :param Experiment experiment: MLflow-backed experiment.
    :param str generation_id: Generation whose summary run is bound.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Existing phase/run deadline.
    :param str | None config_fingerprint: The generation's recorded config fingerprint, or
        ``None`` for the configured experiment's.
    :param str | None worker_generation: Invocation registering the workers, or ``None`` for
        ``generation_id``.
    :param str | None experiment_id: The source experiment this process already resolved, or
        ``None`` to resolve it.
    :return RunBinding: The generation summary run's binding.
    """
    assert experiment.mlflow is not None
    with _PARENT_LOCK:
        parent_path = summary_binding_path(experiment, generation_id)
        if parent_path.is_file():
            return read_binding(parent_path.parent, parent_path.name)
        if experiment_id is None:
            experiment_id = _resolve_source(
                experiment,
                generation_id=worker_generation or generation_id,
                environment=environment,
                deadline=deadline,
            ).experiment_id
        from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint

        parent_identity: RunIdentity = {
            "schema_version": MLFLOW_RECORD_SCHEMA_VERSION,
            "tracking_uri": experiment.mlflow.tracking_uri,
            "experiment": experiment.experiment,
            "generation_id": generation_id,
            "overrides_sha256": config_fingerprint or _experiment_semantic_fingerprint(experiment),
            "run_mode": "managed",
            "experiment_id": experiment_id,
            "phase": "generation",
            "attempt_id": generation_id,
        }
        return _create_bound(
            experiment,
            parent_identity,
            parent_path,
            environment,
            run_name=f"{experiment.experiment}-generation-{generation_id}",
            deadline=deadline,
            worker_generation=worker_generation,
        )


def require_tracking_target(
    experiment: Experiment,
    *,
    generation_id: str,
    environment: Mapping[str, str],
    deadline: float | None,
    resolve_only: bool = False,
) -> tuple[bool, str]:
    """Resolve the MLflow target, and bind the generation's summary run unless it is bound.

    :param Experiment experiment: MLflow-backed experiment.
    :param str generation_id: Generation of the run checking the target, whose workers register
        under it.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Phase/run deadline; reaching it stays a timeout.
    :param bool resolve_only: Only resolve the target, for a caller that launches nothing,
        defaults to False.
    :raises OSError: A resolve-only check could not access its local tracking records.
    :raises TrackingTargetUnavailableError: The target cannot be resolved or reached.
    :return tuple[bool, str]: Whether this check bound the summary run, and the resolved
        experiment ID.
    """
    settings = experiment.mlflow
    assert settings is not None
    with _target_refusals(experiment, deadline=deadline, resolve_only=resolve_only):
        if resolve_only or summary_binding_path(experiment, generation_id).is_file():
            return False, _resolve_source(
                experiment, generation_id=generation_id, environment=environment, deadline=deadline
            ).experiment_id
        parent = prepare_generation(
            experiment, generation_id=generation_id, environment=environment, deadline=deadline
        )
        return True, parent["experiment_id"]


@contextmanager
def _target_refusals(
    experiment: Experiment, *, deadline: float | None, resolve_only: bool
) -> Iterator[None]:
    """Turn a target check's failed request into the operator's refusal.

    A resolve request can fail with a ``TimeoutError`` or another ``OSError``, an
    ``OperationRejectedError`` (``OperationUnavailableError`` when MLflow gave no answer), an
    ``OperationOutcomeUnknownError`` or a ``ValueError``; a ``PhaseSweepError`` such as uncertain
    worker cleanup passes through unchanged.

    :param Experiment experiment: MLflow-backed experiment.
    :param float | None deadline: Phase/run deadline; reaching it stays a timeout.
    :param bool resolve_only: The caller launches nothing, so a local record it cannot access
        stays an ``OSError``.
    :raises TrackingTargetUnavailableError: A request failed for a reason the operator resolves.
    :return Iterator[None]: The guarded block.
    """
    try:
        yield
    except PhaseSweepError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        if resolve_only and isinstance(exc, OSError) and not isinstance(exc, TimeoutError):
            raise
        if isinstance(exc, TimeoutError) and deadline is not None and time.monotonic() >= deadline:
            raise
        launch = "" if resolve_only else " No trial was started."
        # A server that gave no answer may give one to the same command later, and so may one
        # whose creation answer was lost; a refusal it answered, such as a missing experiment,
        # needs the configuration or MLflow fixed first.
        unanswered = gave_no_answer(exc)
        raise TrackingTargetUnavailableError(
            unready_target_text(experiment, exc) + launch,
            action=OperatorAction.RETRY if unanswered else None,
            remediation=NO_ANSWER_STEP if unanswered else None,
        ) from exc


def unready_target_text(experiment: Experiment, exc: BaseException) -> str:
    """Say that the configured MLflow target gave no usable answer, and why.

    Config load refuses credentials in the tracking URI, so it is printed as is.

    :param Experiment experiment: MLflow-backed experiment.
    :param BaseException exc: The failed request's error; a timeout is worded as the
        ``timeout_seconds`` it outlasted.
    :return str: One sentence naming the experiment selector, the URI and the cause.
    """
    settings = experiment.mlflow
    assert settings is not None
    target = f"MLflow tracking target {_selector(experiment)} at {settings.tracking_uri!r}"
    if isinstance(exc, TimeoutError):
        return f"{target} did not answer within timeout_seconds."
    return f"{target} is not ready: {str(exc).rstrip('.')}."


def prepare_attempt(
    experiment: Experiment,
    *,
    phase: str,
    generation_id: str,
    attempt_id: str,
    run_name: str,
    overrides_sha256: str,
    inherited: Mapping[str, Winner],
    environment: Mapping[str, str],
    deadline: float | None,
) -> RunIdentity:
    """Bind the source experiment and optionally create the trainer's native run.

    Persist inherited winner run IDs beside the attempt identity for later projection replay.

    :param Experiment experiment: MLflow-backed experiment.
    :param str phase: Current phase name.
    :param str generation_id: Current invocation identity.
    :param str attempt_id: Allocated trainer identity.
    :param str run_name: The trainer's ``PHASESWEEP_RUN_NAME``, reused for a managed run.
    :param str overrides_sha256: Existing prepared-input identity.
    :param Mapping[str, Winner] inherited: Parent-phase winners fixed into this attempt.
    :param Mapping[str, str] environment: Composed trainer environment.
    :param float | None deadline: Existing phase/run deadline.
    :raises TrackingTargetUnavailableError: The attempt would use another MLflow store.
    :return RunIdentity: Expected identity, a full binding with a run ID in managed mode.
    """
    from phasesweep.engine.paths import _experiment_dir

    assert experiment.mlflow is not None
    directory = attempt_tracking_dir(_experiment_dir(experiment), generation_id, attempt_id)
    if experiment.mlflow.run_mode == "trainer":
        require_tracking_target(
            experiment, generation_id=generation_id, environment=environment, deadline=deadline
        )
    parent = prepare_generation(
        experiment, generation_id=generation_id, environment=environment, deadline=deadline
    )
    identity: RunIdentity = {
        "schema_version": MLFLOW_RECORD_SCHEMA_VERSION,
        "tracking_uri": experiment.mlflow.tracking_uri,
        "experiment": experiment.experiment,
        "generation_id": generation_id,
        "overrides_sha256": overrides_sha256,
        "experiment_id": parent["experiment_id"],
        "phase": phase,
        "attempt_id": attempt_id,
        "run_mode": experiment.mlflow.run_mode,
        "parent_run_id": parent["run_id"],
    }
    write_record(
        directory / INHERITS_FILE,
        {
            "schema_version": MLFLOW_RECORD_SCHEMA_VERSION,
            "inherits": {
                name: validate_binding(
                    json_path(winner.objective_provenance, "remote_capture", "binding")
                )["run_id"]
                for name, winner in inherited.items()
                if winner.objective_provenance is not None
            },
        },
    )
    write_record(directory / EXPECTED_BINDING_FILE, identity)
    if experiment.mlflow.run_mode == "managed":
        try:
            return _create_bound(
                experiment,
                identity,
                directory / BINDING_FILE,
                environment,
                run_name=run_name,
                deadline=deadline,
                witness=parent,
            )
        except OperationRejectedError as exc:
            # A renamed experiment or a restarted server can reject the selector before
            # creation reaches the store check. A target refusal spends no trial slot.
            if not gave_no_answer(exc):
                require_tracking_target(
                    experiment,
                    generation_id=generation_id,
                    environment=environment,
                    deadline=deadline,
                )
            raise
    return identity
