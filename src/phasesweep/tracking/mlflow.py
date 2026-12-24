"""Run one PhaseSweep MLflow request: read the JSON request file, write the JSON response file."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Protocol

from phasesweep.runtime.json import (
    JsonObject,
    json_map,
    json_object,
    json_required,
)
from phasesweep.runtime.remote_worker import (
    error_chain,
    http_status,
    report_reserve,
    run_worker,
    serve_worker,
)
from phasesweep.runtime.time import utc_now_iso
from phasesweep.tracking.records import (
    OUTCOME_TAG,
    STATUS_BEFORE_DELIVERY,
    WINNER_GENERATION_TAG_PREFIX,
    WINNER_TAG,
    readable_run_state,
)

if TYPE_CHECKING:
    from mlflow.entities import Metric, Param, RunTag

    from phasesweep.tracking.records import (
        CaptureRequest,
        CreateRequest,
        FindRequest,
        FindResult,
        MlflowCapture,
        MlflowTarget,
        Observation,
        Projection,
        PublishRequest,
        RunBinding,
        RunIdentity,
    )

_SDK_RETRIES = "MLFLOW_HTTP_REQUEST_MAX_RETRIES"
# Once polling stops, a capture still reads every selected metric's history and the run again,
# each an SDK request with its own retries, before it reports.
_REPORT_SECONDS = 5.0
# Worker response statuses; "unavailable" reports a request the tracker gave no answer to,
# "unknown" a creation that may have taken effect, and "objective_missing" a finished managed
# run without the configured objective metric.
_STATUSES = frozenset({"ok", "error", "unavailable", "unknown", "objective_missing"})
_MLFLOW_MISSING = 'MLflow is not installed: pip install "phasesweep[mlflow]"'
# Server error codes that answer the request about its subject: the experiment or run is gone,
# or a value was rejected. Every other code says the tracker could not serve the request.
_ANSWERED_CODES = frozenset({"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", "INVALID_PARAMETER_VALUE"})
# Server verdicts that reject a creation request outright, so no run was created.
_REJECTED_CREATION = frozenset(
    {
        "INVALID_PARAMETER_VALUE",
        "PERMISSION_DENIED",
        "UNAUTHENTICATED",
        "RESOURCE_DOES_NOT_EXIST",
        "BAD_REQUEST",
        "RESOURCE_ALREADY_EXISTS",
    }
)


class OperationOutcomeUnknownError(RuntimeError):
    """An operation failed without proving that its request took no effect."""


class OperationRejectedError(RuntimeError):
    """A confirmed request rejection, including creation refused before sending."""


class OperationUnavailableError(OperationRejectedError):
    """The tracker gave no answer: it was unreachable, refused access, or lacked its SDK."""


class ObjectiveMissingError(ValueError):
    """A finished run and its trial's earlier runs hold no point the objective selects."""


class _SdkExperiment(Protocol):
    """The experiment fields read from the public client."""

    @property
    def experiment_id(self) -> str:
        """Return the MLflow experiment identifier."""
        ...

    @property
    def lifecycle_stage(self) -> str:
        """Return whether the experiment is active or deleted."""
        ...


class _SdkRunInfo(Protocol):
    """The run metadata read from the public client."""

    @property
    def run_id(self) -> str:
        """Return the MLflow run identifier."""
        ...

    @property
    def experiment_id(self) -> str:
        """Return the identifier of the experiment that owns the run."""
        ...

    @property
    def lifecycle_stage(self) -> str:
        """Return whether the run is active or deleted."""
        ...

    @property
    def status(self) -> str:
        """Return the run's execution status, independently of its lifecycle stage."""
        ...


class _SdkRunData(Protocol):
    """The logged run data read from the public client."""

    @property
    def metrics(self) -> Mapping[str, float]:
        """Return the run's metric names and latest scalar values."""
        ...

    @property
    def params(self) -> Mapping[str, str]:
        """Return the run's logged parameter names and string values."""
        ...

    @property
    def tags(self) -> Mapping[str, str]:
        """Return the run's tag names and string values."""
        ...


class _SdkRun(Protocol):
    """A public MLflow Run entity."""

    @property
    def info(self) -> _SdkRunInfo:
        """Return the run's identity, lifecycle stage and execution status."""
        ...

    @property
    def data(self) -> _SdkRunData:
        """Return the run's logged metrics, parameters and tags."""
        ...


class _SdkMetric(Protocol):
    """One logged point of a metric history."""

    @property
    def value(self) -> float:
        """Return the scalar value of this metric history point."""
        ...

    @property
    def step(self) -> int:
        """Return the training step recorded with this metric point."""
        ...

    @property
    def timestamp(self) -> int:
        """Return the metric point's Unix timestamp in milliseconds."""
        ...


class _SdkRunPage(Protocol):
    """One page of run-search results, with the token of the next page."""

    @property
    def token(self) -> str | None:
        """Return the continuation token, or no token when search results are exhausted."""
        ...

    def __iter__(self) -> Iterator[_SdkRun]: ...


class _SdkClient(Protocol):
    """The public MLflow client methods PhaseSweep calls, and nothing else."""

    def get_experiment(self, experiment_id: str) -> _SdkExperiment:
        """Look up an MLflow experiment by its identifier.

        :param str experiment_id: Remote experiment identifier.
        :return _SdkExperiment: Experiment identity and lifecycle stage.
        """
        ...

    def get_experiment_by_name(self, name: str) -> _SdkExperiment | None:
        """Look up an MLflow experiment by its exact name.

        :param str name: Remote experiment name.
        :return _SdkExperiment | None: Matching experiment, or None when absent.
        """
        ...

    def search_runs(
        self, experiment_ids: list[str], *, filter_string: str, page_token: str | None
    ) -> _SdkRunPage:
        """Search one page of runs matching a remote filter.

        :param list[str] experiment_ids: Experiments whose runs may match.
        :param str filter_string: MLflow run-search filter expression.
        :param str | None page_token: Previous page's continuation token, or None for the first page.
        :return _SdkRunPage: Matching runs and the next page's token.
        """
        ...

    def create_run(self, experiment_id: str, *, tags: dict[str, str], run_name: str) -> _SdkRun:
        """Create a run with its identity tags and display name.

        :param str experiment_id: Experiment that will own the run.
        :param dict[str, str] tags: Initial tags, including the PhaseSweep attempt identity.
        :param str run_name: Human-readable run name.
        :return _SdkRun: Newly created remote run.
        """
        ...

    def get_run(self, run_id: str) -> _SdkRun:
        """Read a run's current metadata and logged data.

        :param str run_id: Remote run identifier.
        :return _SdkRun: Run identity, status, metrics, parameters and tags.
        """
        ...

    def get_metric_history(self, run_id: str, key: str) -> Sequence[_SdkMetric]:
        """Read the logged history of one metric.

        :param str run_id: Run whose metric history is read.
        :param str key: Logged metric name.
        :return Sequence[_SdkMetric]: Metric points with their values, steps and timestamps.
        """
        ...

    def set_terminated(self, run_id: str, *, status: str) -> None:
        """Finish a managed run with the requested terminal status.

        :param str run_id: Remote run identifier.
        :param str status: Terminal execution status to record.
        """
        ...

    def set_tag(self, run_id: str, key: str, value: str) -> object:
        """Write one tag on an existing run.

        :param str run_id: Remote run identifier.
        :param str key: Tag name.
        :param str value: Tag value.
        :return object: SDK response, unused by PhaseSweep.
        """
        ...

    def delete_tag(self, run_id: str, key: str) -> None:
        """Remove one tag from an existing run.

        :param str run_id: Remote run identifier.
        :param str key: Tag name.
        """
        ...

    def log_batch(
        self,
        run_id: str,
        *,
        metrics: Sequence[Metric],
        params: Sequence[Param],
        tags: Sequence[RunTag],
        synchronous: bool,
    ) -> object:
        """Log a batch of metrics, parameters and tags to an existing run.

        :param str run_id: Remote run identifier.
        :param Sequence[Metric] metrics: Timestamped metric points to log.
        :param Sequence[Param] params: Parameters to log.
        :param Sequence[RunTag] tags: Tags to log.
        :param bool synchronous: Whether to wait for the SDK to complete the batch.
        :return object: SDK response, unused by PhaseSweep.
        """
        ...

    def log_artifact(self, run_id: str, local_path: str, *, artifact_path: str) -> None:
        """Upload one local file to a run's artifact directory.

        :param str run_id: Remote run identifier.
        :param str local_path: Local file to upload.
        :param str artifact_path: Destination directory relative to the run's artifact root.
        """
        ...


def require_mlflow_sdk() -> None:
    """Locate the optional SDK without importing it or starting client telemetry.

    :raises PhaseSweepError: The MLflow client package is not installed.
    """
    import importlib.util

    if importlib.util.find_spec("mlflow") is None:
        from phasesweep.errors import OperatorAction, PhaseSweepError

        raise PhaseSweepError(_MLFLOW_MISSING, action=OperatorAction.FIX_CONFIG)


def request_operation(
    request: Mapping[str, object],
    *,
    operation_id: str,
    directory: Path,
    environment: Mapping[str, str],
    deadline: float,
) -> JsonObject:
    """Execute a bounded SDK operation in a registered process slot.

    :param Mapping[str, object] request: Trusted operation and payload; it must serialize to JSON.
    :param str operation_id: PhaseSweep process identity, never the MLflow ID.
    :param Path directory: Registered operation or attempt directory.
    :param Mapping[str, str] environment: Composed authentication environment.
    :param float deadline: Absolute monotonic deadline.
    :raises TimeoutError: The worker did not finish by the deadline.
    :raises UnsafeProcessCleanupError: The worker's cleanup is uncertain, so it may still run.
    :raises WorkerPreparationError: The local worker cache could not be prepared; nothing was sent.
    :raises OperationOutcomeUnknownError: The worker crashed, its response could not be read
        or trusted, or it reported that a creation may have taken effect.
    :raises OperationUnavailableError: The worker reported that the tracker gave no answer.
    :raises OperationRejectedError: The worker reported that the request failed.
    :raises ObjectiveMissingError: The worker reported that a finished run lacks the
        configured objective metric.
    :return JsonObject: Successful public-client response.
    """
    try:
        result, response, diagnostic_path = run_worker(
            request,
            Path(__file__).resolve(),
            "mlflow",
            statuses=_STATUSES,
            run_id=operation_id,
            attempt_dir=directory,
            environment=environment,
            deadline=deadline,
        )
    except (OSError, ValueError) as exc:
        # The worker has usually run to completion by now, so an unreadable response says nothing.
        raise OperationOutcomeUnknownError(_unreadable_answer(exc)) from exc
    if result.timed_out:
        raise TimeoutError("MLflow did not answer in time.")
    if result.return_code != 0 or response.get("status") not in _STATUSES:
        kept = f"; its output is in {diagnostic_path}" if diagnostic_path else ""
        raise OperationOutcomeUnknownError(
            f"The MLflow worker process failed (exit {result.return_code}){kept}."
        )
    status = response["status"]
    try:
        if status == "ok":
            return json_object(response["result"])
        message = json_required(response["message"], str, label="message")
    except (KeyError, ValueError) as exc:
        raise OperationOutcomeUnknownError(_unreadable_answer(exc)) from exc
    if status == "error":
        raise OperationRejectedError(message)
    if status == "objective_missing":
        raise ObjectiveMissingError(message)
    if status == "unavailable":
        raise OperationUnavailableError(message)
    raise OperationOutcomeUnknownError(message)


def _unreadable_answer(exc: BaseException) -> str:
    """Say that a worker's answer is lost, which leaves its request's outcome unknown.

    :param BaseException exc: Why the response file could not be read or trusted.
    :return str: The sentence.
    """
    return f"The MLflow worker process left no readable answer ({_failure_cause(exc)})."


def identity_tags(binding: Mapping[str, object]) -> dict[str, str]:
    """Return the reserved identity tags shared with trainer-created runs.

    :param Mapping[str, object] binding: Durable PhaseSweep run identity.
    :return dict[str, str]: Reserved remote identity, without credentials.
    """
    return {
        f"phasesweep.{key}": str(binding[key])
        for key in ("experiment", "phase", "generation_id", "attempt_id", "overrides_sha256")
    }


def verify_remote(run: _SdkRun, binding: RunBinding) -> None:
    """Require a remote run to retain its exact experiment and attempt tags.

    :param _SdkRun run: Public MLflow Run entity.
    :param RunBinding binding: Locally recorded identity.
    :raises ValueError: Remote identity contradicts the binding, or the run is deleted.
    """
    run_id = binding["run_id"]
    recorded = run.info.run_id == run_id and run.info.experiment_id == binding["experiment_id"]
    if recorded and run.info.lifecycle_stage != "active":
        raise ValueError(f"MLflow run {run_id} is deleted.")
    if not recorded or not _carries_identity(run, binding):
        raise ValueError(f"MLflow run {run_id} is not the run PhaseSweep recorded.")


def _carries_identity(run: _SdkRun, binding: RunBinding) -> bool:
    """Tell whether a run carries every PhaseSweep identity tag of its binding.

    :param _SdkRun run: Public MLflow Run entity.
    :param RunBinding binding: Locally recorded identity.
    :return bool: Whether no identity tag is missing or different.
    """
    return all(run.data.tags.get(k) == v for k, v in identity_tags(binding).items())


def holds_run(client: _SdkClient, binding: RunBinding) -> bool:
    """Tell whether the server holds a recorded run, deleted or not, in its recorded experiment.

    Run IDs are unique across stores, so finding one with its PhaseSweep identity says the
    server is the store the tree recorded it in, whatever address reached it.

    :param _SdkClient client: Public MLflow client for the configured address.
    :param RunBinding binding: A run the tree recorded.
    :return bool: Whether the run is there with its experiment and identity tags.
    """
    try:
        run = client.get_run(binding["run_id"])
    except Exception as exc:
        if getattr(exc, "error_code", None) != "RESOURCE_DOES_NOT_EXIST":
            raise
        return False
    return run.info.experiment_id == binding["experiment_id"] and _carries_identity(run, binding)


def _resolve(client: _SdkClient, settings: MlflowTarget) -> str:
    """Resolve an existing, active experiment through the public client.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param MlflowTarget settings: Trusted target or operation payload.
    :raises ValueError: The experiment does not exist or has been deleted.
    :return str: Existing experiment ID.
    """
    experiment_id = settings.get("experiment_id")
    experiment_name = settings.get("experiment_name")
    experiment: _SdkExperiment | None
    try:
        if experiment_id:
            experiment = client.get_experiment(experiment_id)
        elif experiment_name:
            experiment = client.get_experiment_by_name(experiment_name)
        else:
            raise ValueError("MLflow requires exactly one of experiment_id or experiment_name.")
    except Exception as exc:
        # An unknown ID raises where an unknown name returns None.
        if getattr(exc, "error_code", None) != "RESOURCE_DOES_NOT_EXIST":
            raise
        experiment = None
    if experiment is None or experiment.lifecycle_stage != "active":
        raise ValueError(
            f"MLflow experiment {experiment_id or experiment_name!r} does not exist or is "
            "deleted, and PhaseSweep does not create it."
        )
    return str(experiment.experiment_id)


@contextmanager
def _without_sdk_replay() -> Iterator[None]:
    """Disable the SDK's HTTP retries for one non-idempotent request.

    Databricks targets go through the Databricks SDK, whose own retries this does not reach.

    :return Iterator[None]: Scope in which the SDK sends each request once.
    """
    previous = os.environ.get(_SDK_RETRIES)
    os.environ[_SDK_RETRIES] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_SDK_RETRIES, None)
        else:
            os.environ[_SDK_RETRIES] = previous


def _identity_run(client: _SdkClient, identity: RunIdentity) -> _SdkRun | None:
    """Search the run carrying this exact attempt and generation identity.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param RunIdentity identity: Identity with its resolved experiment ID.
    :raises ValueError: More than one run carries the identity.
    :return _SdkRun | None: The one matching run, or ``None`` when no run carries the identity.
    """
    tags = identity_tags(identity)
    # Double quotes are the identifier quoting both OSS and Databricks search
    # document; Databricks does not document backticks.
    query = " AND ".join(
        f"tags.\"{key}\" = '{tags[key]}'"
        for key in ("phasesweep.attempt_id", "phasesweep.generation_id")
    )
    matches: list[_SdkRun] = []
    token: str | None = None
    while True:
        page = client.search_runs(
            [identity["experiment_id"]], filter_string=query, page_token=token
        )
        matches.extend(page)
        token = page.token
        if not token:
            break
    if len(matches) > 1:
        raise ValueError("Several MLflow runs carry the tags of this attempt.")
    return matches[0] if matches else None


def _error_code(exc: BaseException) -> object:
    """Return the secret-free code a failure carries: its MLflow error code or HTTP status.

    :param BaseException exc: SDK or transport failure.
    :return object: The code, or ``None`` when the failure carries none.
    """
    return getattr(exc, "error_code", None) or http_status(exc)


def _failure_cause(exc: BaseException) -> str:
    """Name a failure by its type and code, never by its text, which may hold secrets.

    :param BaseException exc: SDK or transport failure.
    :return str: Type name, with the code when there is one.
    """
    code = _error_code(exc)
    return f"{type(exc).__name__}: {code}" if code else type(exc).__name__


def _creation_identity(client: _SdkClient, request: CreateRequest | FindRequest) -> RunIdentity:
    """Confirm that the configured target still names the recorded MLflow experiment.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param CreateRequest | FindRequest request: Worker target and creation identity.
    :raises ValueError: The configured experiment contradicts the identity.
    :return RunIdentity: The verified identity.
    """
    identity = request["binding"]
    if _resolve(client, request["settings"]) != identity["experiment_id"]:
        raise ValueError(
            "The `mlflow` block now names another MLflow experiment than when this run was "
            "requested."
        )
    return identity


def _create(client: _SdkClient, request: CreateRequest) -> RunBinding | None:
    """Find or create the run carrying an exact identity, without SDK creation retries.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param CreateRequest request: Trusted target and identity.
    :raises ValueError: The configured experiment or matching run contradicts the identity,
        or more than one run carries it.
    :raises OperationOutcomeUnknownError: The creation request failed without a server
        rejection, or the run it created fails verification.
    :return RunBinding | None: Verified binding, or None when the store lacks the recorded run.
    """
    identity = _creation_identity(client, request)
    experiment_id = identity["experiment_id"]
    run = _identity_run(client, identity)
    created = run is None
    if run is None:
        # The server can restart on another store between draws of the same phase.
        if "witness" in request and not holds_run(client, request["witness"]):
            return None
        tags = identity_tags(identity)
        parent_run_id = identity.get("parent_run_id")
        if parent_run_id:
            tags["mlflow.parentRunId"] = parent_run_id
        try:
            with _without_sdk_replay():
                run = client.create_run(experiment_id, tags=tags, run_name=request["run_name"])
        except Exception as exc:
            from mlflow.exceptions import MlflowException

            if isinstance(exc, MlflowException) and exc.error_code in _REJECTED_CREATION:
                raise
            raise OperationOutcomeUnknownError(
                f"the create request got no answer ({_failure_cause(exc)})"
            ) from exc
    binding: RunBinding = {**identity, "run_id": run.info.run_id}
    try:
        verify_remote(run, binding)
    except ValueError as exc:
        if not created:
            raise
        raise OperationOutcomeUnknownError(
            f"the created run failed its check ({str(exc).rstrip('.')})"
        ) from exc
    return binding


def _find(client: _SdkClient, request: FindRequest) -> FindResult:
    """Poll for an identity's existing run until just before ``timeout_at``, never creating one.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param FindRequest request: Trusted target, identity, and polling bound.
    :raises ValueError: The configured experiment or matching run contradicts the identity,
        or more than one run carries it.
    :return FindResult: The verified binding, or that no run carries the identity.
    """
    identity = _creation_identity(client, request)
    reserve = report_reserve(request["settings"]["timeout_seconds"], _REPORT_SECONDS)
    stop = request["timeout_at"] - reserve
    while True:
        run = _identity_run(client, identity)
        if run is not None:
            binding: RunBinding = {**identity, "run_id": run.info.run_id}
            verify_remote(run, binding)
            return {"found": True, "binding": binding}
        if time.monotonic() >= stop:
            return {"found": False}
        time.sleep(min(request["settings"]["poll_seconds"], max(0, stop - time.monotonic())))


#: How a capture error opens for a rerun read from its trial's earlier runs.
_NO_RUN_BOUND = "This attempt bound no MLflow run"


def _finished_without(
    data: _SdkRunData,
    *,
    subject: str,
    metrics: Iterable[str],
    params: Iterable[str],
    tags: Iterable[str],
    earlier: tuple[Iterable[str], Iterable[str], Iterable[str]],
) -> str | None:
    """Name the required metrics, params and tags a finished run lacks, and the keys it has.

    :param _SdkRunData data: Logged data of the finished run.
    :param str subject: How the text opens, up to the names that are missing.
    :param Iterable[str] metrics: Required metric names.
    :param Iterable[str] params: Required param names.
    :param Iterable[str] tags: Required tag names.
    :param tuple[Iterable[str], Iterable[str], Iterable[str]] earlier: Metric, param and tag
        keys the trial's earlier runs logged, which count as present.
    :return str | None: The failure text, or ``None`` when the run has everything required.
    """
    lacking: list[str] = []
    available: list[str] = []
    for kind, wanted, present in (
        ("metric", metrics, set(data.metrics).union(earlier[0])),
        ("param", params, set(data.params).union(earlier[1])),
        ("tag", tags, set(data.tags).union(earlier[2])),
    ):
        absent = sorted({key for key in wanted if key not in present})
        if absent:
            lacking += [f"{kind} {key!r}" for key in absent]
            available.append(f"{kind} keys: {sorted(present)!r}")
    if not lacking:
        return None
    return f"{subject} {', '.join(lacking)}; available {'; '.join(available)}."


def _trainer_metrics(data: _SdkRunData) -> list[str]:
    """Name the metrics a run's trainer logged, not PhaseSweep's or MLflow's system metrics.

    MLflow samples ``system/*`` in any open run, one that trained nothing included.

    :param _SdkRunData data: Logged data of the run.
    :return list[str]: The trainer's metric keys, sorted.
    """
    return sorted(key for key in data.metrics if not key.startswith(("phasesweep.", "system/")))


def _metric_records(client: _SdkClient, run_id: str, key: str) -> list[Mapping[str, object]]:
    """Read one run's complete history of a metric as plain records.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param str run_id: Run whose history is read.
    :param str key: Metric name.
    :return list[Mapping[str, object]]: One record per logged point.
    """
    return [
        {
            "value": m.value,
            "step": m.step,
            "timestamp": m.timestamp,
            "model_id": getattr(m, "model_id", None),
            "dataset_name": getattr(m, "dataset_name", None),
            "dataset_digest": getattr(m, "dataset_digest", None),
            "run_id": run_id,
        }
        for m in client.get_metric_history(run_id, key)
    ]


def _capture(client: _SdkClient, request: CaptureRequest) -> JsonObject:
    """Wait for the bound run to finish, then capture its evidence merged over earlier runs.

    Each metric's history is the bound run's merged over the trial's earlier runs, for ``min``
    and ``max`` only those that ran the same code; a trainer-owned rerun that bound no run is
    read from the earlier runs alone, the newest one with trainer metrics standing in as the
    bound run.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param CaptureRequest request: Target, bound run or ``None``, earlier runs oldest first, and
        query.
    :raises ObjectiveMissingError: No run of the trial holds a point the objective selects, or
        the run's trainer logged metrics but not the objective.
    :raises ValueError: A run no longer matches its binding, ended FAILED or KILLED on its own,
        restarted during capture, or lacks a required metric, param, tag or history.
    :raises TimeoutError: The run is still not finished when ``timeout_seconds`` runs out.
    :return JsonObject: The capture, plus ``objective_run_id`` naming the run whose history
        supplied the objective.
    """
    from phasesweep.evidence.history import merge_attempt_histories, same_code_attempts
    from phasesweep.evidence.mlflow import history_position, observation_id, select_observation
    from phasesweep.evidence.models import MlflowExtractor, MlflowRequiredGate

    query, own, earlier = request["query"], request["binding"], request["earlier"]
    if own is not None:
        binding = own
    else:
        # A rerun that bound no run is read from its trial's runs alone, the newest one its
        # trainer logged to standing in for its own; the capture names that run.
        stand_in = next(
            (
                index
                for index in reversed(range(len(earlier)))
                if _trainer_metrics(client.get_run(earlier[index]["run_id"]).data)
            ),
            len(earlier) - 1,
        )
        binding = earlier[stand_in]
        earlier = [*earlier[:stand_in], *earlier[stand_in + 1 :]]
    # Stop just before timeout_at, a shared monotonic instant, so the worker can report
    # the run's state; a nearer phase or run deadline still stops it first.
    reserve = report_reserve(request["settings"]["timeout_seconds"], _REPORT_SECONDS)
    stop = request["timeout_at"] - reserve
    while True:
        run = client.get_run(binding["run_id"])
        verify_remote(run, binding)
        if run.info.status == "RUNNING" and binding["run_mode"] == "managed":
            client.set_terminated(binding["run_id"], status="FINISHED")
            run = client.get_run(binding["run_id"])
            verify_remote(run, binding)
        status = run.info.status
        # A borrowed run is read whatever its status, as the trial's other earlier runs are.
        borrowed = own is None
        if readable_run_state(status, binding["run_mode"], run.data.tags, borrowed=borrowed):
            selections = {
                identity: MlflowExtractor.model_validate(specification)
                for identity, specification in query["selections"].items()
            }
            gates = [MlflowRequiredGate.model_validate(gate) for gate in query["gates"]]
            keys = sorted({spec.metric_key for spec in selections.values()})
            objective = MlflowExtractor.model_validate(query["objective"])
            objective_key, objective_run = objective.metric_key, binding["run_id"]
            gate_params = {key for gate in gates for key in gate.params}
            gate_tags = {key for gate in gates for key in gate.tags}
            earlier_metrics: set[str] = set()
            # The borrowed run contributes metadata in its actual position in the attempt order.
            params: dict[str, str] = {}
            tags: dict[str, str] = {}
            for prior in request["earlier"]:
                if prior == binding:
                    prior_run = run
                else:
                    prior_run = client.get_run(prior["run_id"])
                    verify_remote(prior_run, prior)
                earlier_metrics.update(prior_run.data.metrics)
                params.update((k, v) for k, v in prior_run.data.params.items() if k in gate_params)
                tags.update((k, v) for k, v in prior_run.data.tags.items() if k in gate_tags)
            # The run's ID shows a trainer that logged to another run that this one was read.
            finished = f"MLflow run {binding['run_id']} finished"
            lacking = _finished_without(
                run.data,
                subject=(
                    f"{_NO_RUN_BOUND}, and the trial's earlier runs have no"
                    if borrowed
                    else f"{finished} without"
                ),
                metrics=keys,
                params=gate_params,
                tags=gate_tags,
                earlier=(earlier_metrics, params, tags),
            )
            if lacking is not None:
                if objective_key not in earlier_metrics.union(run.data.metrics):
                    raise ObjectiveMissingError(lacking)
                raise ValueError(lacking)
            logged = _trainer_metrics(run.data)
            if objective_key not in run.data.metrics and logged:
                # A trainer that logged metrics ran and did not report the objective, so an
                # earlier run's point is not its result; only a run that logged nothing
                # skipped finished training. The stand-in of a rerun that bound no run is
                # held to the same rule: an older run's objective is never reached past a
                # newer run that trained, or a mid-training value would publish as the
                # trial's final score (docs/invariants.md, invariant 39).
                subject = (
                    f"{_NO_RUN_BOUND}, and the trial's earlier run {binding['run_id']} has no"
                    if borrowed
                    else f"{finished} without"
                )
                raise ObjectiveMissingError(
                    f"{subject} metric {objective_key!r}; its trainer logged {', '.join(logged)}."
                )
            observations: dict[str, Observation] = {}
            for key in keys:
                history = []
                if key in run.data.metrics:
                    history = _metric_records(client, binding["run_id"], key)
                    if not history:
                        raise ValueError(f"{finished} with metric {key!r} but no history for it.")
                measured = [
                    (
                        request["code"].get(attempt["attempt_id"]),
                        [(history_position(r)[0], r) for r in points],
                    )
                    for attempt, points in (
                        *((p, _metric_records(client, p["run_id"], key)) for p in earlier),
                        (binding, history),
                    )
                    if points
                ]
                every = merge_attempt_histories([points for _, points in measured])
                same_code = merge_attempt_histories(same_code_attempts(measured))
                for identity, spec in selections.items():
                    if spec.metric_key != key:
                        continue
                    records = same_code if spec.select in ("min", "max") else every
                    if identity != observation_id(objective):
                        observations[identity] = select_observation(records, spec)
                        continue
                    try:
                        point = select_observation(records, spec)
                    except ValueError as exc:
                        # Only a missing point means the rerun left nothing; any other
                        # refusal is the trial's own evidence failing.
                        missing = not any(
                            spec.select != "step" or record.get("step") == spec.step
                            for record in records
                        )
                        if (borrowed or not history) and missing:
                            rerun = (
                                _NO_RUN_BOUND if borrowed else f"{finished} without metric {key!r}"
                            )
                            raise ObjectiveMissingError(
                                f"{rerun}; in the trial's earlier runs, {exc}"
                            ) from exc
                        raise
                    observations[identity] = point
                    objective_run = next(
                        str(record["run_id"])
                        for record in records
                        if (record.get("step"), record.get("timestamp"), record.get("value"))
                        == (point["step"], point["timestamp"], point["value"])
                    )
            final = client.get_run(binding["run_id"])
            verify_remote(final, binding)
            if borrowed and final.info.status != status:
                # The stand-in changed under the read, so its history may have grown: the
                # observations and the status must come from one reading of the run. A run's
                # status changes a bounded number of times, and the worker's budget ends it.
                continue
            if final.info.status != status or not readable_run_state(
                status, binding["run_mode"], final.data.tags, borrowed=borrowed
            ):
                raise ValueError(
                    f"MLflow run {binding['run_id']} was started again while it was read."
                )
            if not borrowed:
                params.update(final.data.params)
                tags.update(final.data.tags)
            tag_keys = set(gate_tags)
            if status != "FINISHED" and binding["run_mode"] == "managed":
                tag_keys.update((STATUS_BEFORE_DELIVERY, OUTCOME_TAG))
            capture: MlflowCapture = {
                "kind": "mlflow",
                "binding": binding,
                "earlier_bindings": earlier,
                "run_state": status,
                "query": query,
                "observations": observations,
                "retrieved_at": utc_now_iso(),
                "params": {key: params[key] for gate in gates for key in gate.params},
                "tags": {key: tags[key] for key in sorted(tag_keys)},
            }
            return {**json_object(capture), "objective_run_id": objective_run}
        if status in {"FAILED", "KILLED"}:
            raise ValueError(
                f"MLflow run {binding['run_id']} ended in {status!r}; only finished runs can "
                "provide evidence."
            )
        if time.monotonic() >= stop:
            raise TimeoutError(
                f"MLflow run was still {run.info.status} when timeout_seconds ran out."
            )
        time.sleep(min(request["settings"]["poll_seconds"], max(0, stop - time.monotonic())))


def _publish(client: _SdkClient, request: PublishRequest) -> JsonObject:
    """Upload a saved projection to its run and apply a managed run's terminal status.

    A historical upload sends only metric points and generation winner tags; a run the
    trainer ended unsuccessfully is never finished.

    :param _SdkClient client: Public MLflow client in the supervised worker.
    :param PublishRequest request: Trusted target, bound run, and projection.
    :raises ValueError: Termination was requested for a trainer-owned run, or a FINISHED
        outcome for a run the trainer ended unsuccessfully.
    :return JsonObject: Empty success response.
    """
    from mlflow.entities import Metric, Param, RunTag

    binding, projection = request["binding"], request["projection"]
    run = client.get_run(binding["run_id"])
    verify_remote(run, binding)
    historical = request.get("historical", False)
    finish = None if historical else request.get("finish")
    if finish and binding["run_mode"] != "managed":
        raise ValueError("Only runs PhaseSweep created may be terminated.")
    status = run.info.status
    attempt = request["name"].startswith("attempt-")
    if (
        attempt
        and finish == "FINISHED"
        and status != "RUNNING"
        and not readable_run_state(status, binding["run_mode"], run.data.tags)
    ):
        raise ValueError(
            f"MLflow run {binding['run_id']} ended in {status!r}, so it cannot be marked finished."
        )
    tags = dict(projection["tags"])
    current_winner = request.get("current_winner")
    if current_winner is True:
        tags[WINNER_TAG] = "true"
    elif current_winner is False:
        tags.pop(WINNER_TAG, None)
    if historical:
        tags = {
            key: value
            for key, value in tags.items()
            if key.startswith(WINNER_GENERATION_TAG_PREFIX)
        }
        if not projection["metrics"] and not tags:
            return {}
    if attempt and finish in ("FAILED", "KILLED") and status in ("RUNNING", "FINISHED"):
        tags[STATUS_BEFORE_DELIVERY] = status
    client.log_batch(
        binding["run_id"],
        metrics=[
            Metric(k, v, projection["timestamp"], 0) for k, v in projection["metrics"].items()
        ],
        params=[] if historical else [Param(k, v) for k, v in projection["params"].items()],
        tags=[RunTag(k, v) for k, v in tags.items()],
        synchronous=True,
    )
    if historical:
        return {}
    if attempt and WINNER_TAG not in tags and WINNER_TAG in run.data.tags:
        # The record is the run's newest reading, and that reading did not select it.
        client.delete_tag(binding["run_id"], WINNER_TAG)
    with TemporaryDirectory(prefix="phasesweep-mlflow-summary-") as directory:
        path = Path(directory) / f"{request['name']}.json"
        path.write_text(
            json.dumps(projection["summary"], sort_keys=True, allow_nan=False), encoding="utf-8"
        )
        client.log_artifact(binding["run_id"], str(path), artifact_path="phasesweep")
    if finish and status != finish:
        client.set_terminated(binding["run_id"], status=finish)
    if attempt and OUTCOME_TAG not in tags:
        # Clear the previous outcome after applying any status change, so it is readable on retry.
        for key in (OUTCOME_TAG, STATUS_BEFORE_DELIVERY):
            if key in run.data.tags:
                client.delete_tag(binding["run_id"], key)
    return {}


def read_projection(value: object) -> Projection:
    """Narrow a decoded projection to the shape an upload reads.

    :param object value: Decoded projection from a delivery record.
    :raises ValueError: A field is absent or has the wrong type.
    :return Projection: The narrowed projection.
    """
    projection = json_object(value)
    metrics = json_map(projection["metrics"], int, float)
    params = json_map(projection["params"], str)
    tags = json_map(projection["tags"], str)
    if metrics is None or params is None or tags is None:
        raise ValueError("MLflow projection needs numeric metrics and string params and tags.")
    return {
        "timestamp": json_required(projection["timestamp"], int, label="timestamp"),
        "metrics": metrics,
        "params": params,
        "tags": tags,
        "summary": json_object(projection["summary"]),
    }


def _dispatch(request: JsonObject) -> JsonObject:
    """Dispatch trusted controller requests using public MLflow APIs.

    :param JsonObject request: Trusted controller operation.
    :raises ValueError: The request names an action other than ``resolve``, ``create``,
        ``find``, ``capture``, or ``publish``, or its payload is malformed.
    :return JsonObject: Successful operation payload.
    """
    from mlflow import MlflowClient

    from phasesweep.evidence.mlflow import parse_query
    from phasesweep.tracking.models import MlflowSettings
    from phasesweep.tracking.records import validate_binding, validate_identity

    settings = MlflowSettings.model_validate(request["settings"]).target()
    client: _SdkClient = MlflowClient(tracking_uri=settings["tracking_uri"])
    action = request["action"]
    if action == "resolve":
        probe = request.get("probe", [])
        if not isinstance(probe, list):
            raise ValueError("MLflow resolve request has a malformed probe.")
        resolved: JsonObject = {}
        if "witness" not in request:
            resolved["experiment_id"] = _resolve(client, settings)
        else:
            held = holds_run(client, validate_binding(request["witness"]))
            resolved["witness_found"] = held
            try:
                resolved["experiment_id"] = _resolve(client, settings)
            except ValueError:
                # A store without the tree's runs is refused unless it was given up; the answer
                # still says whether the experiment resolves, which a give-up needs.
                if held:
                    raise
        if probe:
            runs = [validate_binding(item) for item in probe]
            resolved["absent"] = [run["run_id"] for run in runs if not holds_run(client, run)]
        return resolved
    if action == "create":
        creation: CreateRequest = {
            "action": "create",
            "settings": settings,
            "binding": validate_identity(request["binding"]),
            "run_name": json_required(request["run_name"], str, label="run_name"),
        }
        if "witness" in request:
            creation["witness"] = validate_binding(request["witness"])
        created = _create(client, creation)
        return json_object(created) if created is not None else {"witness_found": False}
    if action == "find":
        found = _find(
            client,
            {
                "action": "find",
                "settings": settings,
                "binding": validate_identity(request["binding"]),
                "timeout_at": json_required(request["timeout_at"], int, float, label="timeout_at"),
            },
        )
        return json_object(found)
    if action == "capture":
        earlier = request["earlier"]
        if not isinstance(earlier, list):
            raise ValueError("MLflow capture request lacks its earlier run bindings.")
        return _capture(
            client,
            {
                "action": "capture",
                "settings": settings,
                "binding": (
                    None if request["binding"] is None else validate_binding(request["binding"])
                ),
                "earlier": [validate_binding(item) for item in earlier],
                "code": json_map(request["code"], str) or {},
                "query": parse_query(request["query"]),
                "timeout_at": json_required(request["timeout_at"], int, float, label="timeout_at"),
            },
        )
    if action == "publish":
        current_winner = request.get("current_winner")
        return _publish(
            client,
            {
                "action": "publish",
                "settings": settings,
                "name": json_required(request["name"], str, label="name"),
                "binding": validate_binding(request["binding"]),
                "projection": read_projection(request["projection"]),
                "finish": json_required(request["finish"], str, type(None), label="finish"),
                "historical": request.get("historical") is True,
                "current_winner": current_winner if isinstance(current_winner, bool) else None,
            },
        )
    raise ValueError("Unknown internal MLflow operation.")


def _recorded_elsewhere(request: JsonObject, configured: object) -> str | None:
    """Find a run the request reads that the tree recorded at another address than the configured one.

    :param JsonObject request: Trusted controller operation.
    :param object configured: The configured address.
    :return str | None: The recorded address, or ``None`` when every run the request names was
        recorded at the configured one.
    """
    earlier = request.get("earlier")
    runs = [request.get("binding"), *(earlier if isinstance(earlier, list) else [])]
    for run in runs:
        recorded = run.get("tracking_uri") if isinstance(run, dict) else None
        if isinstance(recorded, str) and recorded != configured:
            return recorded
    return None


def respond(request_path: Path) -> JsonObject:
    """Answer one request without the SDK's error text, which may hold secrets.

    :param Path request_path: Private request file.
    :return JsonObject: The response, whose ``status`` names the outcome.
    """
    request = json_object(json.loads(request_path.read_text(encoding="utf-8")))
    try:
        return {"status": "ok", "result": _dispatch(request)}
    except ImportError as exc:
        missing = exc.name or "mlflow"
        return {
            "status": "unavailable",
            "message": _MLFLOW_MISSING
            if missing.partition(".")[0] == "mlflow"
            else f"Python module {missing!r}, which MLflow needs, is not installed.",
        }
    except OperationOutcomeUnknownError as exc:
        return {"status": "unknown", "message": str(exc)}
    except ObjectiveMissingError as exc:
        return {"status": "objective_missing", "message": str(exc)}
    except (ValueError, TimeoutError) as exc:
        return {"status": "error", "message": str(exc)}
    except Exception as exc:
        from mlflow.exceptions import MlflowException
        from requests.exceptions import RequestException

        if not isinstance(exc, MlflowException | RequestException | OSError):
            raise
        # The server's error code, e.g. PERMISSION_DENIED, or the HTTP status of an
        # artifact upload carries no secrets; the exception text may.
        code = _error_code(exc)
        cause = _failure_cause(exc)
        refused = next((e for e in error_chain(exc) if isinstance(e, ConnectionRefusedError)), None)
        not_found = code in {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", 404}
        settings = request.get("settings")
        configured = settings.get("tracking_uri") if isinstance(settings, dict) else None
        elsewhere = _recorded_elsewhere(request, configured) if not_found else None
        missing_capture = not_found and request["action"] == "capture"
        detail: str | None
        if refused is not None:
            cause = _failure_cause(refused)
            detail = None
        elif elsewhere is not None:
            # A recorded run missing from another address says the address names another
            # store, not that the run is gone, so the attempt is kept for that address.
            detail = (
                f"MLflow at {configured!r} does not hold a run this sweep recorded at {elsewhere!r}"
            )
        elif missing_capture:
            # A server restarted on the same port can be serving another database.
            # An explicitly deleted run is a separate verdict in verify_remote.
            detail = f"MLflow at {configured!r} does not hold a run this trial logged to"
        elif not_found:
            detail = "the experiment or run does not exist"
        elif code in {"INVALID_PARAMETER_VALUE", 400}:
            detail = (
                "MLflow rejected the configured experiment"
                if request["action"] == "resolve"
                else "MLflow rejected a logged name or value"
            )
        else:
            detail = None
        # A refused connection, a request that got no response, or a server error that is not
        # a verdict on the experiment, run or value leaves the request unanswered.
        unanswered = (
            refused is not None
            or elsewhere is not None
            or missing_capture
            or (isinstance(exc, RequestException) and exc.response is None)
            or (isinstance(exc, MlflowException) and code not in _ANSWERED_CODES)
        )
        return {
            "status": "unavailable" if unanswered else "error",
            "message": f"MLflow {request['action']} failed ({cause})"
            + (f": {detail}." if detail else "."),
        }


if __name__ == "__main__":
    raise SystemExit(serve_worker(__doc__, respond))
