"""Import-safe record shapes for native MLflow tracking."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal, NotRequired, TypeAlias, TypeGuard

from pydantic import Field, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from phasesweep.config.common import is_sha256_hex
from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION, MlflowRecordSchemaVersion
from phasesweep.runtime.json import JsonObject, versioned_object

RunMode: TypeAlias = Literal["managed", "trainer"]
"""Whether PhaseSweep creates the attempt's MLflow run or the trainer does."""
IdentityText: TypeAlias = Annotated[str, Field(min_length=1)]
CaptureRunState: TypeAlias = Literal["RUNNING", "FINISHED", "FAILED", "KILLED"]
STATUS_BEFORE_DELIVERY = "phasesweep.status_before_delivery"
# The terminal status PhaseSweep delivered to a run whose attempt or generation it did not accept.
OUTCOME_TAG = "phasesweep.outcome"
# Marks the run the newest reading that names it selected as a phase winner.
WINNER_TAG = "phasesweep.winner"
WINNER_GENERATION_TAG_PREFIX = "phasesweep.winner_generation."
# The full generation ID must fit in MLflow's 250-character tag key.
MLFLOW_GENERATION_ID_MAX_LENGTH = 250 - len(WINNER_GENERATION_TAG_PREFIX)


def readable_run_state(
    status: object, mode: RunMode, tags: Mapping[str, str], *, borrowed: bool = False
) -> TypeGuard[CaptureRunState]:
    """Recognize a finished trainer's native status or the outcome PhaseSweep applied to it.

    :param object status: MLflow status at capture.
    :param RunMode mode: Owner of the bound run.
    :param Mapping[str, str] tags: Native tags at capture, or their retained subset.
    :param bool borrowed: The run is a trainer-owned rerun's earlier run, read whatever its
        status, defaults to False.
    :return bool: Whether MLflow permits reading evidence after successful local training.
    """
    return (
        status == "FINISHED"
        or (borrowed and mode == "trainer" and status in ("RUNNING", "FAILED", "KILLED"))
        or (
            mode == "managed"
            and status in ("FAILED", "KILLED")
            and tags.get(OUTCOME_TAG) == status
            and tags.get(STATUS_BEFORE_DELIVERY) in ("RUNNING", "FINISHED")
        )
    )


class MlflowTarget(TypedDict):
    """The configured address, experiment selector and polling budgets a supervised worker receives."""

    tracking_uri: str
    experiment_id: str | None
    experiment_name: str | None
    poll_seconds: float
    timeout_seconds: float


class SourceRecord(TypedDict):
    """``source.json``: where the tree's runs were last found, and the experiment they are in.

    A configured address that differs is the same target when a recorded run is found there;
    a configured selector is the same experiment when it resolves to ``experiment_id``.
    """

    schema_version: int
    tracking_uri: str
    experiment_id: str
    given_up_run_id: NotRequired[str]
    """The newest summary run, whose store ``sync-tracking --new-store`` gave up for good. While
    that run stays the newest, the store at ``tracking_uri`` stands in for it."""


class RunIdentity(TypedDict):
    """The exact attempt a native run must carry, known before the run exists."""

    schema_version: MlflowRecordSchemaVersion
    tracking_uri: IdentityText
    experiment_id: IdentityText
    experiment: IdentityText
    phase: IdentityText
    generation_id: IdentityText
    attempt_id: IdentityText
    overrides_sha256: str
    run_mode: RunMode
    parent_run_id: NotRequired[str]


class RunBinding(RunIdentity):
    """A run identity bound to its native MLflow run."""

    run_id: str


class Observation(TypedDict):
    """One selected metric point and its native position."""

    value: float
    step: int
    timestamp: int


class MlflowQuery(TypedDict):
    """Shared native selections and gates of one phase, as extractor and gate dumps."""

    revision: int
    objective: JsonObject
    constraints: dict[str, JsonObject]
    gates: list[JsonObject]
    selections: dict[str, JsonObject]


class MlflowCapture(TypedDict):
    """Frozen native evidence captured from one finished run and the trial's earlier runs.

    ``binding`` is the attempt's run, or the trial's newest earlier run for a trainer-owned
    rerun that bound none; ``earlier_bindings`` are the other runs merged under it, oldest first.
    """

    kind: Literal["mlflow"]
    binding: RunBinding
    earlier_bindings: list[RunBinding]
    run_state: CaptureRunState
    query: MlflowQuery
    observations: dict[str, Observation]
    retrieved_at: str
    params: dict[str, str]
    tags: dict[str, str]


class Projection(TypedDict):
    """A retryable result mirror with a stable metric timestamp."""

    timestamp: int
    metrics: dict[str, float]
    params: dict[str, str]
    tags: dict[str, str]
    summary: JsonObject


class DeliveryRecord(TypedDict):
    """A projection retained until its upload is acknowledged, or dropped once its run is gone.

    A ``dropped`` record's run no longer exists in the experiment's own store, so it is never
    sent and counts neither as pending nor as delivered.
    """

    schema_version: MlflowRecordSchemaVersion
    generation_id: str
    binding: RunBinding
    projection: Projection
    finish: str | None
    state: Literal["pending", "delivered", "dropped"]


class ResolveAction(TypedDict):
    """Controller request to resolve the configured experiment, and to look up ``witness``.

    The answer says whether the configured server holds the tree's recorded ``witness`` run,
    and carries the experiment ID whenever the configured experiment resolves there. With
    ``probe``, it also lists under ``absent`` the probed runs the server does not hold; a
    deleted run is held.
    """

    action: Literal["resolve"]
    witness: NotRequired[RunBinding]
    probe: NotRequired[list[RunBinding]]


class CreateAction(TypedDict):
    """Controller request to bind or create the run carrying an identity.

    ``witness`` is an attempt's generation summary run, which the store must hold before the
    attempt's run is created there.
    """

    action: Literal["create"]
    binding: RunIdentity
    run_name: str
    witness: NotRequired[RunBinding]


class FindAction(TypedDict):
    """Controller request to look up, and never create, the run carrying an identity."""

    action: Literal["find"]
    binding: RunIdentity
    timeout_at: float


class PublishAction(TypedDict):
    """Controller request to mirror a retained delivery record."""

    action: Literal["publish"]
    name: str
    binding: JsonObject
    projection: JsonObject
    finish: str | None
    historical: bool
    current_winner: NotRequired[bool]


TrackingAction: TypeAlias = ResolveAction | CreateAction | FindAction | PublishAction
"""A controller request before the configured target is attached."""


class CreateRequest(CreateAction):
    """A create action with its target."""

    settings: MlflowTarget


class FindRequest(FindAction):
    """A find action with its target."""

    settings: MlflowTarget


class FindResult(TypedDict):
    """The outcome of a find: the verified binding when exactly one run carries the identity."""

    found: bool
    binding: NotRequired[RunBinding]


class PendingCreation(TypedDict):
    """A creation request kept until its run is bound or recovery retires it."""

    schema_version: MlflowRecordSchemaVersion
    identity: RunIdentity


class CaptureRequest(TypedDict):
    """Worker request to fetch finished evidence for a bound run and the trial's earlier runs.

    ``binding`` is ``None`` for a trainer-owned rerun that bound no run, which ``earlier``
    then scores alone. ``code`` identifies each attempt's code.
    """

    action: Literal["capture"]
    settings: MlflowTarget
    binding: RunBinding | None
    earlier: list[RunBinding]
    code: dict[str, str]
    query: MlflowQuery
    timeout_at: float


class PublishRequest(TypedDict):
    """Worker request to mirror a validated projection."""

    action: Literal["publish"]
    settings: MlflowTarget
    name: str
    binding: RunBinding
    projection: Projection
    finish: str | None
    historical: NotRequired[bool]
    current_winner: NotRequired[bool | None]


_IDENTITY_ADAPTER: TypeAdapter[RunIdentity] = TypeAdapter(RunIdentity)


_INVALID_BINDING = "MLflow run binding is malformed."


def validate_identity(identity: object) -> RunIdentity:
    """Narrow a decoded attempt identity; extra keys such as ``run_id`` are dropped.

    :param object identity: Decoded identity or binding.
    :raises ValueError: The identity is malformed or not in the current format.
    :return RunIdentity: The narrowed identity.
    """
    identity = versioned_object(
        identity, record="MLflow run binding", version=MLFLOW_RECORD_SCHEMA_VERSION
    )
    if not is_sha256_hex(identity.get("overrides_sha256")):
        raise ValueError(_INVALID_BINDING)
    try:
        return _IDENTITY_ADAPTER.validate_python(
            {k: v for k, v in identity.items() if k != "parent_run_id" or v is not None},
            strict=True,
        )
    except ValidationError:
        raise ValueError(_INVALID_BINDING) from None


def validate_binding(binding: object) -> RunBinding:
    """Narrow a decoded run binding: an identity plus its native run ID.

    :param object binding: Decoded local run binding.
    :raises ValueError: The binding is malformed or not in the current format.
    :return RunBinding: The narrowed binding.
    """
    identity = validate_identity(binding)
    run_id = binding.get("run_id") if isinstance(binding, dict) else None
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(_INVALID_BINDING)
    return {**identity, "run_id": run_id}
