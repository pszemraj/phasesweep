"""Evidence extractor and gate config models."""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple, TypeAlias, get_args
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    Field,
    field_validator,
    model_validator,
)

from phasesweep.config.common import (
    ConfigFloat,
    ConfigInt,
    StrictJsonScalar,
    _Frozen,
    _normalize_http_endpoint,
    check_bounds,
)
from phasesweep.runtime.json import canonical_json_sha256, number_or_none

if TYPE_CHECKING:
    from phasesweep.config.models import Experiment


def is_captured_stream(relative: str | Path) -> bool:
    """Say whether a normalized configured path names one of the attempt's captured streams.

    :param str | Path relative: Configured trial-relative path.
    :return bool: Whether it is ``stdout.log`` or ``stderr.log``.
    """
    return str(relative) in {"stdout.log", "stderr.log"}


def validate_trial_path(value: str, *, allow_root: bool = False) -> str:
    """Normalize a path inside the trial directory.

    :param str value: Candidate trial-relative path.
    :param bool allow_root: Accept ``.``, the trial directory itself, defaults to False.
    :raises ValueError: ``value`` is empty, absolute, has a ``..`` part, contains NUL, or
        names the trial directory when ``allow_root`` is False.
    :return str: The normalized path, the spelling stored and fingerprinted.
    """
    path = Path(value)
    if not value or "\0" in value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"trial-relative path required; got {value!r}.")
    normalized = posixpath.normpath(value)
    if not allow_root and normalized == ".":
        raise ValueError(f"trial-relative path required; got {value!r}, the trial directory.")
    return normalized


def _validate_json_key(value: str) -> str:
    """Require dotted JSON keys with non-empty segments.

    :param str value: Candidate dotted JSON key.
    :raises ValueError: If ``value`` has empty key segments.
    :return str: Validated JSON key.
    """
    if not value or any(not part for part in value.split(".")):
        raise ValueError(f"JSON key must be a non-empty dotted path; got {value!r}.")
    return value


def _validate_mlflow_read_key(value: str) -> str:
    """Refuse an MLflow metric, param or tag name inside the ``phasesweep.`` namespace.

    :param str value: Candidate MLflow name to read from the trainer's run.
    :raises ValueError: If ``value`` starts with ``phasesweep.``.
    :return str: The unchanged name.
    """
    if value.startswith("phasesweep."):
        raise ValueError(
            f"MLflow key {value!r} is in the reserved phasesweep. namespace, which is written "
            "by PhaseSweep onto the run; read a name the trainer logs."
        )
    return value


_TrialFilePath: TypeAlias = Annotated[str, AfterValidator(validate_trial_path)]
_JsonKey: TypeAlias = Annotated[str, AfterValidator(_validate_json_key)]
_MlflowReadKey: TypeAlias = Annotated[
    str, Field(min_length=1), AfterValidator(_validate_mlflow_read_key)
]


class JsonExtractor(_Frozen):
    """Extract a scalar from a JSON file via a dot-separated key path."""

    type: Literal["json"]
    path: _TrialFilePath = Field(description="Path relative to trial_dir, e.g. 'result.json'.")
    key: _JsonKey = Field(description="Dot-separated key into the JSON, e.g. 'eval.loss'.")


class JsonEnvelopeExtractor(_Frozen):
    """Extract a scalar from a versioned, attempt-bound result envelope."""

    type: Literal["json_envelope"]
    path: _TrialFilePath = Field(default="result.json", description="Path relative to trial_dir.")
    objective_name: str = Field(min_length=1)
    split: str = Field(min_length=1)
    policy: str = Field(min_length=1)
    checkpoint: str | None = Field(default=None, min_length=1)
    expected_step: ConfigInt | None = Field(default=None, ge=0)
    evaluation_axis: str = Field(
        default="step",
        min_length=1,
        description=(
            "Training-progress axis the sweep holds fixed, which selection's "
            "evaluation_point check compares ranked objectives on. 'step' is the "
            "envelope's evaluation step; any other name must appear in the "
            "envelope's evaluation.progress, e.g. 'tokens' for a fixed-token sweep."
        ),
    )

    @field_validator("path")
    @classmethod
    def _not_a_captured_stream(cls, value: str) -> str:
        """Refuse a captured stream's name, which PhaseSweep writes and report_objective cannot.

        :param str value: Validated trial-relative envelope path.
        :raises ValueError: ``value`` is ``stdout.log`` or ``stderr.log``.
        :return str: ``value``, unchanged.
        """
        if is_captured_stream(value):
            raise ValueError(
                f"json_envelope path {value!r} names a captured stream; report_objective() "
                "writes the envelope under PHASESWEEP_TRIAL_DIR, so name another file."
            )
        return value


class LogRegexExtractor(_Frozen):
    """Extract a scalar from a log file via regex with a named 'value' group."""

    type: Literal["log_regex"]
    file: _TrialFilePath = Field(
        default="stdout.log",
        description=(
            "File relative to trial_dir. 'stdout.log' and 'stderr.log' name the attempt's "
            "own captured streams; supply a custom path if your trainer logs elsewhere."
        ),
    )
    pattern: str = Field(
        description=(
            "Python regex with a named group 'value' that captures the metric. "
            r"Example: r'eval_loss=(?P<value>\S+)'."
        )
    )
    select: Literal["last", "first", "min", "max"] = "last"

    @field_validator("pattern")
    @classmethod
    def _valid_pattern(cls, value: str) -> str:
        """Require a compilable regex with the metric's named capture group.

        :param str value: Configured Python regex.
        :raises ValueError: The regex is invalid or lacks a named ``value`` group.
        :return str: Validated pattern, unchanged.
        """
        try:
            pattern = re.compile(value)
        except re.error as exc:
            raise ValueError(f"Invalid metric regex: {exc}") from exc
        if "value" not in pattern.groupindex:
            raise ValueError("Metric regex requires a named (?P<value>...) group.")
        return value


WANDB_DESTINATION_ENV = ("WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT")


class WandbDestination(NamedTuple):
    """Public location of the run a managed attempt logs to."""

    base_url: str
    entity: str
    project: str

    def environment(self) -> dict[str, str]:
        """Provide the managed trainer's destination bindings.

        :return dict[str, str]: The endpoint, entity and project as W&B environment variables.
        """
        return dict(zip(WANDB_DESTINATION_ENV, self, strict=True))


class _WandbSummarySource(_Frozen):
    """One normalized remote target and a bounded finished-summary query."""

    base_url: str = "https://api.wandb.ai"
    entity: str = Field(min_length=1, pattern=r"^[^/\s]+$")
    project: str = Field(min_length=1, pattern=r"^[^/\s]+$")
    poll_seconds: ConfigFloat = Field(default=2.0, gt=0)
    # W&B can serve a finished run's summary minutes after the run finished, so the default
    # rides out that lag.
    timeout_seconds: ConfigFloat = Field(default=600.0, ge=1)

    @property
    def destination(self) -> WandbDestination:
        """Return the configured run location separately from the reading settings.

        :return WandbDestination: Normalized endpoint, entity and project.
        """
        return WandbDestination(self.base_url, self.entity, self.project)

    @field_validator("base_url")
    @classmethod
    def _normalized_endpoint(cls, value: str) -> str:
        """Normalize the endpoint without admitting credentials or query strings.

        :param str value: Configured W&B API base URL.
        :raises ValueError: The URL is not HTTP(S) or carries credentials, a
            query, or a fragment.
        :return str: URL with lowercase scheme and host and no trailing slash.
        """
        parsed = urlsplit(value)
        endpoint = _normalize_http_endpoint(parsed)
        if endpoint is None:
            raise ValueError(
                "W&B base_url requires an HTTP(S) endpoint without credentials, query, or fragment."
            )
        return endpoint


def is_extremum_key(metric_key: str) -> bool:
    """Tell whether a W&B summary key has the form ``merge_attempts`` reduces.

    :param str metric_key: A configured W&B summary key.
    :return bool: Whether it reads ``<series>.min`` or ``<series>.max``.
    """
    series, _, operation = metric_key.rpartition(".")
    return bool(series) and operation in {"min", "max"}


class WandbExtractor(_WandbSummarySource):
    """Read a W&B summary key, optionally reducing its extrema across checkpoint attempts."""

    type: Literal["wandb"]
    metric_key: str = Field(min_length=1)
    merge_attempts: bool = Field(
        default=False,
        description="Reduce a .min or .max across checkpoint attempts instead of taking its summary value.",
    )
    evaluation_axis: str = Field(
        default="_step",
        min_length=1,
        description=(
            "History key logged alongside metric_key that marks where it was "
            "measured, e.g. 'eval/step' under define_metric('eval/*', "
            "step_metric='eval/step'). The W&B objective's axis marks its evaluation "
            "position and the progress used to retain min/max history on reruns. "
            "'_step' is W&B's own history step."
        ),
    )

    @model_validator(mode="after")
    def _validate_series(self) -> WandbExtractor:
        """Check the metric, its reduction and the progress axis they use.

        :raises ValueError: An opted-in key has no min/max reducer or the axis names the metric.
        :return WandbExtractor: Self, unchanged.
        """
        series = self.metric_key.rpartition(".")[0]
        if self.merge_attempts and not is_extremum_key(self.metric_key):
            raise ValueError(
                "merge_attempts requires a metric_key of the form <series>.min or <series>.max."
            )
        if self.evaluation_axis in {self.metric_key, series}:
            raise ValueError(
                f"evaluation_axis {self.evaluation_axis!r} names the metric's own series; "
                "set it to the key that marks where the metric was measured, such as eval/step."
            )
        return self


class MlflowExtractor(_Frozen):
    """Select a native metric-history observation from the attempt's MLflow run."""

    type: Literal["mlflow"]
    metric_key: _MlflowReadKey
    select: Literal["last", "min", "max", "step"]
    step: ConfigInt | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _exact_step(self) -> MlflowExtractor:
        """Require step exclusively for exact-step selection.

        :raises ValueError: Selector and step disagree.
        :return MlflowExtractor: Validated extractor.
        """
        if (self.select == "step") != (self.step is not None):
            raise ValueError("MLflow step is required exactly when select=step.")
        return self


class MlflowRequiredGate(_Frozen):
    """Require finite metrics and named metadata on the bound MLflow run."""

    type: Literal["mlflow_required"]
    metrics: list[_MlflowReadKey] = Field(default_factory=list)
    params: list[_MlflowReadKey] = Field(default_factory=list)
    tags: list[_MlflowReadKey] = Field(default_factory=list)

    @model_validator(mode="after")
    def _requirements(self) -> MlflowRequiredGate:
        """Require at least one presence declaration.

        :raises ValueError: The gate declares no requirements.
        :return MlflowRequiredGate: Validated gate.
        """
        if not (self.metrics or self.params or self.tags):
            raise ValueError("mlflow_required needs metrics, params, or tags.")
        return self


ObjectiveExtractor = (
    JsonExtractor | JsonEnvelopeExtractor | LogRegexExtractor | WandbExtractor | MlflowExtractor
)
LocalExtractor = JsonExtractor | JsonEnvelopeExtractor | LogRegexExtractor

ExtractorKind = Literal["json", "json_envelope", "log_regex", "wandb", "mlflow"]

EXTRACTOR_KINDS: frozenset[ExtractorKind] = frozenset(get_args(ExtractorKind))

#: The kinds a tracker serves, which a sweep cannot use for an observation.
REMOTE_EXTRACTOR_KINDS: frozenset[ExtractorKind] = frozenset({"wandb", "mlflow"})

#: The kinds whose recorded evidence names where on the evaluation axis the objective was measured.
POSITIONED_EXTRACTOR_KINDS: frozenset[ExtractorKind] = frozenset(
    {"json_envelope", "wandb", "mlflow"}
)


def no_position_reason(kinds: Sequence[str]) -> str:
    """State why objectives of these extractor kinds leave the ``evaluation_point`` check n/a.

    :param Sequence[str] kinds: The extractor kinds that record no position.
    :return str: A clause without a final period.
    """
    return f"{', '.join(kinds)} objectives record no evaluation position"


def best_value_position_reason(select: str) -> str:
    """State why an MLflow best-value selector leaves the ``evaluation_point`` check n/a.

    :param str select: The MLflow selector, ``min`` or ``max``.
    :return str: A clause without a final period.
    """
    return (
        f"mlflow select: {select} records the step where the best value fell, "
        "not how far each trial trained"
    )


class RequiredFileGate(_Frozen):
    """Require a file to exist under the trial directory."""

    type: Literal["required_file"]
    path: _TrialFilePath


class JsonEqualsGate(_Frozen):
    """Require exact JSON scalar type and value equality.

    Booleans, integers, and floats are distinct. Non-scalars and non-finite
    floats are rejected at config load.
    """

    type: Literal["json_equals"]
    path: _TrialFilePath
    key: _JsonKey
    value: StrictJsonScalar

    @field_validator("value", mode="before")
    @classmethod
    def _value_is_json_scalar(cls, value: object) -> object:
        """Reject unsupported scalar values with a diagnostic naming their type.

        :param object value: Raw expected value straight from the config.
        :raises ValueError: If ``value`` is not a JSON scalar, or is a
            non-finite float.
        :return object: The unchanged value, for the strict union to validate.
        """
        if not isinstance(value, (bool, int, float, str, type(None))):
            raise ValueError(
                "json_equals gate value must be a JSON scalar (bool, int, float, str, or "
                f"null); got {type(value).__name__}. Quote YAML dates ('2024-01-01') "
                "to compare against a JSON string."
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"json_equals gate value must be finite; got {value!r}.")
        return value


class JsonScalarBoundGate(_Frozen):
    """Require a JSON key to be a finite scalar within optional bounds."""

    type: Literal["json_scalar_bound"]
    path: _TrialFilePath
    key: _JsonKey
    min: ConfigFloat | None = None
    max: ConfigFloat | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> JsonScalarBoundGate:
        """Reject empty/non-finite bounds and ``min > max``.

        :return JsonScalarBoundGate: Validated gate config.
        """
        check_bounds(self.min, self.max)
        return self


class ArtifactSizeGate(_Frozen):
    """Require artifact bytes to fall inside optional bounds.

    Directory sources recursively count regular files and file-symlink targets,
    but do not traverse directory symlinks.
    """

    type: Literal["artifact_size"]
    source: Literal["file", "directory", "json"]
    path: Annotated[str, AfterValidator(lambda value: validate_trial_path(value, allow_root=True))]
    key: _JsonKey | None = None
    min_bytes: ConfigInt | None = Field(default=None, ge=0)
    max_bytes: ConfigInt | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_source_and_bounds(self) -> ArtifactSizeGate:
        """Reject ambiguous source specs and invalid byte bounds.

        :raises ValueError: If source/key pairing or byte bounds are invalid.
        :return ArtifactSizeGate: Validated gate config.
        """
        if self.source != "directory" and not Path(self.path).parts:
            raise ValueError(
                "artifact_size gate path='.' is valid only with source=directory; "
                f"source={self.source!r} requires a descendant file path."
            )
        if self.source == "json" and self.key is None:
            raise ValueError("artifact_size gate with source=json must define key.")
        if self.source != "json" and self.key is not None:
            raise ValueError("artifact_size gate key is only valid with source=json.")
        check_bounds(self.min_bytes, self.max_bytes, names=("min_bytes", "max_bytes"))
        return self


class Sha256Gate(_Frozen):
    """Require a file's SHA-256 digest to match an expected hex string."""

    type: Literal["sha256"]
    path: _TrialFilePath
    sha256: str

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        """Require a full 64-character lowercase/uppercase hex digest.

        :param str value: Candidate SHA-256 hex digest.
        :raises ValueError: If ``value`` is not a full hex digest.
        :return str: Lowercase SHA-256 hex digest.
        """
        if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            raise ValueError("sha256 gate requires a full 64-character hex digest.")
        return value.lower()


class WandbSummaryRequiredGate(_WandbSummarySource):
    """Require keys in the same finished capture used by other remote consumers."""

    type: Literal["wandb_summary_required"]
    keys: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)


def wandb_gate_identity(gate: WandbSummaryRequiredGate) -> str:
    """Return a canonical identity for one W&B summary-presence gate.

    :param WandbSummaryRequiredGate gate: Gate whose declaration is frozen into a capture.
    :return str: SHA-256 identity stable across enclosing gate-list reordering.
    """
    identity = {
        "base_url": gate.base_url,
        "entity": gate.entity,
        "project": gate.project,
        "keys": sorted(set(gate.keys)),
    }
    return canonical_json_sha256(identity)


@dataclass(frozen=True)
class WandbQuery:
    """An attempt's shared query compiled from existing evidence declarations."""

    source: _WandbSummarySource
    numeric_keys: tuple[str, ...]
    presence_keys: tuple[str, ...]
    constraint_keys: tuple[tuple[str, str], ...] = ()
    gate_keys: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # The objective's summary key when W&B supplies the objective; a rerun's result is
    # assembled around it from its trial's runs.
    objective_key: str | None = None
    merged_keys: tuple[str, ...] = ()


def compile_wandb_query(
    experiment: Experiment, gates: list[Gate], *, gate_location: str = "gates"
) -> WandbQuery | None:
    """Compile a phase's W&B readers and gates into one target and one capture.

    :param Experiment experiment: Primary objective and scalar constraints.
    :param list[Gate] gates: Current phase's gates.
    :param str gate_location: Configuration path of the gates, for conflict errors.
    :raises ValueError: The readers disagree on target or a key's merge_attempts.
    :return WandbQuery | None: The agreed query, polling with the shortest ``poll_seconds`` and waiting the longest ``timeout_seconds`` among the readers, or None without a W&B reader.
    """
    consumers: list[tuple[str, _WandbSummarySource]] = []
    if isinstance(experiment.metric.extractor, WandbExtractor):
        consumers.append(("metric.extractor", experiment.metric.extractor))
    consumers.extend(
        (f"constraints[{index}].extractor", constraint.extractor)
        for index, constraint in enumerate(experiment.constraints)
        if isinstance(constraint.extractor, WandbExtractor)
    )
    consumers.extend(
        (f"{gate_location}[{index}]", gate)
        for index, gate in enumerate(gates)
        if isinstance(gate, WandbSummaryRequiredGate)
    )
    if not consumers:
        return None
    first_location, first = consumers[0]
    for location, source in consumers[1:]:
        for field in ("base_url", "entity", "project"):
            if getattr(source, field) != getattr(first, field):
                raise ValueError(
                    f"{location}.{field} conflicts with {first_location}.{field}; W&B consumers "
                    "must read one run, so they share base_url, entity and project."
                )
    # Polling never changes what the one capture reads, so it waits as long and polls as often
    # as the most patient and the most eager consumer ask.
    shared = first.model_copy(
        update={
            "poll_seconds": min(source.poll_seconds for _, source in consumers),
            "timeout_seconds": max(source.timeout_seconds for _, source in consumers),
        }
    )
    numeric: dict[str, bool] = {}
    for location, source in consumers:
        if not isinstance(source, WandbExtractor):
            continue
        if numeric.setdefault(source.metric_key, source.merge_attempts) != source.merge_attempts:
            raise ValueError(
                f"{location}.merge_attempts conflicts with another W&B extractor for "
                f"{source.metric_key!r}; extractors sharing a key must agree on merge_attempts."
            )
    presence = {
        key
        for _, source in consumers
        if isinstance(source, WandbSummaryRequiredGate)
        for key in source.keys
    }
    return WandbQuery(
        shared,
        tuple(sorted(numeric)),
        tuple(sorted(presence)),
        tuple(
            (constraint.name, constraint.extractor.metric_key)
            for constraint in experiment.constraints
            if isinstance(constraint.extractor, WandbExtractor)
        ),
        tuple(
            (wandb_gate_identity(gate), tuple(sorted(set(gate.keys))))
            for gate in gates
            if isinstance(gate, WandbSummaryRequiredGate)
        ),
        objective_key=(
            experiment.metric.extractor.metric_key
            if isinstance(experiment.metric.extractor, WandbExtractor)
            else None
        ),
        merged_keys=tuple(sorted(key for key, merge in numeric.items() if merge)),
    )


def validate_wandb_capture(capture: object) -> None:
    """Validate the retained W&B subset without constructing a client.

    :param object capture: Accepted remote evidence.
    :raises ValueError: Capture structure, target or numeric evidence is malformed.
    """
    if not isinstance(capture, Mapping) or capture.get("kind") != "wandb":
        raise ValueError("invalid remote capture")
    for field in ("base_url", "entity", "project", "run_id", "retrieved_at"):
        if not isinstance(capture.get(field), str) or not capture[field]:
            raise ValueError(f"missing remote {field}")
    try:
        target = _WandbSummarySource(
            base_url=capture["base_url"], entity=capture["entity"], project=capture["project"]
        )
    except ValueError as exc:
        raise ValueError("invalid remote target") from exc
    if target.base_url != capture["base_url"]:
        raise ValueError("remote target is not normalized")
    values = capture.get("values")
    present = capture.get("present_keys")
    if (
        not isinstance(values, Mapping)
        or not isinstance(present, list)
        or any(not isinstance(key, str) or not key for key in present)
    ):
        raise ValueError("invalid remote summary subset")
    for key, value in values.items():
        number = number_or_none(value)
        if not isinstance(key, str) or not key or number is None or not math.isfinite(number):
            raise ValueError("invalid remote numeric evidence")


def compose_wandb_environment(
    query: WandbQuery,
    configured: Mapping[str, str],
    environment: Mapping[str, str],
    *,
    require_online: bool = True,
) -> dict[str, str]:
    """Bind the W&B destination into the trainer environment, leaving run ID and resume to launch.

    :param WandbQuery query: Phase's agreed target and evidence requirements.
    :param Mapping[str, str] configured: Explicit experiment environment entries.
    :param Mapping[str, str] environment: Already composed trainer environment.
    :param bool require_online: Whether disabled/offline ambient logging is invalid for this use.
    :return dict[str, str]: Bound base environment, before the attempt's run bindings.
    :raises ValueError: Explicit managed settings conflict, or remote logging is disabled.
    """
    bindings = query.source.destination.environment()
    for key, expected in bindings.items():
        if key in configured:
            actual = configured[key]
            if key == "WANDB_BASE_URL":
                actual = _WandbSummarySource._normalized_endpoint(actual)
            if actual != expected:
                raise ValueError(
                    f"env.{key} conflicts with managed W&B evidence; remove it or match the evidence target."
                )
    if "WANDB_RUN_ID" in configured:
        raise ValueError(
            "env.WANDB_RUN_ID conflicts with the W&B run ID PhaseSweep sets per attempt; remove it."
        )
    if "WANDB_RESUME" in configured:
        raise ValueError(
            "env.WANDB_RESUME conflicts with the resume policy PhaseSweep sets: every attempt "
            "starts a new W&B run; remove it."
        )
    if require_online and (
        environment.get("WANDB_MODE", "online").lower() in {"offline", "dryrun", "disabled"}
        or environment.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes", "on"}
    ):
        raise ValueError(
            "W&B evidence requires online logging; remove offline/disabled W&B settings."
        )
    result = dict(environment)
    result.update(bindings)
    result.pop("WANDB_RUN_ID", None)
    result.pop("WANDB_RESUME", None)
    return result


Gate = Annotated[
    RequiredFileGate
    | JsonEqualsGate
    | JsonScalarBoundGate
    | ArtifactSizeGate
    | Sha256Gate
    | WandbSummaryRequiredGate
    | MlflowRequiredGate,
    Field(discriminator="type"),
]
