"""Pydantic config models for experiments, phases, and protocols."""

from __future__ import annotations

import posixpath
import re
import string
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    JsonValue,
    SkipValidation,
    ValidationInfo,
    field_validator,
    model_validator,
)

from phasesweep.config.common import (
    ConfigFloat,
    ConfigInt,
    ConfigPath,
    _find_prefix_collisions,
    _Frozen,
    _validate_safe_name,
    anchor_relative_path,
    check_bounds,
)
from phasesweep.config.search import (
    CategoricalParam,
    Repeats,
    Sampler,
    SearchParam,
    _is_numeric_string,
    _numeric_spellings,
    _placeholder_values_for,
    _validate_sampler_search_space,
    phase_draws,
    sampler_capability_line,
    sampler_search_space,
    sampler_warnings,
    search_space_warnings,
)
from phasesweep.evidence.models import (
    POSITIONED_EXTRACTOR_KINDS,
    Gate,
    JsonEnvelopeExtractor,
    LocalExtractor,
    MlflowExtractor,
    ObjectiveExtractor,
    WandbExtractor,
    WandbQuery,
    WandbSummaryRequiredGate,
    _WandbSummarySource,
    best_value_position_reason,
    compose_wandb_environment,
    no_position_reason,
    wandb_gate_identity,
)
from phasesweep.runtime.commands import (
    _OverrideValueError,
    _render_override_value,
    _validate_file_config_value,
    flatten_trainer_config,
    render_command,
    trial_substitutions,
)
from phasesweep.runtime.files import (
    artifact_root_path,
    file_url_path,
    journal_file_path,
    local_storage_url,
)
from phasesweep.runtime.json import JsonObject, float_or_none
from phasesweep.runtime.terminal import ReportFields
from phasesweep.tracking.models import MlflowSettings

OverrideFormat = Literal["yaml_file", "argparse", "hydra", "json_file"]

TRIAL_BOUND_ENV = (
    "PHASESWEEP_TRIAL_DIR",
    "PHASESWEEP_TRIAL_ID",
    "PHASESWEEP_PHASE",
    "PHASESWEEP_RUN_NAME",
    "PHASESWEEP_GENERATION_ID",
    "PHASESWEEP_ATTEMPT_ID",
    "PHASESWEEP_OVERRIDES_SHA256",
    "PHASESWEEP_OBJECTIVE_PATH",
)

_PLACEHOLDERS = (
    "config_path",
    "overrides",
    "overrides_path",
    "trial_dir",
    "trial_id",
    "phase",
    "run_name",
)

#: The trial_command placeholder that carries the trainer input under each override_format.
_INPUT_PLACEHOLDER: dict[OverrideFormat, str] = {
    "yaml_file": "config_path",
    "json_file": "overrides_path",
    "argparse": "overrides",
    "hydra": "overrides",
}

_OVERRIDE_KEY = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")


class Metric(_Frozen):
    """Primary optimization objective: name, direction, how to extract it, and viability bounds."""

    name: str = Field(default="objective", min_length=1)
    goal: Literal["minimize", "maximize"] = "minimize"
    extractor: ObjectiveExtractor = Field(discriminator="type")
    max: ConfigFloat | None = None
    min: ConfigFloat | None = None

    @model_validator(mode="after")
    def _validate_viability_bounds(self) -> Metric:
        """Refuse inverted viability bounds.

        :return Metric: Self, unchanged.
        """
        check_bounds(self.min, self.max, required=False)
        return self

    @field_validator("name")
    @classmethod
    def _reject_reserved_name(cls, value: str) -> str:
        """Refuse ``goal``, which the winner record uses for the direction.

        :param str value: Configured metric name.
        :raises ValueError: The name is ``goal``.
        :return str: The name, unchanged.
        """
        if value == "goal":
            raise ValueError("name 'goal' is reserved for the winner's direction; choose another.")
        return value


def _metric_semantics_payload(metric: Metric) -> JsonObject:
    """Return the persisted and agent-visible semantics of one metric.

    :param Metric metric: Configured optimization metric.
    :return JsonObject: Metric name, goal, and the extractor kind under ``objective_evidence``.
    """
    return {
        "name": metric.name,
        "goal": metric.goal,
        "objective_evidence": {"kind": metric.extractor.type},
    }


def _extractor_fields(extractor: _Frozen) -> tuple[str, ...]:
    """Describe an extractor as its kind and its set ``key=value`` fields.

    :param _Frozen extractor: A configured metric or observation extractor.
    :return tuple[str, ...]: The kind, then the fields in declaration order; a string is quoted when empty or holding whitespace or a double quote, and escaped when it spans lines.
    """
    fields = extractor.model_dump(mode="json", exclude_none=True)
    kind = fields.pop("type")
    shown: list[str] = []
    for key, value in fields.items():
        if isinstance(value, bool):
            text = str(value).lower()
        elif not isinstance(value, str):
            text = str(value)
        elif value and value.splitlines() != [value]:
            text = repr(value)
        elif value and not any(char.isspace() or char == '"' for char in value):
            text = value
        else:
            text = '"' + value.replace('"', '\\"') + '"'
        shown.append(f"{key}={text}")
    return (str(kind), *shown)


def experiment_contract_lines(experiment: Experiment) -> list[str | ReportFields]:
    """List the experiment-level contract lines that ``validate`` and ``run --dry-run`` print.

    :param Experiment experiment: Loaded experiment.
    :return list[str | ReportFields]: One line per experiment-wide contract, in print order.
    """
    metric = experiment.metric
    bounds = metric.model_dump(mode="json", include={"min", "max"}, exclude_none=True)
    kind, *fields = _extractor_fields(metric.extractor)
    cwd = experiment.execution.cwd
    lines: list[str | ReportFields] = [
        ReportFields(
            (
                f"metric={metric.name!r}",
                f"goal={metric.goal}",
                *(f"{key}={value}" for key, value in bounds.items()),
                f"extractor={kind}",
                *fields,
            )
        ),
        _evaluation_point_line(metric),
        *(
            ReportFields(
                (
                    "observe",
                    f"{observation.name}:",
                    *_extractor_fields(observation.extractor),
                    "(report-only)",
                )
            )
            for observation in experiment.observe
        ),
        _environment_contract_line(experiment),
        (
            "trainer cwd: follows the directory phasesweep runs from (the catalog cwd under "
            "MCP) and is part of the study identity; set execution.cwd to pin it"
            if cwd is None
            else f"trainer cwd: {experiment.execution.resolved_cwd()} "
            "(execution.cwd; part of the study identity)"
        ),
    ]
    if experiment.mlflow is not None:
        lines.append(
            "MLflow target: unchecked by validate and dry-run; credentials and experiment "
            "access are checked before the phase's first trial."
        )
    return lines


#: The runtime placeholders a ``trainer_config`` string expands; no other override value does.
_TRAINER_CONFIG_PLACEHOLDERS = tuple(trial_substitutions(Path(), 0, "", ""))

_ConfiguredValue = tuple[str, str, str, object]


def _configured_values(experiment: Experiment) -> Iterator[_ConfiguredValue]:
    """Yield every value the trainer receives as written, with where it was configured.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[_ConfiguredValue]: ``(kind, where, key, value)`` for each flattened ``trainer_config`` value, each ``fixed_overrides`` value and each categorical choice, repeat axis included; ``kind`` is ``trainer_config``, ``fixed_overrides`` or ``choice``, and ``where`` names the phase for the last two.
    """
    try:
        flat = flatten_trainer_config(experiment.trainer_config)
    except (TypeError, ValueError):
        # A file format may nest a mapping beside a literal dotted key; only a command-line
        # format refuses that, in validation.
        flat = {}
    for key, value in flat.items():
        yield "trainer_config", "trainer_config", key, value
    for phase in experiment.phases:
        for key, value in phase.fixed_overrides.items():
            yield "fixed_overrides", f"phase {phase.name!r} fixed_overrides", key, value
        for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
            if isinstance(param, CategoricalParam):
                axis = (
                    "repeats"
                    if phase.repeats is not None and key == phase.repeats.key
                    else "search_space"
                )
                for choice in param.choices:
                    yield "choice", f"phase {phase.name!r} {axis}", key, choice


def _argparse_flags(
    values: list[_ConfiguredValue], predicate: Callable[[object], bool]
) -> list[str]:
    """Name each configured key whose value satisfies ``predicate``, once, as the flag argparse would get.

    :param list[_ConfiguredValue] values: The experiment's configured values.
    :param Callable[[object], bool] predicate: Tells whether a value renders badly.
    :return list[str]: ``--key (where)`` labels in configuration order.
    """
    return list(
        dict.fromkeys(f"--{key} ({where})" for _, where, key, value in values if predicate(value))
    )


def _strings(value: object) -> Iterator[str]:
    """Yield the strings in a configured value, looking inside lists and mappings.

    :param object value: A configured override value.
    :return Iterator[str]: Each string it holds.
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)


def experiment_warnings(experiment: Experiment) -> list[str]:
    """List experiment-wide advisory warnings; none blocks a run.

    :param Experiment experiment: Loaded experiment.
    :return list[str]: One sentence per warning.
    """
    warnings: list[str] = []
    values = list(_configured_values(experiment))
    if experiment.override_format == "argparse":
        if flags := _argparse_flags(values, lambda value: isinstance(value, bool)):
            warnings.append(
                "argparse renders booleans as --key=true/--key=false, which a store_true flag "
                f"rejects: {', '.join(flags)}. Set them in trial_command."
            )
        if flags := _argparse_flags(values, lambda value: value is None or isinstance(value, list)):
            warnings.append(
                "argparse renders a list or null as --key=[a,b] or --key=None, which an nargs or "
                f"typed parser does not read as a list or as None: {', '.join(flags)}. Set them "
                "in trial_command."
            )
    for kind, where, key, value in values:
        if kind != "choice":
            text = next((text for text in _strings(value) if _is_numeric_string(text)), None)
            if text is not None:
                warnings.append(
                    f"{key!r} in {where} is the string {text!r}, not a number (YAML 1.1 reads an "
                    f"exponent without a decimal point and sign as text). Write {text.strip()} as "
                    f"{_numeric_spellings(text)}."
                )
    placeholders = {
        (where, key, placeholder)
        for kind, where, key, value in values
        if kind != "trainer_config"
        for text in _strings(value)
        for placeholder in _TRAINER_CONFIG_PLACEHOLDERS
        if placeholder in text
    }
    warnings.extend(
        f"{key!r} in {where} holds {placeholder}, which stays literal there: only trainer_config "
        "is substituted. Put the value in trainer_config."
        for where, key, placeholder in sorted(placeholders)
    )
    bounded = [
        name
        for name, present in (
            ("constraints", bool(experiment.constraints)),
            (
                "metric.min/metric.max",
                experiment.metric.min is not None or experiment.metric.max is not None,
            ),
        )
        if present
    ]
    warnings.extend(
        f"Phase {phase.name!r}: sampler cmaes does not use feasibility, so it can keep sampling "
        f"toward a region that breaks {' and '.join(bounded)}; tpe steers away from infeasible "
        "trials and cmaes does not."
        for phase in experiment.phases
        if bounded and phase.sampler.type == "cmaes"
    )
    explicit_devices = [
        repr(phase.name)
        for phase in experiment.phases
        if phase.gpu_ids is not None or phase.gpu_devices is not None
    ]
    if sys.platform == "darwin" and explicit_devices:
        warnings.append(
            f"gpu_ids/gpu_devices of phase {', '.join(explicit_devices)} are not checked on macOS: "
            "validate and dry runs accept them here, the host that runs the sweep checks them, "
            "and a run on macOS refuses them."
        )
    listed = experiment.execution.inherit_env
    credentials = sorted(
        name
        for name in (listed if isinstance(listed, list) else [])
        if re.search(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL", name, re.IGNORECASE)
    )
    if credentials:
        warnings.append(
            f"execution.inherit_env lists names that look like credentials: {', '.join(credentials)}. "
            "Each trial records their values in plain text in the study ledger; move them to "
            "execution.passthrough_env."
        )
    return warnings


def experiment_disclosures(
    experiment: Experiment,
) -> Iterator[tuple[Phase | None, list[tuple[bool, str | ReportFields]]]]:
    """Yield the contract and warning lines ``validate`` and ``run --dry-run`` print, in order.

    :param Experiment experiment: Loaded experiment to describe.
    :return Iterator[tuple[Phase | None, list[tuple[bool, str | ReportFields]]]]: The phase (``None`` for the experiment block) and its lines, each flagged ``True`` when a warning.
    """
    yield (
        None,
        [
            *((False, line) for line in experiment_contract_lines(experiment)),
            (
                False,
                f"artifact root: {artifact_root_path(experiment.workdir, experiment.experiment)}",
            ),
            *((True, line) for line in experiment_warnings(experiment)),
        ],
    )
    for phase in experiment.phases:
        yield (
            phase,
            [
                (False, sampler_capability_line(phase, persistent=experiment.persistent)),
                *(
                    [
                        (
                            False,
                            "grid order: configurations are shuffled by sampler.seed, not listed choice order."
                            + (
                                " Repeat values stay consecutive in their listed order."
                                if phase.repeats is not None
                                else ""
                            ),
                        )
                    ]
                    if phase.sampler.type == "grid" and phase_draws(phase)
                    else []
                ),
                *((True, line) for line in sampler_warnings(phase)),
                *((True, line) for line in search_space_warnings(phase)),
            ],
        )


def _evaluation_point_line(metric: Metric) -> str:
    """Describe whether the objective source binds a comparable evaluation position.

    :param Metric metric: Configured optimization metric.
    :return str: One line naming the support, the axis and what binds the position.
    """
    extractor = metric.extractor
    prefix = "evaluation_point check:"
    if extractor.type not in POSITIONED_EXTRACTOR_KINDS:
        return f"{prefix} n/a ({no_position_reason([extractor.type])})"
    if isinstance(extractor, JsonEnvelopeExtractor):
        source = (
            "the envelope; any other axis from evaluation.progress"
            if extractor.evaluation_axis == "step"
            else "the envelope's evaluation.progress"
        )
        return f"{prefix} supported (axis {extractor.evaluation_axis!r} from {source})"
    if isinstance(extractor, WandbExtractor):
        return (
            f"{prefix} supported (axis {extractor.evaluation_axis!r} located in W&B run history; "
            "n/a when the history lookup finds no position)"
        )
    if isinstance(extractor, MlflowExtractor) and extractor.select in ("min", "max"):
        return f"{prefix} n/a ({best_value_position_reason(extractor.select)})"
    return f"{prefix} supported (position is the step of the selected observation)"


def _environment_contract_line(experiment: Experiment) -> str:
    """Describe the trainer environment contract and which of its values pin a study, from the config alone so every shell prints the same text.

    :param Experiment experiment: Loaded experiment.
    :return str: One line naming the digested inherited names, the ``env`` keys and the pass-through names; a pass-through name also set under ``env`` is flagged as digested.
    """
    execution = experiment.execution
    contract = execution.inherit_env
    configured = set(experiment.env)
    passed_through = set(execution.effective_passthrough_env())
    # A configured value is never inherited and always digested, even under a passthrough name.
    excluded = passed_through - configured
    digested = (
        ", ".join(
            name
            for name in execution.tracked_env_names()
            if name not in passed_through | configured
        )
        or "none"
    )
    if contract == "all":
        inherited = (
            f"inherit_env=all (digested: {digested}; other ambient variables are not compared)"
        )
    else:
        label = f"[{', '.join(contract)}]" if isinstance(contract, list) else contract
        inherited = f"inherit_env={label} (digested: {digested})"
    built_in = sorted(excluded & set(BUILTIN_PASSTHROUGH_ENV))
    listed = sorted(excluded - set(BUILTIN_PASSTHROUGH_ENV))
    if not excluded:
        passthrough = "passthrough_env: none"
    elif not listed:
        passthrough = f"passthrough_env: {', '.join(built_in)} (built in, not digested)"
    else:
        names = ", ".join(listed) + (f" and built-in {', '.join(built_in)}" if built_in else "")
        passthrough = f"passthrough_env: {names} (not digested)"
    shadowed = sorted(passed_through & configured)
    if shadowed:
        passthrough += (
            f" ({', '.join(shadowed)} set under env, so the configured value is digested)"
        )
    parts = [inherited, f"env keys: {', '.join(sorted(configured)) or 'none'}", passthrough]
    return "environment: " + "; ".join(parts)


class _NamedExtractor(_Frozen):
    """A named scalar read from a trial by an extractor, besides the metric."""

    name: str = Field(min_length=1)
    extractor: ObjectiveExtractor = Field(discriminator="type")

    @model_validator(mode="after")
    def _validate_evaluation_axis_unused(self) -> Self:
        """Refuse a non-default ``evaluation_axis``, which only the metric's extractor reads.

        :raises ValueError: The extractor sets ``evaluation_axis``.
        :return Self: Self, unchanged.
        """
        extractor = self.extractor
        if (
            isinstance(extractor, JsonEnvelopeExtractor | WandbExtractor)
            and extractor.evaluation_axis != type(extractor).model_fields["evaluation_axis"].default
        ):
            raise ValueError(
                f"extractor.evaluation_axis={extractor.evaluation_axis!r} applies only to "
                "metric.extractor; remove it."
            )
        return self


class Constraint(_NamedExtractor):
    """A scalar bound that trials must satisfy to be considered feasible."""

    max: ConfigFloat | None = None
    min: ConfigFloat | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> Constraint:
        """Require ordered bounds with at least one set.

        :return Constraint: Self, unchanged.
        """
        check_bounds(self.min, self.max)
        return self


class Observation(_NamedExtractor):
    """A scalar recorded beside the metric that never affects selection or identity."""

    extractor: LocalExtractor = Field(discriminator="type")

    @field_validator("extractor", mode="before")
    @classmethod
    def _refuse_remote_extractor(cls, value: object) -> object:
        """Refuse a W&B or MLflow extractor and name the local alternative.

        :param object value: Raw or already built extractor.
        :raises ValueError: The extractor is a remote kind.
        :return object: The value, unchanged.
        """
        kind = value.get("type") if isinstance(value, Mapping) else getattr(value, "type", None)
        if kind in ("wandb", "mlflow"):
            raise ValueError(
                f"an observation cannot use a {kind} extractor; write the value with "
                "report_objective(..., extra=...) and read it with a local json extractor."
            )
        return value


GpuPolicy = Literal["single_per_trial", "whole_node", "none"]

_RESERVED_PHASE_NAMES = frozenset({"attempts", "generations", "tracking"})


class Phase(_Frozen):
    """One stage in a sequential hyperparameter sweep."""

    name: str
    comment: str | None = Field(
        default=None,
        description=(
            "Free-text note describing the design intent of this phase: why this "
            "search space, why this sampler, what hypothesis is being tested. "
            "Surfaced by `phasesweep validate` and `phasesweep show-winners`. "
            "Excluded from the semantic fingerprint — editing the comment never "
            "invalidates the study."
        ),
    )
    inherits: list[str] = Field(
        default_factory=list,
        description="Phase names whose winners become fixed overrides for this phase.",
    )
    # The override-format validator names the key and the fix; pydantic's own JsonValue check
    # would refuse first with a bare "not a valid JSON value".
    fixed_overrides: dict[str, SkipValidation[JsonValue]] = Field(
        default_factory=dict,
        description="Hard-coded overrides applied to every trial in this phase.",
    )
    search_space: dict[str, SearchParam] = Field(
        default_factory=dict,
        description="Map of override-key -> sampling spec. Supports dotted keys.",
    )
    repeats: Repeats | None = Field(
        default=None,
        description=(
            "Run every configuration once per repeat value (typically seeds) and rank "
            "configurations by a reducer over their complete groups."
        ),
    )
    cost_key: str | None = Field(
        default=None,
        description=(
            "Numeric sampled parameter whose smaller values cost less. With mean repeats, "
            "advise the cheapest configuration within one standard error of the winner's "
            "mean, preferring better objectives for cost ties. Selection and result reads "
            "report this. Excluded from study fingerprints."
        ),
    )
    n_trials: ConfigInt = Field(ge=1)
    n_jobs: ConfigInt = Field(
        default=1,
        ge=1,
        description=(
            "Parallel trials within this phase. When gpu_ids or gpu_devices is "
            "also set, each trial gets exclusive access to one CUDA-visible device."
        ),
    )
    gpu_policy: GpuPolicy = Field(
        default="single_per_trial",
        description=(
            "GPU leasing policy for trial subprocesses. single_per_trial leases "
            "one discovered or configured device per trial. whole_node requires n_jobs=1 "
            "and an explicit CUDA device list on Linux; macOS discovers its MPS device. "
            "none disables phasesweep GPU host locks and CUDA isolation."
        ),
    )
    gpu_ids: list[Annotated[ConfigInt, Field(ge=0)]] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit list of CUDA device indices to partition across parallel trials. "
            "When None, phasesweep auto-detects numeric CUDA_VISIBLE_DEVICES or "
            "nvidia-smi output, including for n_jobs == 1."
        ),
    )
    gpu_devices: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit CUDA_VISIBLE_DEVICES tokens to partition across parallel trials. "
            "Use this for GPU UUIDs or MIG instance IDs; mutually exclusive with gpu_ids."
        ),
    )
    max_consecutive_failures: ConfigInt = Field(
        default=5,
        ge=1,
        description=(
            "Abort the phase after this many consecutive failed/infeasible trials. "
            "Set high if your trainer legitimately fails a lot; low to fail fast on "
            "broken configs."
        ),
    )
    allow_no_gpu_isolation: bool = Field(
        default=False,
        description=(
            "When GPU isolation cannot be established, phasesweep fails by default "
            "for parallel sweeps. Set True for CPU-only or externally isolated runs."
        ),
    )
    sampler: Sampler = Field(default_factory=Sampler)
    timeout_seconds_per_trial: ConfigFloat | None = Field(default=259200.0, gt=0)
    allow_unbounded_trials: bool = Field(
        default=False,
        description=(
            "Set true to allow timeout_seconds_per_trial: null; otherwise it must be finite."
        ),
    )
    timeout_seconds_per_phase: ConfigFloat | None = Field(default=None, gt=0)
    allow_incomplete_on_timeout: bool = Field(
        default=False,
        description=(
            "By default, phase/run wallclock timeouts fail closed before winner "
            "selection if fewer than n_trials finished. Set true to allow a "
            "partial phase winner and persist completion metadata. Reusing a "
            "stored partial result, by a later run or --from-phase, also requires it; "
            "a run at the same n_trials without it continues the phase instead."
        ),
    )
    allow_partial_grid: bool = Field(
        default=False,
        description=(
            "Grid phases must run the full matrix by default. Set true to permit "
            "n_trials smaller than the grid cardinality. Valid only with sampler.type grid."
        ),
    )
    gates: list[Gate] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_is_safe(cls, v: str) -> str:
        """Require a safe phase name that no PhaseSweep record directory uses.

        :param str v: Configured phase name.
        :raises ValueError: The name holds a disallowed character or is reserved.
        :return str: The name, unchanged.
        """
        _validate_safe_name("Phase", v)
        if v.casefold() in _RESERVED_PHASE_NAMES:
            raise ValueError(
                f"phase name {v!r} is reserved for PhaseSweep's records; choose another."
            )
        return v

    @field_validator("gpu_devices")
    @classmethod
    def _gpu_devices_are_tokens(cls, value: list[str] | None) -> list[str] | None:
        """Strip CUDA device tokens and refuse ones ``CUDA_VISIBLE_DEVICES`` cannot carry.

        :param list[str] | None value: Configured device tokens.
        :raises ValueError: A stripped token is empty, holds a comma, or is ``-1``.
        :return list[str] | None: The stripped tokens.
        """
        if value is None:
            return None
        normalized = [token.strip() for token in value]
        bad = [token for token in normalized if not token or "," in token or token == "-1"]
        if bad:
            raise ValueError(
                f"entries {bad} are not CUDA_VISIBLE_DEVICES tokens; use nonempty tokens "
                "without commas or -1."
            )
        return normalized

    @model_validator(mode="after")
    def _validate_gpu_isolation_config(self) -> Phase:
        """Refuse ambiguous GPU isolation settings.

        :raises ValueError: The device lists, ``gpu_policy``, ``n_jobs`` and ``allow_no_gpu_isolation`` contradict each other.
        :return Phase: Self, unchanged.
        """
        if self.gpu_ids is not None and self.gpu_devices is not None:
            raise ValueError("gpu_ids and gpu_devices cannot be combined; keep one.")
        declared = self.gpu_ids if self.gpu_ids is not None else self.gpu_devices
        if self.gpu_policy == "whole_node":
            if self.n_jobs != 1:
                raise ValueError(f"gpu_policy whole_node needs n_jobs 1; got n_jobs={self.n_jobs}.")
            if declared is None and sys.platform != "darwin":
                raise ValueError(
                    "gpu_policy whole_node needs gpu_ids or gpu_devices; list the devices."
                )
            tokens = [str(token) for token in declared or []]
            duplicates = sorted({token for token in tokens if tokens.count(token) > 1})
            if duplicates:
                field = "gpu_ids" if self.gpu_ids is not None else "gpu_devices"
                raise ValueError(
                    f"gpu_policy whole_node needs each device once; {field} repeats {duplicates}."
                )
        if self.gpu_policy == "none":
            if declared is not None:
                raise ValueError(
                    "gpu_policy none cannot be combined with gpu_ids or gpu_devices; remove them."
                )
            if self.n_jobs > 1 and not self.allow_no_gpu_isolation:
                raise ValueError(
                    f"gpu_policy none with n_jobs={self.n_jobs} needs allow_no_gpu_isolation: true."
                )
        return self

    def _override_keys(self) -> Iterator[tuple[str, str]]:
        """Yield each trainer key the phase sets, with the field that sets it.

        :return Iterator[tuple[str, str]]: ``(field, key)`` pairs for ``fixed_overrides``, ``search_space`` and ``repeats.key``.
        """
        yield from (("fixed_overrides", key) for key in self.fixed_overrides)
        yield from (("search_space", key) for key in self.search_space)
        if self.repeats is not None:
            yield "repeats.key", self.repeats.key

    @model_validator(mode="after")
    def _validate_override_keys(self) -> Phase:
        """Require dotted keys, each set by one field, and no searched seed.

        :raises ValueError: A key is malformed, set by two fields, or a searched seed.
        :return Phase: Self, unchanged.
        """
        seen: dict[str, str] = {}
        for field, key in self._override_keys():
            if not _OVERRIDE_KEY.fullmatch(key):
                raise ValueError(
                    f"{field} key {key!r} must be dotted segments of A-Z a-z 0-9 _ and -, "
                    "such as optimizer.lr; rename it."
                )
            if key in seen:
                raise ValueError(f"key {key!r} is in both {seen[key]} and {field}; keep it in one.")
            seen[key] = field
            if field == "search_space" and key.rsplit(".", 1)[-1] in {
                "seed",
                "data_seed",
                "random_state",
            }:
                raise ValueError(
                    f"search_space key {key!r} is a seed, and a searched seed lets noise win; "
                    "fix it in fixed_overrides or trainer_config, or use repeats."
                )
        return self

    @model_validator(mode="after")
    def _validate_cost_key(self) -> Phase:
        """Require mean repeats and a numeric sampled parameter for the cost advisory.

        :raises ValueError: Repeats do not use the mean, or the key names no numeric parameter.
        :return Phase: Self, unchanged.
        """
        if self.cost_key is None:
            return self
        if self.repeats is None or self.repeats.reduce != "mean":
            raise ValueError("cost_key needs repeats with reduce: mean.")
        parameter = self.search_space.get(self.cost_key)
        if parameter is None or (
            isinstance(parameter, CategoricalParam)
            and not all(float_or_none(value) is not None for value in parameter.choices)
        ):
            raise ValueError(
                f"cost_key {self.cost_key!r} must name a numeric search_space parameter "
                "whose smaller values cost less."
            )
        return self

    @model_validator(mode="after")
    def _validate_trial_timeout(self) -> Phase:
        """Require a per-trial timeout unless unbounded trials are allowed.

        :raises ValueError: The timeout is null without ``allow_unbounded_trials``.
        :return Phase: Self, unchanged.
        """
        if self.timeout_seconds_per_trial is None and not self.allow_unbounded_trials:
            raise ValueError(
                "timeout_seconds_per_trial is null, which needs allow_unbounded_trials: true; "
                "set a limit or allow unbounded trials."
            )
        return self


def _is_environment_name(name: str) -> bool:
    """Check that a name is nonempty and holds neither ``=`` nor NUL.

    :param str name: Candidate environment variable name.
    :return bool: Whether a process environment can carry the name.
    """
    return bool(name) and "=" not in name and "\x00" not in name


# Base inherited variables support shell/interpreter startup and temporary files.
BASE_INHERITED_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "LOGNAME", "TZ")

# Built-in pass-through names are inherited when set and never digested.
BUILTIN_PASSTHROUGH_ENV = ("TMPDIR",)


class ExecutionContext(_Frozen):
    """Trainer working directory and environment inheritance."""

    cwd: ConfigPath | None = Field(
        default=None,
        description=(
            "Working directory for every trainer subprocess. A relative path "
            "resolves against the config file's directory (same rule as "
            "workdir), or against the process cwd for an Experiment built in "
            "Python. When set, the RESOLVED path joins the semantic "
            "fingerprint, so the same study can never mix trainers reached "
            "through different working directories. When unset, trainers run "
            "in the invocation cwd (the catalog entry's cwd under MCP) and that "
            "effective resolved directory joins the fingerprint."
        ),
    )
    inherit_env: Literal["all", "none"] | list[str] = Field(
        default="none",
        description=(
            "Which ambient environment variables the trainer inherits. 'none' "
            "(default) passes a minimal documented base (PATH, HOME, LANG, "
            "LC_ALL, TMPDIR, USER, LOGNAME, TZ) and drops everything else, "
            "such as PYTHONPATH, virtualenv settings, cache paths and "
            "credentials. A list inherits the base plus exactly the named "
            "variables. 'all' opts in to the full ambient environment. "
            "Configured `env` values are always applied on top and are always "
            "semantic. In persistent studies, the base variables, the listed "
            "names and `env`, except `passthrough_env` and the built-in "
            "`TMPDIR`, must match the existing trial cohort before another "
            "trial is allocated, so a different `PATH` is refused. Under 'all' "
            "the cohort covers only the base variables, and every other "
            "ambient variable is inherited without being compared. Each trial "
            "records the compared values in plain text, so a credential "
            "belongs in `passthrough_env`, not in a list."
        ),
    )
    passthrough_env: list[str] = Field(
        default_factory=list,
        description=(
            "Ambient variables that may change without changing a persistent "
            "study's semantic environment cohort, such as rotating credentials "
            "and proxies. These names are inherited in addition to a narrowed "
            "`inherit_env` contract, but their values are excluded from the "
            "cohort digest. They add to the built-in `TMPDIR`, a scratch "
            "location that is always inherited when set and never digested, so "
            "a sandboxed and an ordinary shell agree. The effective sorted "
            "names remain part of the config fingerprint."
        ),
    )
    record_env: bool = Field(
        default=False,
        description=(
            "Write the exact environment the trainer process receives, including "
            "per-attempt, GPU and run-binding variables, into each attempt directory "
            "as `environment.json`, with the cohort digest and the inherit_env and "
            "passthrough_env contracts. Off by default "
            "because it holds the whole environment, credentials "
            "among it; the file is created owner-only (0600), unlike the rest "
            "of the trial directory. Regardless of this flag, every trial "
            "records the environment's SHA-256 digest and the compared "
            "name-value pairs in the study ledger, which leave out the "
            "pass-through values."
        ),
    )

    @model_validator(mode="after")
    def _validate_inherit_names(self) -> ExecutionContext:
        """Refuse listed names no environment variable can have, repeats and overlaps.

        :raises ValueError: A name is empty, padded or holds ``=`` or NUL, a list repeats a name, ``inherit_env`` lists a built-in pass-through name, or the lists overlap.
        :return ExecutionContext: Self, unchanged.
        """
        named_contracts = {"passthrough_env": self.passthrough_env}
        if isinstance(self.inherit_env, list):
            named_contracts["inherit_env"] = self.inherit_env
        for label, names in named_contracts.items():
            bad = [name for name in names if name != name.strip() or not _is_environment_name(name)]
            if bad:
                raise ValueError(
                    f"{label} names {bad!r} are not environment variable names, which are "
                    "nonempty and unpadded and hold no '=' or NUL; fix them."
                )
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(f"{label} repeats {repeated!r}; list each name once.")
        if isinstance(self.inherit_env, list):
            built_in = sorted(set(self.inherit_env) & set(BUILTIN_PASSTHROUGH_ENV))
            if built_in:
                raise ValueError(
                    f"inherit_env lists {built_in!r}, which is always inherited when set and "
                    "never digested; remove it."
                )
            overlap = sorted(set(self.inherit_env) & set(self.passthrough_env))
            if overlap:
                raise ValueError(
                    f"inherit_env and passthrough_env both list {overlap!r}; keep each name in one."
                )
        return self

    def resolved_cwd(self) -> Path | None:
        """Resolve the configured trainer directory through home and symlink expansion.

        :return Path | None: Absolute directory, or ``None`` to inherit the invocation directory.
        """
        return None if self.cwd is None else Path(self.cwd).expanduser().resolve()

    def effective_passthrough_env(self) -> tuple[str, ...]:
        """List every pass-through name: the built-in ones plus ``passthrough_env``.

        :return tuple[str, ...]: Sorted unique names inherited when set and never digested.
        """
        return tuple(sorted({*BUILTIN_PASSTHROUGH_ENV, *self.passthrough_env}))

    def inherit_env_contract(self) -> str | list[str]:
        """Return the environment inheritance contract in canonical persisted order.

        :return str | list[str]: ``"all"``, ``"none"``, or the sorted name list.
        """
        return sorted(self.inherit_env) if isinstance(self.inherit_env, list) else self.inherit_env

    def tracked_env_names(self) -> tuple[str, ...]:
        """List the ambient variable names the environment cohort covers.

        :return tuple[str, ...]: The base set plus any listed names; ``inherit_env: all`` adds none.
        """
        if isinstance(self.inherit_env, list):
            return (*BASE_INHERITED_ENV, *self.inherit_env)
        return BASE_INHERITED_ENV

    def inherited_env_names(self) -> tuple[str, ...] | None:
        """List the ambient variable names the ``inherit_env`` contract admits.

        :return tuple[str, ...] | None: The tracked names, or None when ``inherit_env`` is ``all`` and every ambient variable is admitted.
        """
        return None if self.inherit_env == "all" else self.tracked_env_names()


class Experiment(_Frozen):
    """Top-level experiment: trial command, metric, constraints, and ordered phases."""

    experiment: str
    storage: str | None = Field(
        default=None,
        description=(
            "Local Optuna journal storage URL, auto for study.journal inside the "
            "experiment artifact namespace, or null for non-resumable in-memory runs. "
            "Use journal:///path.journal for an explicit, resumable, parallel-safe study; "
            "a relative journal path resolves like workdir."
        ),
    )
    workdir: ConfigPath = Field(
        default="./runs",
        # The default is relative too, so it must be anchored like a written value.
        validate_default=True,
        description=(
            "Where per-trial directories are created. A relative path resolves against "
            "the config file's directory, or against the process cwd for an Experiment "
            "built in Python."
        ),
    )
    trial_command: str = Field(
        description=(
            "Shell command template. Placeholders: {config_path}, {overrides}, {overrides_path}, "
            "{trial_dir}, {trial_id}, {phase}, {run_name}."
        )
    )
    # Values skip pydantic's check for the reason given at Phase.fixed_overrides.
    trainer_config: dict[str, SkipValidation[JsonValue]] = Field(
        default_factory=dict,
        description=(
            "Base trainer configuration embedded in this PhaseSweep YAML. In the default "
            "yaml_file mode, inherited, fixed, and sampled dotted-path overrides are "
            "applied to this mapping and the complete result is written to "
            "{config_path} for every trial."
        ),
    )
    provenance: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Operator-supplied trainer/data/dependency identity included in persistent-study "
            "fingerprints. Values must change whenever trial meaning changes outside this YAML."
        ),
    )
    override_format: OverrideFormat = "yaml_file"
    mlflow: MlflowSettings | None = None
    metric: Metric
    constraints: list[Constraint] = Field(default_factory=list)
    observe: list[Observation] = Field(
        default_factory=list,
        description=(
            "Report-only scalars read from each accepted trial with local extractors. They "
            "are recorded and published, never ranked, never fingerprinted, and never fail a trial."
        ),
    )
    phases: list[Phase] = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    execution: ExecutionContext = Field(
        default_factory=ExecutionContext,
        description=(
            "Explicit trainer execution context: working directory and "
            "environment-inheritance contract."
        ),
    )
    timeout_seconds_per_run: ConfigFloat | None = Field(default=None, gt=0)

    @property
    def resolved_storage(self) -> str | None:
        """Resolve auto storage within this experiment's artifact namespace.

        :return str | None: Absolute auto journal URL, or the explicit storage unchanged.
        """
        if self.storage != "auto":
            return self.storage
        return local_storage_url(
            artifact_root_path(self.workdir, self.experiment) / "study.journal"
        )

    @property
    def persistent(self) -> bool:
        """Report whether trials are recorded in a ledger that outlives the run.

        :return bool: ``True`` when ``storage`` names a journal or is ``auto``.
        """
        return self.storage is not None

    def phase(self, name: str) -> Phase:
        """Look up a configured phase by its unique name.

        :param str name: Phase name.
        :raises StopIteration: No phase has that name.
        :return Phase: The matching configured phase.
        """
        return next(phase for phase in self.phases if phase.name == name)

    def phases_inheriting(self, name: str) -> tuple[str, ...]:
        """Name every phase that inherits ``name``, directly or through another phase.

        :param str name: Phase whose dependents are wanted.
        :return tuple[str, ...]: Dependent phase names in declaration order, without ``name``.
        """
        reached = {name}
        dependents = []
        for candidate in self.phases:
            if candidate.name not in reached and reached.intersection(candidate.inherits):
                reached.add(candidate.name)
                dependents.append(candidate.name)
        return tuple(dependents)

    def phases_from(self, from_phase: str | None) -> Iterator[tuple[int, Phase]]:
        """Yield the phases a run starting at ``from_phase`` reaches, in order.

        :param str | None from_phase: Phase to start at; ``None`` starts at the first.
        :return Iterator[tuple[int, Phase]]: Each reached phase with its declaration index; empty when ``from_phase`` names no phase.
        """
        reached = from_phase is None
        for index, phase in enumerate(self.phases):
            reached = reached or phase.name == from_phase
            if reached:
                yield index, phase

    @field_validator("storage")
    @classmethod
    def _storage_is_local(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Allow only null, auto, and a local journal URL that names a file.

        :param str | None value: Configured Optuna storage locator.
        :param ValidationInfo info: Validation info carrying the config directory, if any.
        :raises ValueError: The locator is another URL, carries a query or fragment, names no file, or anchors under a config directory holding ``?`` or ``#``.
        :return str | None: The locator, with a relative journal path anchored to the config file's directory as a four-slash URL.
        """
        if value is None or value == "auto":
            return value
        if value.split(":", 1)[0] != "journal":
            raise ValueError(
                "storage must be null, auto, or a journal:/// URL with the lowercase "
                f"scheme journal; got {value!r}."
            )
        if "?" in value or "#" in value:
            raise ValueError(
                f"storage journal URLs cannot carry a query or fragment; got {value!r}. Remove it."
            )
        raw_path = file_url_path(value)
        if raw_path == "":
            raise ValueError(
                f"storage journal URL names no file; got {value!r}. Write "
                "`storage: journal:///path/to/study.journal`."
            )
        anchored_path = anchor_relative_path(raw_path, info)
        if anchored_path != raw_path:
            value = f"journal:///{anchored_path}"
            if "?" in value or "#" in value:
                raise ValueError(
                    "storage journal path is relative to a config directory containing ? or #, "
                    f"which a journal URL cannot carry; got {anchored_path!r}. Use "
                    "`storage: auto`."
                )
        journal_file_path(value)
        return value

    @field_validator("env")
    @classmethod
    def _env_is_launchable(cls, value: dict[str, str]) -> dict[str, str]:
        """Refuse entries a process environment cannot carry and names PhaseSweep sets.

        :param dict[str, str] value: Configured trainer environment.
        :raises ValueError: A name is empty or holds ``=`` or NUL, a value holds NUL, or a name is set per attempt.
        :return dict[str, str]: The mapping, unchanged.
        """
        bad_names = [name for name in value if not _is_environment_name(name)]
        if bad_names:
            raise ValueError(
                f"names {bad_names!r} are not environment variable names, which are nonempty "
                "and hold no '=' or NUL; fix them."
            )
        bad_values = [name for name, text in value.items() if "\x00" in text]
        if bad_values:
            raise ValueError(
                f"values of {bad_values!r} contain NUL, which a process environment cannot "
                "carry; remove it."
            )
        reserved = [name for name in value if name in TRIAL_BOUND_ENV]
        if reserved:
            raise ValueError(
                f"sets {reserved!r}, which PhaseSweep sets for every attempt; remove them."
            )
        return value

    @field_validator("experiment")
    @classmethod
    def _experiment_name_is_safe(cls, v: str) -> str:
        """Require an experiment name matching ``[A-Za-z0-9_-]+``.

        :param str v: Configured experiment name.
        :return str: The name, unchanged.
        """
        return _validate_safe_name("Experiment", v)

    @model_validator(mode="after")
    def _validate_persistent_provenance(self) -> Experiment:
        """Require nonblank provenance, and some provenance for persistent storage.

        :raises ValueError: An entry is blank, or persistent storage has no provenance.
        :return Experiment: Self, unchanged.
        """
        invalid = [
            key for key, value in self.provenance.items() if not key.strip() or not value.strip()
        ]
        if invalid:
            raise ValueError(
                f"provenance entries {invalid} have a blank key or value; fill them in or "
                "remove them."
            )
        if self.persistent and not self.provenance:
            raise ValueError(
                f"Persistent storage (storage: {self.storage}) requires a nonempty `provenance` "
                "mapping, such as {data_revision: DATA_REVISION, dependencies: "
                "DEPENDENCY_REVISION}."
            )
        return self

    @model_validator(mode="after")
    def _validate_override_wire(self) -> Experiment:
        """Require every value the trainer receives to have a form under ``override_format``.

        :raises ValueError: A trainer_config value, fixed override or choice has no such form, or two choices of one key render alike.
        :return Experiment: Self, unchanged.
        """
        fmt = self.override_format
        if fmt == "yaml_file" or fmt == "json_file":
            # A yaml_file base is checked as composed per phase, so an override may replace a bad leaf.
            if fmt == "json_file":
                _validate_file_config_value(self.trainer_config, position="trainer_config")
            for phase in self.phases:
                for key, value in phase.fixed_overrides.items():
                    _validate_file_config_value(
                        value, position=f"phases[{phase.name}].fixed_overrides.{key}"
                    )
            return self

        def render_value(path: str, value: object) -> str:
            try:
                return _render_override_value(value, fmt)
            except _OverrideValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc

        try:
            flat = flatten_trainer_config(self.trainer_config)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"trainer_config cannot be flattened for {fmt}: {exc}") from exc
        for key, value in flat.items():
            render_value(f"trainer_config.{key}", value)
        for phase in self.phases:
            prefix = f"phases[{phase.name}]"
            for key, value in phase.fixed_overrides.items():
                render_value(f"{prefix}.fixed_overrides.{key}", value)
            for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
                if not isinstance(param, CategoricalParam):
                    continue
                field = (
                    "repeats.values"
                    if phase.repeats is not None and key == phase.repeats.key
                    else f"search_space.{key}.choices"
                )
                rendered: dict[str, str] = {}
                for index, choice in enumerate(param.choices):
                    path = f"{prefix}.{field}[{index}]"
                    wire = render_value(path, choice)
                    if (earlier := rendered.setdefault(wire, path)) != path:
                        raise ValueError(
                            f"{earlier} and {path} both render as {wire!r} under override_format {fmt}; "
                            "use choices that render differently."
                        )
        return self

    @model_validator(mode="after")
    def _validate_mlflow_published_keys(self) -> Experiment:
        """Require the names and keys PhaseSweep publishes to MLflow to be valid MLflow keys.

        :raises ValueError: A constraint, observation or override key makes an invalid key.
        :return Experiment: Self, unchanged.
        """
        if self.mlflow is None:
            return self
        published = [
            *(("constraint", "phasesweep.constraint.", item.name) for item in self.constraints),
            *(("observation", "phasesweep.observed.", item.name) for item in self.observe),
            *(
                (f"phases[{phase.name}].{field}", "phasesweep.override.", key)
                for phase in self.phases
                for field, key in phase._override_keys()
            ),
        ]
        for source, prefix, name in published:
            key = prefix + name
            if not re.fullmatch(r"[/\w.\- :]*", key):
                rule = "characters outside alphanumerics, underscores, periods, dashes, slashes, colons and spaces"
            elif len(key) > 250:
                rule = f"length {len(key)}, exceeding the 250-character limit"
            elif posixpath.normpath(key) != key:
                rule = "path form that is not a normalized relative path"
            else:
                continue
            raise ValueError(
                f"{source} {name!r} produces MLflow key {key!r} with {rule}; rename it."
            )
        return self

    @model_validator(mode="after")
    def _validate_phase_graph(self) -> Experiment:
        """Check phase names, inheritance, samplers, trainer input and remote readers.

        :raises ValueError: A phase cannot run as configured.
        :return Experiment: Self, unchanged.
        """
        fmt = self.override_format
        fields = _trial_command_fields(self.trial_command, fmt)
        own = _INPUT_PLACEHOLDER[fmt]
        seen: dict[str, str] = {}
        origins_by_phase: dict[str, dict[str, str]] = {}
        for index, phase in enumerate(self.phases):
            name = phase.name
            if (earlier := seen.get(name.casefold())) is not None:
                raise ValueError(
                    f"phases {earlier!r} and {name!r} have the same name ignoring case; rename one."
                )
            unknown = [parent for parent in phase.inherits if parent not in origins_by_phase]
            if unknown:
                raise ValueError(
                    f"phases[{name}].inherits names {unknown[0]!r}, which is not an earlier "
                    "phase; list only phases declared before this one."
                )
            exported = _export_origins(phase, origins_by_phase)
            _validate_sampler_search_space(phase, persistent=self.persistent)

            overrides: JsonObject = {key: "<inherited>" for key in exported}
            overrides.update(phase.fixed_overrides)
            overrides.update(
                _placeholder_values_for(sampler_search_space(phase.search_space, phase.repeats))
            )
            try:
                render_command(
                    self.trial_command,
                    overrides,
                    fmt,
                    trial_dir=Path("__phasesweep_validate_trial_dir__"),
                    trial_id=0,
                    phase=name,
                    run_name=f"{self.experiment}-{name}-validate",
                    trainer_config=self.trainer_config,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"phases[{name}]: the trainer input cannot be built: {exc}"
                ) from exc
            has_input = bool(overrides) or bool(self.trainer_config) or fmt == "yaml_file"
            if own not in fields and has_input:
                raise ValueError(
                    f"phases[{name}] passes a trainer input, but trial_command lacks {{{own}}}, "
                    f"which carries it under override_format {fmt}; add it."
                )

            from phasesweep.evidence.mlflow import compile_query

            compile_query(self, phase.gates)
            query = _wandb_query(self, phase.gates, gate_location=f"phases[{index}].gates")
            if query is not None:
                compose_wandb_environment(query, self.env, self.env)

            origins_by_phase[name] = exported
            seen[name.casefold()] = name

        names = [
            self.metric.name,
            *(c.name for c in self.constraints),
            *(o.name for o in self.observe),
        ]
        if len(set(names)) != len(names):
            raise ValueError("Metric, constraint and observe names must all be distinct.")
        return self


def _trial_command_fields(command: str, fmt: OverrideFormat) -> set[str]:
    """Return the placeholders a trial_command uses, refusing any it cannot render.

    :param str command: The ``trial_command`` template.
    :param OverrideFormat fmt: The experiment's ``override_format``.
    :raises ValueError: The template has unbalanced braces, a format spec or conversion, an unknown placeholder, or another format's input placeholder.
    :return set[str]: Placeholder names the template references.
    """
    try:
        parsed = list(string.Formatter().parse(command))
    except ValueError as exc:
        raise ValueError(
            f"trial_command has unbalanced braces ({exc}); write {{{{ and }}}} for a literal brace."
        ) from exc
    fields = {name for _, name, _, _ in parsed if name is not None}
    formatted = [
        "{" + name + (f"!{conversion}" if conversion else "") + (f":{spec}" if spec else "") + "}"
        for _, name, spec, conversion in parsed
        if name is not None and (spec or conversion)
    ]
    if formatted:
        raise ValueError(
            "trial_command placeholders take no format spec or conversion; found "
            f"{', '.join(formatted)}. Format values in the shell instead."
        )
    unknown = sorted(fields - set(_PLACEHOLDERS))
    if unknown:
        raise ValueError(
            f"trial_command uses unknown placeholder(s) {', '.join('{' + f + '}' for f in unknown)}; "
            f"the placeholders are {', '.join('{' + p + '}' for p in _PLACEHOLDERS)}, and "
            "{{ and }} write literal braces."
        )
    own = _INPUT_PLACEHOLDER[fmt]
    foreign = sorted(fields & set(_INPUT_PLACEHOLDER.values()) - {own})
    if foreign:
        raise ValueError(
            f"trial_command uses {{{foreign[0]}}}, which override_format {fmt} does not fill; "
            f"use {{{own}}}."
        )
    return fields


def _export_origins(
    phase: Phase, origins_by_phase: Mapping[str, Mapping[str, str]]
) -> dict[str, str]:
    """Check how a phase combines its parents' keys with its own, and return what it exports (a re-exported key keeps its origin, so a diamond is valid).

    :param Phase phase: Phase being checked.
    :param Mapping[str, Mapping[str, str]] origins_by_phase: Exported origins of each earlier phase.
    :raises ValueError: Parents export one key with different origins the phase does not fix, the phase searches a key a parent sampled, or two keys are dotted prefixes.
    :return dict[str, str]: Origin (``<phase>:fixed`` or ``<phase>:sampled``) of each key the phase exports; the repeat key is never exported.
    """
    inherited: dict[str, set[str]] = {}
    for parent in phase.inherits:
        for key, origin in origins_by_phase[parent].items():
            inherited.setdefault(key, set()).add(origin)
    repeat_key = None if phase.repeats is None else phase.repeats.key
    kept = {
        key: origins
        for key, origins in inherited.items()
        if key not in phase.fixed_overrides and key != repeat_key
    }
    unresolved = sorted((key, sorted(origins)) for key, origins in kept.items() if len(origins) > 1)
    if unresolved:
        details = ", ".join(f"{key!r} from {origins}" for key, origins in unresolved)
        raise ValueError(
            f"phases[{phase.name}] inherits {details} with different origins; fix the key in "
            "fixed_overrides or drop one inherit."
        )
    resampled = {
        key: sorted(o.rpartition(":")[0] for o in inherited[key] if o.endswith(":sampled"))
        for key in phase.search_space
        if key in inherited
    }
    if details := ", ".join(
        f"{key} from {', '.join(map(repr, parents))}"
        for key, parents in sorted(resampled.items())
        if parents
    ):
        raise ValueError(
            f"phases[{phase.name}].search_space re-samples {details}, which an inherited phase "
            "already sampled; remove the key from search_space or drop the inherit."
        )
    exported = {key: next(iter(origins)) for key, origins in kept.items()}
    exported.update({key: f"{phase.name}:fixed" for key in phase.fixed_overrides})
    exported.update({key: f"{phase.name}:sampled" for key in phase.search_space})
    collisions = _find_prefix_collisions(set(exported) | ({repeat_key} if repeat_key else set()))
    if collisions:
        owner = {key: origin.rpartition(":")[0] for key, origin in exported.items()}
        pairs = ", ".join(
            f"{a!r} (set in {owner.get(a, phase.name)}) ⊏ {b!r} (set in {owner.get(b, phase.name)})"
            for a, b in collisions
        )
        raise ValueError(
            f"phases[{phase.name}] carries keys that are dotted prefixes of each other: {pairs}; "
            "rename one of each pair."
        )
    return exported


def _wandb_query(
    experiment: Experiment, gates: list[Gate], *, gate_location: str = "gates"
) -> WandbQuery | None:
    """Compile a phase's W&B readers and gates into one target and one capture.

    :param Experiment experiment: Primary objective and scalar constraints.
    :param list[Gate] gates: Current phase's gates.
    :param str gate_location: Configuration path of the gates, for conflict errors.
    :raises ValueError: The readers disagree on target, polling or a key's merge_attempts.
    :return WandbQuery | None: The agreed query, or None without a W&B reader.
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
        for field in ("base_url", "entity", "project", "poll_seconds", "timeout_seconds"):
            if getattr(source, field) != getattr(first, field):
                raise ValueError(
                    f"{location}.{field} conflicts with {first_location}.{field}; W&B consumers must share one target and polling policy."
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
        first,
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
