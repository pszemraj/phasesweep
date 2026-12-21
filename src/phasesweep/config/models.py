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
    ValidationInfo,
    field_validator,
    model_validator,
)

from phasesweep.config.common import (
    ConfigFloat,
    ConfigInt,
    ConfigPath,
    TrainerValues,
    _find_prefix_collisions,
    _Frozen,
    _validate_safe_name,
    anchor_relative_path,
    check_bounds,
)
from phasesweep.config.composition import (
    inherited_baselines,
    local_keys,
    override_keys,
    parent_layer,
    trainer_default_keys,
    trial_overrides,
    winner_overrides,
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
    sampler_search_space,
    sampler_warnings,
    search_space_warnings,
    space_contains,
)
from phasesweep.evidence.models import (
    POSITIONED_EXTRACTOR_KINDS,
    REMOTE_EXTRACTOR_KINDS,
    Gate,
    JsonEnvelopeExtractor,
    LocalExtractor,
    MlflowExtractor,
    ObjectiveExtractor,
    WandbExtractor,
    best_value_position_reason,
    compile_wandb_query,
    compose_wandb_environment,
    no_position_reason,
)
from phasesweep.runtime.commands import (
    TRAINER_INPUTS,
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
from phasesweep.runtime.json import JsonObject, number_or_none
from phasesweep.runtime.terminal import Fact, ReportFields, param_text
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
    """Describe an extractor as its kind and its set fields.

    :param _Frozen extractor: A configured metric or observation extractor.
    :return tuple[str, ...]: The kind, then whole ``key value`` fields in declaration order; a string is quoted when empty or holding whitespace or a double quote, and escaped when it spans lines.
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
        shown.append(f"{key} {text}")
    if not shown:
        return (str(kind),)
    return (f"{kind}:", *(f"{field}," for field in shown[:-1]), shown[-1])


def experiment_facts(experiment: Experiment) -> list[Fact]:
    """List the experiment-wide facts that ``validate`` and ``run --dry-run`` print.

    :param Experiment experiment: Loaded experiment.
    :return list[Fact]: The objective, its reading and evaluation-point check, the observations, the trainer environment and working directory, and the artifact root, in print order.
    """
    metric = experiment.metric
    bounds = metric.model_dump(mode="json", include={"min", "max"}, exclude_none=True)
    cwd = experiment.execution.cwd
    return [
        Fact(
            "objective",
            ", ".join([metric.name, metric.goal, *(f"{k} {v}" for k, v in bounds.items())]),
        ),
        Fact("", ReportFields(("read by", *_extractor_fields(metric.extractor)))),
        Fact("", _evaluation_point_line(metric)),
        *(
            Fact(
                "",
                ReportFields(
                    (f"observe {item.name} (report-only):", *_extractor_fields(item.extractor))
                ),
            )
            for item in experiment.observe
        ),
        *_environment_facts(experiment),
        *(
            [
                Fact(
                    "trainer cwd",
                    "follows the directory phasesweep runs from (the catalog cwd under MCP) "
                    "and is part of the study identity; set execution.cwd to pin it",
                )
            ]
            if cwd is None
            else [
                Fact("trainer cwd", str(experiment.execution.resolved_cwd()), is_path=True),
                Fact("", "execution.cwd; part of the study identity"),
            ]
        ),
        Fact(
            "artifact root",
            str(artifact_root_path(experiment.workdir, experiment.experiment)),
            is_path=True,
        ),
    ]


#: The runtime placeholders a ``trainer_config`` string expands; no other override value does.
_TRAINER_CONFIG_PLACEHOLDERS = tuple(trial_substitutions(Path(), 0, "", ""))

_ConfiguredValue = tuple[str, str, str, object]


def _flat_trainer_config(experiment: Experiment) -> JsonObject:
    """Flatten ``trainer_config`` to dotted keys for the warnings, or return nothing.

    :param Experiment experiment: Loaded experiment.
    :return JsonObject: Dotted key to leaf value; empty when the config cannot flatten.
    """
    try:
        return flatten_trainer_config(experiment.trainer_config)
    except (TypeError, ValueError):
        # A file format may nest a mapping beside a literal dotted key; only a command-line
        # format refuses that, in validation.
        return {}


def _configured_values(experiment: Experiment) -> Iterator[_ConfiguredValue]:
    """Yield every value the trainer receives as written, with where it was configured.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[_ConfiguredValue]: ``(kind, where, key, value)`` for each flattened ``trainer_config`` value, each ``fixed_overrides`` value and each categorical choice, repeat axis included; ``kind`` is ``trainer_config``, ``fixed_overrides`` or ``choice``, and ``where`` names the phase for the last two.
    """
    for key, value in _flat_trainer_config(experiment).items():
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


def _inherited_layers(experiment: Experiment) -> Iterator[tuple[Phase, JsonObject]]:
    """Walk the phases in order with the values each inherits from its parents.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[tuple[Phase, JsonObject]]: Each phase and its parent layer.
    """
    # Each phase's fixed exports; a sampled export has no value before a run, and validation
    # refuses a later phase that searches it.
    exports: dict[str, JsonObject] = {}
    for phase in experiment.phases:
        layer = parent_layer(phase, exports)
        yield phase, layer
        exports[phase.name] = {
            key: value
            for key, value in winner_overrides(phase, layer, phase.fixed_overrides, {}).items()
            if key not in phase.search_space
        }


def _unrecognized_cell_warnings(experiment: Experiment) -> Iterator[str]:
    """Warn per grid phase about searched keys no config layer sets, which keep a child from recognizing the cell its parent measured.

    A child takes its parent's measurement of a drawn cell only where every searched key has a value to compare; a key left to the trainer's own default has none. Only a grid is named: it draws every cell, so one at the trainer's default is certain to train again, while a random draw lands there by chance and the sentence would mostly be noise.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[str]: One sentence per inheriting grid phase naming every such key.
    """
    for phase, layer in _inherited_layers(experiment):
        if phase.sampler.type != "grid":
            continue
        if unset := trainer_default_keys(experiment, phase, layer):
            one = len(unset) == 1
            keys = unset[0] if one else f"{', '.join(unset[:-1])} and {unset[-1]}"
            yield (
                f"Phase {phase.name!r}: search_space {keys} {'has' if one else 'have'} no value "
                "in trainer_config or an inherited phase, so a grid cell at the trainer's "
                f"{'default' if one else 'defaults'} trains again what its parent measured; set "
                f"{keys} in trainer_config."
            )


def _baseline_warnings(experiment: Experiment) -> Iterator[str]:
    """Warn per phase about searched keys whose space excludes a stable value its inherited phases ran at.

    A parent's repeat key took several values even if its winner exports none of them.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[str]: One sentence per phase naming every such key.
    """
    for phase, layer in _inherited_layers(experiment):
        repeated = {
            repeats.key
            for parent in phase.inherits
            if (repeats := experiment.phase(parent).repeats) is not None
        }
        missed = {
            key: value
            for key, value in inherited_baselines(experiment, phase, layer).items()
            if key not in repeated and not space_contains(phase.search_space[key], value)
        }
        if missed:
            keys = " and ".join(
                f"{key} does not contain {param_text(value)}" for key, value in missed.items()
            )
            fact, remedy = (
                ("the value", "widen the space or add that value")
                if len(missed) == 1
                else ("the values", "widen each space or add those values")
            )
            yield (
                f"Phase {phase.name!r}: search_space {keys}, {fact} its inherited phases ran at; "
                f"{remedy}."
            )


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
        if bounded and phase.sampler.type == "cmaes" and phase_draws(phase)
    )
    warnings.extend(_baseline_warnings(experiment))
    warnings.extend(_unrecognized_cell_warnings(experiment))
    listed = experiment.execution.inherit_env
    credentials = sorted(
        name for name in (listed if isinstance(listed, list) else []) if looks_like_credential(name)
    )
    if credentials:
        warnings.append(
            f"execution.inherit_env lists names that look like credentials: {', '.join(credentials)}. "
            "Each trial records their values in plain text in the study ledger; move them to "
            "execution.passthrough_env."
        )
    return warnings


def plan_warnings(experiment: Experiment) -> list[str]:
    """List every config warning ``validate``, ``run --dry-run`` and a run's start print, each once.

    :param Experiment experiment: Loaded experiment.
    :return list[str]: The experiment-wide warnings, then each phase's sampler and search-space warnings.
    """
    return [
        *experiment_warnings(experiment),
        *(
            warning
            for phase in experiment.phases
            for warning in (*sampler_warnings(phase), *search_space_warnings(phase))
        ),
    ]


def phase_notes(phase: Phase) -> list[str]:
    """List what the phase's table row does not say about how it draws trials.

    :param Phase phase: Phase to describe.
    :return list[str]: That the phase is a fixed configuration, its repeat axis, and the order a grid runs in.
    """
    repeats = phase.repeats
    notes = [] if phase_draws(phase) else ["fixed configuration, no sampler draws"]
    if repeats is not None:
        notes.append(f"repeats: {repeats.key}×{len(repeats.values)} ({repeats.reduce})")
    if phase.sampler.type == "grid" and phase_draws(phase):
        # An unset seed shuffles as seed 0 does (engine/grid_order.py), so the order is fixed.
        shuffler = (
            "sampler.seed" if phase.sampler.seed is not None else "seed 0 (sampler.seed unset)"
        )
        notes.append(
            f"grid order: configurations are shuffled by {shuffler}, not listed choice order."
            + (" Repeat values stay consecutive in their listed order." if repeats else "")
        )
    return notes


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


def _environment_facts(experiment: Experiment) -> list[Fact]:
    """Describe the trainer environment contract and which of its values pin a study, from the config alone so every shell prints the same text.

    :param Experiment experiment: Loaded experiment.
    :return list[Fact]: Inherited and digested names, untracked base names, ``env`` keys and pass-through names.
    """
    execution = experiment.execution
    contract = execution.inherit_env
    configured = set(experiment.env)
    passed_through = set(execution.effective_passthrough_env())
    named = execution.tracked_env_names()
    if contract == "all":
        inherited = "inherit_env: all (every ambient variable inherited, none digested)"
    else:
        label = f"[{', '.join(contract)}]" if isinstance(contract, list) else contract
        digested = ", ".join(name for name in named if name not in configured) or "none"
        inherited = f"inherit_env: {label} (digested: {digested})"
    facts = [Fact("environment", inherited)]
    base = [
        name for name in BASE_INHERITED_ENV if name not in {*named, *configured, *passed_through}
    ]
    if contract != "all" and base:
        facts.append(Fact("", f"base: {', '.join(base)} (inherited when set, not digested)"))
    facts.append(Fact("", f"env keys: {', '.join(sorted(configured)) or 'none'}"))
    built_in = ", ".join(BUILTIN_PASSTHROUGH_ENV)
    listed = sorted(passed_through.difference(BUILTIN_PASSTHROUGH_ENV))
    if listed:
        passthrough = f"passthrough_env: {', '.join(listed)} and built-in {built_in} (not digested)"
    else:
        passthrough = f"passthrough_env: {built_in} (built in, not digested)"
    return [*facts, Fact("", passthrough)]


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
        if isinstance(kind, str) and kind in REMOTE_EXTRACTOR_KINDS:
            raise ValueError(
                f"an observation cannot use a {kind} extractor; write the value with "
                "report_objective(..., extra=...) and read it with a local json extractor."
            )
        return value


GpuPolicy = Literal["single_per_trial", "whole_node", "none"]

_RESERVED_PHASE_NAMES = frozenset({"attempts", "generations", "tracking"})
#: The lock beside a journal is ``.phasesweep-<experiment>-<22 hex>.lock``, which must fit 255 bytes.
_EXPERIMENT_NAME_MAX = 215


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
    fixed_overrides: TrainerValues = Field(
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
            "Parallel trials within this phase. When gpu_ids is also set, each trial "
            "gets exclusive access to one CUDA-visible device."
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
            "Explicit list of nvidia-smi GPU indices to partition across parallel trials. "
            "When None, phasesweep auto-detects CUDA_VISIBLE_DEVICES indices or "
            "nvidia-smi output, including for n_jobs == 1."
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

    @model_validator(mode="after")
    def _validate_gpu_isolation_config(self) -> Phase:
        """Refuse ambiguous GPU isolation settings.

        Distinct indices are distinct GPUs, so refusing a repeat keeps a whole-node world size true.

        :raises ValueError: ``gpu_ids``, ``gpu_policy``, ``n_jobs`` and ``allow_no_gpu_isolation`` contradict each other.
        :return Phase: Self, unchanged.
        """
        if self.gpu_policy == "whole_node":
            if self.n_jobs != 1:
                raise ValueError(f"gpu_policy whole_node needs n_jobs 1; got n_jobs={self.n_jobs}.")
            if self.gpu_ids is None and sys.platform != "darwin":
                raise ValueError("gpu_policy whole_node needs gpu_ids; list the devices.")
            indices = self.gpu_ids or []
            duplicates = sorted({index for index in indices if indices.count(index) > 1})
            if duplicates:
                raise ValueError(
                    f"gpu_policy whole_node needs each device once; gpu_ids repeats {duplicates}."
                )
        if self.gpu_policy == "none":
            if self.gpu_ids is not None:
                raise ValueError("gpu_policy none cannot be combined with gpu_ids; remove it.")
            if self.n_jobs > 1 and not self.allow_no_gpu_isolation:
                raise ValueError(
                    f"gpu_policy none with n_jobs={self.n_jobs} needs allow_no_gpu_isolation: true."
                )
        return self

    @model_validator(mode="after")
    def _validate_override_keys(self) -> Phase:
        """Require dotted keys, each set by one field, and no searched seed.

        :raises ValueError: A key is malformed, set by two fields, or a searched seed.
        :return Phase: Self, unchanged.
        """
        seen: dict[str, str] = {}
        for field, key in override_keys(self):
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
            and not all(number_or_none(value) is not None for value in parameter.choices)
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


_CREDENTIAL_NAME = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)


def looks_like_credential(name: str) -> bool:
    """Say whether an environment variable's name suggests its value is a secret.

    The test is broad (``TOKENIZERS_PARALLELISM`` matches), so it only steers advice and hides
    values in text; it never refuses a config.

    :param str name: Environment variable name.
    :return bool: Whether the name holds TOKEN, KEY, SECRET, PASSWORD or CREDENTIAL.
    """
    return _CREDENTIAL_NAME.search(name) is not None


# Base inherited variables support shell/interpreter startup and temporary files. The trainer
# receives them when set, but a study compares only what the config names, so they are not
# recorded unless ``inherit_env`` lists them.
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
            "Python. The trainer directory joins the semantic fingerprint "
            "relative to the directory holding workdir (the config file's "
            "directory for the default ./runs) when it lies under it, so "
            "moving or renaming the project, or moving the workdir alone, "
            "continues the study, and as an "
            "absolute path otherwise, so a study never mixes trainers started "
            "in different directories. When unset, trainers run in the "
            "invocation cwd (the catalog entry's cwd under MCP), which joins the "
            "fingerprint by the same rule; a read such as `status` judges drift "
            "against the directory a generation recorded, wherever the read runs."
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
            "semantic. A persistent study compares only what the config names: "
            "the listed names and `env`, except `passthrough_env`, must match "
            "the existing trial cohort before another trial is allocated, and "
            "listing or unlisting a name whose variable is set counts as a "
            "change. The base variables and, under 'all', every ambient "
            "variable are inherited without being recorded or compared, so "
            "another shell continues the study; list a base name such as `PATH` "
            "to compare it. Only whether the contract is 'all' joins the config "
            "fingerprint, so 'none' and [] are the same study. Each trial "
            "records the compared values in plain text, so a credential belongs "
            "in `passthrough_env`, not in a list."
        ),
    )
    passthrough_env: list[str] = Field(
        default_factory=list,
        description=(
            "Ambient variables that may change without changing a persistent "
            "study's semantic environment cohort, such as rotating credentials "
            "and proxies. These names are inherited in addition to a narrowed "
            "`inherit_env` contract, and their values are left out of the "
            "cohort comparison, in the trials already recorded as in the current "
            "run, so adding a name, or moving one here from `inherit_env`, "
            "continues a study. They add to the built-in `TMPDIR`, a scratch "
            "location that is always inherited when set and that `inherit_env` "
            "cannot list, so a sandboxed and an ordinary shell agree. The names "
            "are not part of the config fingerprint."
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
            "records the SHA-256 digest of the compared name-value pairs, and "
            "the pairs themselves, in the study ledger; they hold only what the "
            "config names and leave out the pass-through values."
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
        """List the ambient variable names the environment cohort covers: only those the config names, so a different shell continues a study unless the config asked otherwise.

        :return tuple[str, ...]: The ``inherit_env`` list's names; none for ``none`` or ``all``.
        """
        return tuple(self.inherit_env) if isinstance(self.inherit_env, list) else ()

    def inherited_env_names(self) -> tuple[str, ...] | None:
        """List the ambient variable names the ``inherit_env`` contract admits.

        :return tuple[str, ...] | None: The base set plus any listed names not already in it, or None when ``inherit_env`` is ``all`` and every ambient variable is admitted.
        """
        if self.inherit_env == "all":
            return None
        return tuple(dict.fromkeys((*BASE_INHERITED_ENV, *self.tracked_env_names())))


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
    trainer_config: TrainerValues = Field(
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
            "Optional operator-supplied identities of inputs outside this YAML and the trainer's "
            "git work tree, such as a dataset revision, included in study fingerprints. Change "
            "a value whenever its input changes."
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
    allow_concurrent_sweeps: bool = Field(
        default=False,
        description=(
            "By default, a run refuses to start while another sweep runs on this machine, "
            "because two sweeps compete for the same GPUs and memory. Set true to start "
            "beside them. Only the starting sweep's "
            "setting counts, and it is outside the study fingerprint."
        ),
    )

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
        """Require an experiment name matching ``[A-Za-z0-9_-]+`` that its lock file names can hold.

        :param str v: Configured experiment name.
        :raises ValueError: The name is unsafe or longer than ``_EXPERIMENT_NAME_MAX``.
        :return str: The name, unchanged.
        """
        if len(_validate_safe_name("Experiment", v)) > _EXPERIMENT_NAME_MAX:
            raise ValueError(
                f"Experiment name is {len(v)} characters; use at most {_EXPERIMENT_NAME_MAX}, "
                "the longest whose lock file name fits a 255-byte filename."
            )
        return v

    @model_validator(mode="after")
    def _validate_provenance(self) -> Experiment:
        """Require every provenance key and value to be nonblank.

        :raises ValueError: An entry is blank.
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
            """Render a trainer value, naming its config path in a refusal.

            :param str path: Configuration key or choice position to identify in an error.
            :param object value: Trainer value to render under the configured override format.
            :raises ValueError: The value has no representation in that format.
            :return str: Rendered value passed to the trainer.
            """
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
                for field, key in override_keys(phase)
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
        own = TRAINER_INPUTS[fmt].placeholder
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

            overrides = trial_overrides(
                phase,
                dict.fromkeys(exported, "<inherited>"),
                _placeholder_values_for(sampler_search_space(phase.search_space, phase.repeats)),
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
            query = compile_wandb_query(self, phase.gates, gate_location=f"phases[{index}].gates")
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
    own = TRAINER_INPUTS[fmt].placeholder
    foreign = sorted(fields & {spec.placeholder for spec in TRAINER_INPUTS.values()} - {own})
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
    # Only a fixed or repeat value settles parents that disagree; a searched key cannot.
    settled = local_keys(phase) - phase.search_space.keys()
    unresolved = sorted(
        (key, sorted(origins))
        for key, origins in inherited.items()
        if len(origins) > 1 and key not in settled
    )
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
    exported = winner_overrides(
        phase,
        parent_layer(phase, origins_by_phase),
        dict.fromkeys(phase.fixed_overrides, f"{phase.name}:fixed"),
        dict.fromkeys(phase.search_space, f"{phase.name}:sampled"),
    )
    collisions = _find_prefix_collisions(set(exported) | local_keys(phase))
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
