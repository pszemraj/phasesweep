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
    trial_overrides,
    winner_overrides,
)
from phasesweep.config.search import (
    CategoricalParam,
    Repeats,
    Sampler,
    SearchParam,
    _placeholder_values_for,
    _validate_sampler_search_space,
    draws_whole_space,
    exponent_spelling,
    phase_draws,
    respelled_number,
    sampler_search_space,
    space_draws,
)
from phasesweep.evidence.models import (
    REMOTE_EXTRACTOR_KINDS,
    Gate,
    JsonEnvelopeExtractor,
    LocalExtractor,
    MlflowExtractor,
    ObjectiveExtractor,
    WandbExtractor,
    compile_wandb_query,
    compose_wandb_environment,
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
from phasesweep.runtime.json import JsonObject, JsonValue, number_or_none
from phasesweep.runtime.terminal import Fact, ReportFields, and_list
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
            raise ValueError("name 'goal' is reserved for the winner's direction.")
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
    cwd = experiment.execution.resolved_cwd()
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
        Fact("trainer cwd", "the directory phasesweep runs from; compared with the study")
        if cwd is None
        else Fact("trainer cwd", str(cwd), is_path=True),
        Fact(
            "artifact root",
            str(artifact_root_path(experiment.workdir, experiment.experiment)),
            is_path=True,
        ),
    ]


#: The runtime placeholders a ``trainer_config`` string expands; no other override value does.
_TRAINER_CONFIG_PLACEHOLDERS = tuple(trial_substitutions(Path(), 0, "", ""))

_ConfiguredValue = tuple[str, str, str, object]


def _configured_values(experiment: Experiment) -> Iterator[_ConfiguredValue]:
    """Yield every value the trainer receives as written, with where it was configured.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[_ConfiguredValue]: ``(kind, where, key, value)`` for each flattened ``trainer_config`` value, each ``fixed_overrides`` value and each categorical choice, repeat axis included; ``kind`` is ``trainer_config``, ``fixed_overrides`` or ``choice``, and ``where`` names the phase for the last two.
    """
    for key, value in flatten_trainer_config(experiment.trainer_config).items():
        yield "trainer_config", "trainer_config", key, value
    for phase in experiment.phases:
        for key, value in phase.fixed_overrides.items():
            yield "fixed_overrides", f"phases[{phase.name}].fixed_overrides", key, value
        for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
            if isinstance(param, CategoricalParam):
                axis = (
                    "repeats.values"
                    if phase.repeats is not None and key == phase.repeats.key
                    else "search_space"
                )
                for choice in param.choices:
                    yield "choice", f"phases[{phase.name}].{axis}", key, choice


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


def _inherited_layers(
    experiment: Experiment,
) -> Iterator[tuple[Phase, dict[str, tuple[str, JsonValue]]]]:
    """Walk the phases in order with each inherited fixed value and the phase that set it.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[tuple[Phase, dict[str, tuple[str, JsonValue]]]]: Each phase and its inherited values as (source phase, value) pairs.
    """
    # Each phase's fixed exports; a sampled export has no value before a run, and validation
    # refuses a later phase that searches it.
    exports: dict[str, dict[str, tuple[str, JsonValue]]] = {}
    for phase in experiment.phases:
        layer = parent_layer(phase, exports)
        yield phase, layer
        fixed = {key: (phase.name, value) for key, value in phase.fixed_overrides.items()}
        values: dict[str, tuple[str, JsonValue]] = winner_overrides(phase, layer, fixed, {})
        exports[phase.name] = {
            key: value for key, value in values.items() if key not in phase.search_space
        }


def _baseline_warnings(experiment: Experiment) -> Iterator[str]:
    """Warn when a search excludes an inherited value or requires a different number type.

    A parent's repeat key took several values even if its winner exports none of them. A zero already has the axis's spelling. Only a search that covers its entire space is guaranteed to draw the other spelling.

    :param Experiment experiment: Loaded experiment.
    :return Iterator[str]: One warning per such key.
    """
    for phase, origins in _inherited_layers(experiment):
        repeated = {
            repeats.key
            for parent in phase.inherits
            if (repeats := experiment.phase(parent).repeats) is not None
        }
        baselines = inherited_baselines(
            experiment, phase, {key: value for key, (_source, value) in origins.items()}
        )
        for key, value in baselines.items():
            param = phase.search_space[key]
            if key in repeated or space_draws(param, value):
                continue
            where = f"phases[{phase.name}].search_space.{key}"
            drawn = respelled_number(param, value)
            if drawn is None:
                yield f"{where} leaves out {value}, the value its inherited phases run at."
                continue
            origin = origins.get(key)
            source = f"phases[{origin[0]}].fixed_overrides" if origin else "trainer_config"
            spelling = exponent_spelling(str(drawn)) or str(drawn)
            action = "draws" if draws_whole_space(phase) else "may draw"
            yield (
                f"{where} cannot start at the inherited {type(value).__name__} {value}. "
                f"It {action} {spelling} as a different trainer input. "
                f"Write {spelling} in {source} before the first run. "
                "Keep the original value when continuing after a parent has trained."
            )


def experiment_warnings(experiment: Experiment) -> list[str]:
    """List experiment-wide advisory warnings; none blocks a run.

    :param Experiment experiment: Loaded experiment.
    :return list[str]: One message per warning.
    """
    warnings: list[str] = []
    values = list(_configured_values(experiment))
    if experiment.override_format == "argparse":
        if flags := _argparse_flags(values, lambda value: isinstance(value, bool)):
            warnings.append(
                f"argparse passes booleans as --key=true or --key=false: {', '.join(flags)}."
            )
        if flags := _argparse_flags(values, lambda value: value is None or isinstance(value, list)):
            warnings.append(
                f"argparse passes a list as --key=[a,b] and null as --key=None: {', '.join(flags)}."
            )
    for kind, where, key, value in values:
        if kind == "choice":
            continue
        for text in _strings(value):
            if (spelling := exponent_spelling(text)) is not None:
                warnings.append(
                    f"{key!r} in {where} holds the string {text!r}; YAML reads {spelling} as a "
                    "number."
                )
                break
    placeholders = {
        (where, key, placeholder)
        for kind, where, key, value in values
        if kind != "trainer_config"
        for text in _strings(value)
        for placeholder in _TRAINER_CONFIG_PLACEHOLDERS
        if placeholder in text
    }
    warnings.extend(
        f"{key!r} in {where} holds {placeholder}, which is expanded only in trainer_config and "
        "trial_command."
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
        f"phases[{phase.name}]: sampler cmaes ignores {' and '.join(bounded)}, so it can keep "
        "sampling where they fail."
        for phase in experiment.phases
        if bounded and phase.sampler.type == "cmaes" and phase_draws(phase)
    )
    warnings.extend(_baseline_warnings(experiment))
    listed = experiment.execution.inherit_env
    credentials = sorted(
        name for name in (listed if isinstance(listed, list) else []) if looks_like_credential(name)
    )
    if credentials:
        warnings.append(
            f"execution.inherit_env records the values of {', '.join(credentials)} in plain text "
            "in the study ledger."
        )
    return warnings


def phase_notes(phase: Phase) -> list[str]:
    """List what the phase's table row does not say about how it draws trials.

    :param Phase phase: Phase to describe.
    :return list[str]: Its repeat axis, and that a grid does not run in the listed order.
    """
    repeats = phase.repeats
    notes = []
    if repeats is not None:
        notes.append(f"repeats: {repeats.key}×{len(repeats.values)} ({repeats.reduce})")
    if phase.sampler.type == "grid" and phase_draws(phase):
        notes.append("grid order: shuffled, not as listed")
    return notes


def _evaluation_point_line(metric: Metric) -> str:
    """Name the axis on which the ``evaluation_point`` check can compare the objective's position.

    :param Metric metric: Configured optimization metric.
    :return str: One line with the axis, or ``n/a`` when the objective source records no position to compare.
    """
    extractor = metric.extractor
    if isinstance(extractor, JsonEnvelopeExtractor | WandbExtractor):
        axis = extractor.evaluation_axis
    elif isinstance(extractor, MlflowExtractor) and extractor.select in ("last", "step"):
        axis = "step"
    else:
        return "evaluation_point check: n/a, no evaluation position to compare"
    return f"evaluation_point check: axis {axis!r}"


def _environment_facts(experiment: Experiment) -> list[Fact]:
    """Describe the environment the trainer gets, from the config alone so every shell prints the same text.

    :param Experiment experiment: Loaded experiment.
    :return list[Fact]: The names the trainer inherits when set, and those a later run is compared on.
    """
    execution = experiment.execution
    admitted = execution.inherited_env_names()
    if admitted is None:
        inherited = "inherits every variable of the shell"
    else:
        names = dict.fromkeys((*admitted, *execution.passthrough_env))
        inherited = f"inherits {', '.join(name for name in names if name not in experiment.env)}"
    compared = sorted(
        {*experiment.env, *execution.tracked_env_names()}.difference(
            execution.effective_passthrough_env()
        )
    )
    return [
        Fact("environment", inherited),
        Fact("", f"compared with the study: {', '.join(compared) or 'none'}"),
    ]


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
                "metric.extractor."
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
        """Refuse a W&B or MLflow extractor.

        :param object value: Raw or already built extractor.
        :raises ValueError: The extractor is a remote kind.
        :return object: The value, unchanged.
        """
        kind = value.get("type") if isinstance(value, Mapping) else getattr(value, "type", None)
        if isinstance(kind, str) and kind in REMOTE_EXTRACTOR_KINDS:
            raise ValueError(
                f"an observation reads a local file in the trial directory; {kind} is not one."
            )
        return value


GpuPolicy = Literal["single_per_trial", "whole_node", "none"]

_RESERVED_PHASE_NAMES = frozenset({"attempts", "generations", "tracking"})
#: The lock beside a journal is ``.phasesweep-<experiment>-<22 hex>.lock``, which must fit 255 bytes.
_EXPERIMENT_NAME_MAX = 215


class Phase(_Frozen):
    """One stage in a sequential hyperparameter sweep."""

    name: str
    comment: str | None = None
    inherits: list[str] = Field(default_factory=list)
    fixed_overrides: TrainerValues = Field(default_factory=dict)
    search_space: dict[str, SearchParam] = Field(default_factory=dict)
    repeats: Repeats | None = None
    cost_key: str | None = None
    n_trials: ConfigInt = Field(ge=1)
    n_jobs: ConfigInt = Field(default=1, ge=1)
    gpu_policy: GpuPolicy = "single_per_trial"
    gpu_ids: list[Annotated[ConfigInt, Field(ge=0)]] | None = Field(default=None, min_length=1)
    max_consecutive_failures: ConfigInt = Field(default=5, ge=1)
    allow_no_gpu_isolation: bool = False
    sampler: Sampler = Field(default_factory=Sampler)
    timeout_seconds_per_trial: ConfigFloat | None = Field(default=259200.0, gt=0)
    allow_unbounded_trials: bool = False
    timeout_seconds_per_phase: ConfigFloat | None = Field(default=None, gt=0)
    allow_incomplete_on_timeout: bool = False
    allow_partial_grid: bool = False
    gates: list[Gate] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_is_safe(cls, v: str) -> str:
        """Require a safe phase name that no PhaseSweep record directory uses.

        :param str v: Configured phase name.
        :raises ValueError: The name holds a disallowed character or is reserved.
        :return str: The name, unchanged.
        """
        _validate_safe_name(v)
        if v.casefold() in _RESERVED_PHASE_NAMES:
            raise ValueError(f"phase name {v!r} is reserved for PhaseSweep's records.")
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
                raise ValueError("gpu_policy whole_node needs gpu_ids.")
            indices = self.gpu_ids or []
            duplicates = sorted({index for index in indices if indices.count(index) > 1})
            if duplicates:
                raise ValueError(
                    f"gpu_policy whole_node needs each device once; gpu_ids repeats {duplicates}."
                )
        if self.gpu_policy == "none":
            if self.gpu_ids is not None:
                raise ValueError("gpu_policy none cannot be combined with gpu_ids.")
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
                    "such as optimizer.lr."
                )
            if key in seen:
                raise ValueError(f"key {key!r} is in both {seen[key]} and {field}.")
            seen[key] = field
            if field == "search_space" and key.rsplit(".", 1)[-1] in {
                "seed",
                "data_seed",
                "random_state",
            }:
                raise ValueError(
                    f"search_space key {key!r} is a seed, and a searched seed lets noise win."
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
                f"cost_key {self.cost_key!r} must name a numeric search_space parameter."
            )
        return self

    @model_validator(mode="after")
    def _validate_trial_timeout(self) -> Phase:
        """Require a per-trial timeout unless unbounded trials are allowed.

        :raises ValueError: The timeout is null without ``allow_unbounded_trials``.
        :return Phase: Self, unchanged.
        """
        if self.timeout_seconds_per_trial is None and not self.allow_unbounded_trials:
            raise ValueError("timeout_seconds_per_trial: null needs allow_unbounded_trials: true.")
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

# Built-in pass-through names are inherited when set and never compared with the study.
BUILTIN_PASSTHROUGH_ENV = ("TMPDIR",)


class ExecutionContext(_Frozen):
    """Trainer working directory and environment inheritance."""

    cwd: ConfigPath | None = None
    inherit_env: Literal["all", "none"] | list[str] = "none"
    passthrough_env: list[str] = Field(default_factory=list)
    record_env: bool = False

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
                raise ValueError(f"{label} names {bad!r} are not environment variable names.")
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(f"{label} repeats {repeated!r}.")
        if isinstance(self.inherit_env, list):
            built_in = sorted(set(self.inherit_env) & set(BUILTIN_PASSTHROUGH_ENV))
            if built_in:
                raise ValueError(
                    f"inherit_env lists {built_in!r}, which is always inherited and never compared."
                )
            overlap = sorted(set(self.inherit_env) & set(self.passthrough_env))
            if overlap:
                raise ValueError(f"inherit_env and passthrough_env both list {overlap!r}.")
        return self

    def resolved_cwd(self) -> Path | None:
        """Resolve the configured trainer directory through home and symlink expansion.

        :return Path | None: Absolute directory, or ``None`` to inherit the invocation directory.
        """
        return None if self.cwd is None else Path(self.cwd).expanduser().resolve()

    def effective_passthrough_env(self) -> tuple[str, ...]:
        """List every pass-through name: the built-in ones plus ``passthrough_env``.

        :return tuple[str, ...]: Sorted unique names inherited when set and never compared with the study.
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
    storage: str | None = "auto"
    # The default is relative too, so it must be anchored like a written value.
    workdir: ConfigPath = Field(default="./runs", validate_default=True)
    trial_command: str
    trainer_config: TrainerValues = Field(default_factory=dict)
    provenance: dict[str, str] = Field(default_factory=dict)
    override_format: OverrideFormat = "yaml_file"
    mlflow: MlflowSettings | None = None
    metric: Metric
    constraints: list[Constraint] = Field(default_factory=list)
    observe: list[Observation] = Field(default_factory=list)
    phases: list[Phase] = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    execution: ExecutionContext = Field(default_factory=ExecutionContext)
    timeout_seconds_per_run: ConfigFloat | None = Field(default=None, gt=0)
    allow_concurrent_sweeps: bool = False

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
            raise ValueError(f"must be null, auto or a journal:/// URL; got {value!r}.")
        if "?" in value or "#" in value:
            raise ValueError(f"a journal URL cannot carry ? or #; got {value!r}.")
        raw_path = file_url_path(value)
        if raw_path == "":
            raise ValueError(f"the journal URL names no file; got {value!r}.")
        anchored_path = anchor_relative_path(raw_path, info)
        if anchored_path != raw_path:
            value = f"journal:///{anchored_path}"
            if "?" in value or "#" in value:
                raise ValueError(f"a journal URL cannot carry ? or #; got {value!r}.")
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
            raise ValueError(f"names {bad_names!r} are not environment variable names.")
        bad_values = [name for name, text in value.items() if "\x00" in text]
        if bad_values:
            raise ValueError(f"values of {bad_values!r} contain NUL.")
        reserved = [name for name in value if name in TRIAL_BOUND_ENV]
        if reserved:
            raise ValueError(f"sets {reserved!r}, which PhaseSweep sets for every attempt.")
        return value

    @field_validator("experiment")
    @classmethod
    def _experiment_name_is_safe(cls, v: str) -> str:
        """Require an experiment name matching ``[A-Za-z0-9_-]+`` that its lock file names can hold.

        :param str v: Configured experiment name.
        :raises ValueError: The name is unsafe or longer than ``_EXPERIMENT_NAME_MAX``.
        :return str: The name, unchanged.
        """
        if len(_validate_safe_name(v)) > _EXPERIMENT_NAME_MAX:
            raise ValueError(f"name is {len(v)} characters; the limit is {_EXPERIMENT_NAME_MAX}.")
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
            raise ValueError(f"provenance entries {invalid} have a blank key or value.")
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
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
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
                            f"{earlier} and {path} both render as {wire!r} under override_format {fmt}."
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
            if (
                not re.fullmatch(r"[/\w.\- :]*", key)
                or len(key) > 250
                or posixpath.normpath(key) != key
            ):
                raise ValueError(
                    f"{source} {name!r} makes the MLflow key {key!r}, which MLflow refuses: a key "
                    "is a normalized path of at most 250 letters, digits, spaces and _ . - / :"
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
                    f"phases {earlier!r} and {name!r} have the same name ignoring case."
                )
            unknown = [parent for parent in phase.inherits if parent not in origins_by_phase]
            if unknown:
                raise ValueError(
                    f"phases[{name}].inherits names {unknown[0]!r}, which is not an earlier phase."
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
                raise ValueError(f"phases[{name}]: {exc}") from exc
            has_input = bool(overrides) or bool(self.trainer_config) or fmt == "yaml_file"
            if own not in fields and has_input:
                raise ValueError(
                    f"phases[{name}] passes a trainer input, but trial_command lacks {{{own}}}, "
                    f"which carries it under override_format {fmt}."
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
        if (repeated := next((name for name in names if names.count(name) > 1), None)) is not None:
            raise ValueError(f"two of metric, constraints and observe are named {repeated!r}.")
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
            f"trial_command has unbalanced braces ({exc}); {{{{ and }}}} write literal braces."
        ) from exc
    # Each field's name and its text as written.
    written = [
        (
            name,
            "{"
            + name
            + (f"!{conversion}" if conversion else "")
            + (f":{spec}" if spec else "")
            + "}",
        )
        for _, name, spec, conversion in parsed
        if name is not None
    ]
    fields = {name for name, _ in written}
    own = TRAINER_INPUTS[fmt].placeholder
    others = {spec.placeholder for spec in TRAINER_INPUTS.values()} - {own}
    unknown = dict.fromkeys(text for name, text in written if name not in _PLACEHOLDERS)
    if unknown:
        known = ", ".join(f"{{{name}}}" for name in _PLACEHOLDERS if name not in others)
        raise ValueError(
            f"trial_command uses unknown placeholder(s) {', '.join(unknown)}; override_format "
            f"{fmt} takes {known}, and {{{{ and }}}} write literal braces."
        )
    formatted = [text for name, text in written if text != f"{{{name}}}"]
    if formatted:
        raise ValueError(
            "trial_command placeholders take no format spec or conversion; found "
            f"{', '.join(formatted)}."
        )
    foreign = sorted(fields & others)
    if foreign:
        raise ValueError(
            f"trial_command uses {{{foreign[0]}}}, but override_format {fmt} takes {{{own}}}."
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
        details = ", ".join(
            f"{key!r} from {and_list([repr(o.rpartition(':')[0]) for o in origins])}"
            for key, origins in unresolved
        )
        raise ValueError(
            f"phases[{phase.name}] inherits {details}, which each set it. "
            "Even when values agree, choose one source or resolve the key in the child's "
            "`fixed_overrides` or `repeats.key`."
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
            f"phases[{phase.name}].search_space samples again what an inherited phase sampled: "
            f"{details}."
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
            f"{a!r} (set in {owner.get(a, phase.name)}) holds {b!r} (set in {owner.get(b, phase.name)})"
            for a, b in collisions
        )
        raise ValueError(f"phases[{phase.name}] has keys inside one another: {pairs}.")
    return exported
