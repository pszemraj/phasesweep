"""Semantic identities and study fingerprint validation."""

from __future__ import annotations

import json
import logging
import platform
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

import optuna
from pydantic import TypeAdapter
from pydantic.main import IncEx

from phasesweep.config.common import TRACKER_READ_CONTROLS
from phasesweep.config.composition import (
    effective_inherited,
    parent_layer,
    plan_replaced_keys,
    replaced_keys,
    without_replaced,
)
from phasesweep.config.models import Experiment, Phase, looks_like_credential
from phasesweep.engine.bounds import selection_bounds
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.growth import _GrowthVerdict, _search_space_growth, describe_gains
from phasesweep.engine.optuna import _draw_positions, _phase_namespace
from phasesweep.engine.state import (
    PHASE_IDENTITY_ATTR,
    PhaseIdentityRecord,
    SearchSpaceEntry,
    Winner,
    _recorded_identity,
)
from phasesweep.errors import (
    FRESH_STUDY,
    NEW_STUDY_STEP,
    OperatorAction,
    rename_step,
    restore_or_new_study,
    short_digest,
)
from phasesweep.evidence.models import WANDB_DESTINATION_ENV, Gate, compile_wandb_query
from phasesweep.formats import (
    EXPERIMENT_FINGERPRINT_SCHEMA_VERSION,
    FINGERPRINT_SCHEMA_VERSION,
    PHASE_IDENTITY_SCHEMA_VERSION,
)
from phasesweep.runtime.json import JsonObject, canonical_json_sha256, json_object
from phasesweep.runtime.terminal import PhaseWarning, plural

log = logging.getLogger(__name__)

_RUN_CONTROL_KEYS = frozenset(
    {
        "n_trials",
        "n_jobs",
        "gpu_ids",
        "allow_no_gpu_isolation",
        "max_consecutive_failures",
        "comment",
        "cost_key",
        "allow_unbounded_trials",
        "timeout_seconds_per_phase",
        "timeout_seconds_per_trial",
        "allow_incomplete_on_timeout",
        "allow_partial_grid",
    }
)
#: Phase fields holding W&B read controls, which every phase dump leaves out.
_PHASE_READ_CONTROLS = {"gates": {"__all__": set(TRACKER_READ_CONTROLS)}}
#: Every phase dump also leaves out what only steers which configurations later trials draw:
#: the finished trials stand, and adoption by an adaptive sampler ignores draw position.
_PHASE_DUMP_EXCLUDE: dict[str, IncEx | bool] = {
    **_PHASE_READ_CONTROLS,
    "sampler": {"n_startup_trials"},
}
#: Phase fields that only rank finished trials, as bounds do; in the experiment fingerprint only.
_PHASE_RANKING: dict[str, IncEx | bool] = {"repeats": {"reduce"}}
#: Key of the reading settings in a phase identity payload.
READING_KEY = "reading"
_STUDY_GATES: TypeAdapter[list[Gate]] = TypeAdapter(list[Gate])
#: Viability bounds of the metric and each constraint; in the experiment fingerprint only.
_BOUND_KEYS = frozenset({"min", "max"})


class ExecutionIdentity(TypedDict):
    """The execution context a fingerprint covers."""

    cwd: str
    inherit_env: Literal["all", "none or a list"]


def trainer_directory(experiment: Experiment) -> Path:
    """Return the directory the trainer runs in: ``execution.cwd``, or where phasesweep runs.

    :param Experiment experiment: The experiment.
    :return Path: The resolved directory.
    """
    return experiment.execution.resolved_cwd() or Path.cwd().resolve()


def project_directory(experiment: Experiment) -> Path:
    """Return the directory that holds the workdir, which anchors the trainer directory's name.

    A config file and an Experiment built in Python resolve ``workdir`` to the same place
    whenever they name the same directories, so both name the trainer directory alike; with
    the default ``./runs`` this is the config file's directory.

    :param Experiment experiment: The experiment.
    :return Path: The resolved parent of the workdir.
    """
    return Path(experiment.workdir).expanduser().resolve().parent


def _trainer_directory_identity(experiment: Experiment) -> str:
    """Name the trainer directory as the study identity holds it.

    Under :func:`project_directory` it is named relative to it, so the project can move or be
    renamed; anywhere else, absolutely, so starting the trainer in another directory still
    differs.

    :param Experiment experiment: The experiment.
    :return str: The POSIX path relative to the project directory (``.`` for the directory
        itself), or the absolute path.
    """
    directory = trainer_directory(experiment)
    base = project_directory(experiment)
    if directory.is_relative_to(base):
        return directory.relative_to(base).as_posix()
    return str(directory)


def _named_trainer_directory(experiment: Experiment, identity: str) -> Path:
    """Return the directory a trainer-directory name stands for under the current config.

    :param Experiment experiment: The experiment, whose project directory anchors a relative name.
    :param str identity: The name, as :func:`_trainer_directory_identity` gives it.
    :return Path: The absolute name as it is, or the relative one under the project directory.
    """
    path = Path(identity)
    return path if path.is_absolute() else project_directory(experiment) / path


def with_trainer_directory(experiment: Experiment, identity: str) -> Experiment:
    """Return the experiment with its trainer directory set to one a study identity names.

    :param Experiment experiment: The experiment, whose project directory anchors a relative name.
    :param str identity: The name, as :func:`_trainer_directory_identity` gives it.
    :return Experiment: A copy whose trainer directory has that name.
    """
    directory = str(_named_trainer_directory(experiment, identity))
    execution = experiment.execution.model_copy(update={"cwd": directory})
    return experiment.model_copy(update={"execution": execution})


def moved_trainer_directory(experiment: Experiment, recorded: object) -> str | None:
    """Name a recorded trainer directory that was moved, renamed or deleted since it was recorded.

    A recorded name, absolute or relative to the project directory, follows a move when the
    directory it names no longer exists, or still resolves to the current directory under its
    old spelling on a case-insensitive filesystem. A relative name changes when the trainer
    directory moved apart from the workdir, as a renamed project beside its workdir does. An
    existing different directory is another start. A relative name was recorded under the
    project directory of its day, which is today's only while the trainer directory is still
    named relative to it: once the trainer directory lies outside today's project directory,
    the workdir moved to another parent, under which the name says nothing, so it is not a move.

    :param Experiment experiment: The current config.
    :param object recorded: The trainer directory a record names, as
        :func:`_trainer_directory_identity` gave it.
    :return str | None: The recorded name when it moved, else ``None``.
    """
    if not isinstance(recorded, str):
        return None
    current = _trainer_directory_identity(experiment)
    if recorded == current or (not Path(recorded).is_absolute() and Path(current).is_absolute()):
        return None
    directory = _named_trainer_directory(experiment, recorded)
    if directory.exists():
        try:
            if not directory.samefile(trainer_directory(experiment)):
                return None
        except OSError:
            # Keep the recorded-directory diagnostic when the current place is unavailable.
            return None
    return recorded


def judged_as_recorded(experiment: Experiment, recorded: object) -> Experiment:
    """Return the config a record is judged with: in its own trainer directory when that moved.

    A moved directory accounts for nothing a trial measured, so a record made there is compared
    as if the trainer still ran there, and its stored fingerprints stay comparable.

    :param Experiment experiment: The current config.
    :param object recorded: The trainer directory the record names.
    :return Experiment: ``experiment``, or a copy in the recorded directory when it moved.
    """
    moved = moved_trainer_directory(experiment, recorded)
    return experiment if moved is None else with_trainer_directory(experiment, moved)


def trainer_moved_notice(recorded: str, experiment: Experiment) -> str:
    """Say once that a study's trainer directory moved and the study now records the new one.

    :param str recorded: The directory the study recorded, absolute or relative to the project
        directory.
    :param Experiment experiment: The current config, naming the new directory.
    :return str: The notice, naming both directories absolutely.
    """
    return (
        f"Trainer directory moved from {_named_trainer_directory(experiment, recorded)} to "
        f"{trainer_directory(experiment)}; the study now records the new place."
    )


def record_trainer_move(study: optuna.Study, experiment: Experiment) -> str | None:
    """Record the current trainer directory in a study whose identity names a moved one.

    :param optuna.Study study: A live study.
    :param Experiment experiment: The current config.
    :return str | None: The directory the study recorded before, when it moved; else ``None``.
    """
    record = _recorded_identity(study)
    if record is None:
        return None
    moved = moved_trainer_directory(experiment, _recorded_trainer_directory(record))
    if moved is None:
        return None
    payload = record["payload"]
    execution = json_object(payload["execution"])
    current: JsonObject = {
        **payload,
        "execution": {**execution, "cwd": _trainer_directory_identity(experiment)},
    }
    _stamp_identity(
        study, _identity_record(canonical_json_sha256(current), current, record["search_spaces"])
    )
    return moved


def _recorded_trainer_directory(record: PhaseIdentityRecord) -> object:
    """Read the trainer directory a study's identity records.

    :param PhaseIdentityRecord record: The study's identity.
    :return object: Its ``execution.cwd``, or ``None`` when the payload holds none.
    """
    execution = record["payload"].get("execution")
    return execution.get("cwd") if isinstance(execution, dict) else None


def _execution_identity(experiment: Experiment) -> ExecutionIdentity:
    """Return the execution-context payload a fingerprint covers.

    Of the environment contract it holds only what the cohort comparison cannot see: whether
    ``inherit_env: all`` hands the trainer the whole shell. The cohort compares the listed
    names' values, adding or removing one included, and pass-through names are declared not to
    matter, so neither list is fingerprinted. The value is worded for the refusal that names it.

    :param Experiment experiment: The experiment.
    :return ExecutionIdentity: The trainer directory (:func:`_trainer_directory_identity`) and
        whether every ambient variable is inherited.
    """
    return {
        "cwd": _trainer_directory_identity(experiment),
        "inherit_env": "all" if experiment.execution.inherit_env == "all" else "none or a list",
    }


def _trainer_core(experiment: Experiment, replaced: Collection[str]) -> JsonObject:
    """Return the experiment-level fields that say what a trainer ran and where it logged.

    A ``trainer_config`` value an override replaces in every trial reaches no trainer, so it is
    left out and editing it changes nothing recorded. ``env`` leaves out every pass-through
    name, since the config declares its value never matters even when ``env`` sets it, as the
    environment cohort does.

    The fragment is hashed into stored fingerprints, so changing its shape changes recorded hashes.

    :param Experiment experiment: The experiment.
    :param Collection[str] replaced: Trainer keys every covered trial overrides
        (:func:`phasesweep.config.composition.replaced_keys`).
    :return JsonObject: The payload fragment.
    """
    passthrough = set(experiment.execution.effective_passthrough_env())
    core = {
        "trial_command": experiment.trial_command,
        "trainer_config": without_replaced(experiment.trainer_config, replaced),
        "override_format": experiment.override_format,
        "env": {
            name: value for name, value in sorted(experiment.env.items()) if name not in passthrough
        },
        "execution": _execution_identity(experiment),
        "provenance": dict(sorted(experiment.provenance.items())),
    }
    return json_object(json.loads(json.dumps(core, default=str)))


_EXTRACTOR_EXCLUDE: dict[str, IncEx | bool] = {
    **dict.fromkeys(_BOUND_KEYS, True),
    "extractor": set(TRACKER_READ_CONTROLS),
}
#: Experiment reading settings, each with what its dump leaves out.
_EXPERIMENT_READING: dict[str, IncEx | bool] = {
    "metric": {"name": True, **_EXTRACTOR_EXCLUDE},
    "constraints": {"__all__": _EXTRACTOR_EXCLUDE},
}


def _experiment_reading(experiment: Experiment) -> JsonObject:
    """Return the experiment-level settings that say how a finished trainer's output is read.

    The payload is hashed into stored fingerprints, so changing its shape changes recorded hashes.

    :param Experiment experiment: The experiment.
    :return JsonObject: Metric goal and extractor, and each constraint's name and extractor.
    """
    reading = experiment.model_dump(
        mode="json", include=set(_EXPERIMENT_READING), exclude=_EXPERIMENT_READING
    )
    return json_object(reading)


def reading_settings(experiment: Experiment, phase: Phase) -> JsonObject:
    """Return every setting that says how a phase's finished trainer output becomes results.

    The payload is hashed into study names, so changing its shape changes recorded names.

    :param Experiment experiment: Experiment supplying the metric and constraints.
    :param Phase phase: Phase supplying the gates.
    :return JsonObject: The settings in their hashed JSON form.
    """
    gates = phase.model_dump(
        mode="json", include=set(_PHASE_READ_CONTROLS), exclude=_PHASE_READ_CONTROLS
    )
    return {**_experiment_reading(experiment), **json_object(gates)}


def _extracted_reading(reading: JsonObject) -> JsonObject:
    """Return recorded reading settings without the metric's goal.

    :param JsonObject reading: The recorded reading settings.
    :return JsonObject: The settings without the metric's goal.
    """
    metric = reading.get("metric")
    if not isinstance(metric, dict):
        return reading
    return {**reading, "metric": {key: value for key, value in metric.items() if key != "goal"}}


def same_extraction(recorded: JsonObject | None, current: JsonObject) -> bool:
    """Say whether scores recorded under one reading are the values another reading extracts.

    The goal only orders values, so readings that differ in it alone carry each other's scores;
    any other difference means the values must be read again.

    :param JsonObject | None recorded: A study's recorded reading settings, or ``None`` if
        unrecorded.
    :param JsonObject current: The reading settings to compare against
        (:func:`reading_settings`).
    :return bool: Whether both extract the same values; ``False`` for an unrecorded reading.
    """
    return recorded is not None and _same_value(
        _extracted_reading(recorded), _extracted_reading(current)
    )


def with_reading_of(
    experiment: Experiment, phase: Phase, source: Experiment
) -> tuple[Experiment, Phase]:
    """Return copies of an experiment and phase carrying another config's reading settings.

    :param Experiment experiment: Experiment supplying every setting but the reading.
    :param Phase phase: Phase of ``experiment`` supplying every setting but the gates.
    :param Experiment source: Config supplying the reading, holding a phase of the same name.
    :return tuple[Experiment, Phase]: The experiment and phase under ``source``'s reading.
    """
    source_phase = source.phase(phase.name)
    return (
        experiment.model_copy(update={k: getattr(source, k) for k in _EXPERIMENT_READING}),
        phase.model_copy(update={k: getattr(source_phase, k) for k in _PHASE_READ_CONTROLS}),
    )


def _experiment_semantic_fingerprint(
    experiment: Experiment, *, phase_count: int | None = None
) -> str:
    """Hash the experiment semantics recorded with each published result.

    :param Experiment experiment: The experiment to fingerprint.
    :param int | None phase_count: Producing phase-prefix length, or None for the full plan.
    :return str: SHA-256 hex digest of the semantic payload.
    """
    phases = experiment.phases[:phase_count]
    payload = {
        "fingerprint_schema_version": EXPERIMENT_FINGERPRINT_SCHEMA_VERSION,
        "experiment": experiment.experiment,
        **_trainer_core(experiment, plan_replaced_keys(phases)),
        **_experiment_reading(experiment),
        "bounds": selection_bounds(experiment.metric, experiment.constraints),
        "phases": _semantic_phase_plan(phases),
    }
    return canonical_json_sha256(payload)


def _recorded_config_matches(
    experiment: Experiment, stored_fingerprint: object, *, phase_count: int
) -> bool | None:
    """Compare recorded semantics with the current plan's producing phase prefix.

    :param Experiment experiment: Current configuration to compare.
    :param object stored_fingerprint: Represented generation's semantic fingerprint.
    :param int phase_count: Number of phases in the represented generation's plan.
    :return bool | None: Semantic agreement, or unknown without a recorded fingerprint.
    """
    if not isinstance(stored_fingerprint, str) or not stored_fingerprint:
        return None
    return stored_fingerprint == _experiment_semantic_fingerprint(
        experiment, phase_count=phase_count
    )


def _semantic_phase_plan(phases: Sequence[Phase]) -> list[JsonObject]:
    """Describe the configured phases and their inheritance graph.

    :param Sequence[Phase] phases: The whole plan or a prefix in execution order.
    :return list[JsonObject]: One payload per phase, in plan order.
    """
    return [
        {"name": phase.name, "inherits": [*sorted(phase.inherits)], **_semantic_phase_dump(phase)}
        for phase in phases
    ]


def _semantic_phase_dump(phase: Phase, *, ranking: bool = True) -> JsonObject:
    """Return phase execution and output semantics, excluding run control and parent names.

    The payload is hashed into stored fingerprints, so changing its shape changes recorded hashes.

    :param Phase phase: The phase.
    :param bool ranking: Keep the settings that only rank finished trials, which a study's
        identity leaves out, defaults to True.
    :return JsonObject: The semantic phase payload.
    """
    exclude = _PHASE_DUMP_EXCLUDE if ranking else {**_PHASE_DUMP_EXCLUDE, **_PHASE_RANKING}
    dump: JsonObject = {
        k: v
        for k, v in phase.model_dump(mode="json", exclude=exclude).items()
        if k not in _RUN_CONTROL_KEYS and k != "inherits"
    }
    if phase.gpu_policy == "whole_node":
        # Only macOS discovers a whole-node pool: one MPS device on Apple silicon, none on Intel.
        dump["whole_node_device_count"] = (
            len(phase.gpu_ids)
            if phase.gpu_ids is not None
            else int(platform.machine().lower() in {"arm64", "aarch64"})
        )
    return dump


def _inherited_override_payload(
    phase: Phase, inherited_winners: Mapping[str, Winner]
) -> JsonObject:
    """Return the parent layer of a trial's composed overrides from the parents' winners.

    :param Phase phase: The phase whose inheritance precedence applies.
    :param Mapping[str, Winner] inherited_winners: Parent winners supplying overrides.
    :return JsonObject: Parent values, including keys the phase replaces.
    """
    return parent_layer(
        phase, {name: winner.effective_overrides for name, winner in inherited_winners.items()}
    )


def _inherited_values(phase: Phase, inherited: Mapping[str, object]) -> JsonObject:
    """Keep the inherited values the trainer receives after the local overrides.

    :param Phase phase: The phase that can replace a parent's value.
    :param Mapping[str, object] inherited: The parent layer before local overrides.
    :return JsonObject: Effective inherited values by key, in JSON representation.
    """
    values = effective_inherited(phase, inherited)
    return json_object(json.loads(json.dumps(values, default=str)))


#: Hex digits of the address digest in a study name.
_ADDRESS_DIGEST_CHARS = 16


def phase_study_name(experiment: Experiment, phase: Phase, inherited: Mapping[str, object]) -> str:
    """Return the name of the study holding a phase's trials under the current reading settings.

    :param Experiment experiment: Experiment supplying the namespace and the reading settings.
    :param Phase phase: The phase.
    :param Mapping[str, object] inherited: The parent layer of the phase's overrides.
    :return str: The study name.
    """
    namespace = _phase_namespace(experiment.experiment, phase.name)
    digest = canonical_json_sha256(
        {
            "inherited": _inherited_values(phase, inherited),
            "reading": reading_settings(experiment, phase),
        }
    )
    return f"{namespace}::{digest[:_ADDRESS_DIGEST_CHARS]}"


def recorded_reading(study: optuna.Study) -> JsonObject | None:
    """Return the reading settings under which a study measured its trials.

    :param optuna.Study study: A phase's study.
    :return JsonObject | None: Recorded settings, or None if unrecorded.
    """
    record = _recorded_identity(study)
    reading = None if record is None else record["payload"].get(READING_KEY)
    return reading if isinstance(reading, dict) else None


def recorded_gates(reading: JsonObject | None) -> list[Gate]:
    """Read a study's gates in the order of its recorded verdicts.

    :param JsonObject | None reading: The study's recorded reading settings.
    :return list[Gate]: Configured gates, empty for a study without a reading.
    """
    return [] if reading is None else _STUDY_GATES.validate_python(reading["gates"])


def _recorded_goal(study: optuna.Study) -> Literal["minimize", "maximize"] | None:
    """Read the metric goal a study's identity records among its reading settings.

    :param optuna.Study study: A phase's study.
    :return Literal["minimize", "maximize"] | None: The recorded goal, or ``None`` if unrecorded.
    """
    reading = recorded_reading(study)
    metric = None if reading is None else reading.get("metric")
    goal = metric.get("goal") if isinstance(metric, dict) else None
    if goal == "minimize":
        return "minimize"
    if goal == "maximize":
        return "maximize"
    return None


def _identity_payload(
    experiment: Experiment, phase: Phase, inherited: Mapping[str, object]
) -> JsonObject:
    """Return the payload a phase's study fingerprint hashes, given its inherited overrides.

    The payload is hashed into stored fingerprints, so changing its shape changes recorded hashes.

    :param Experiment experiment: Experiment supplying the experiment-level semantics.
    :param Phase phase: Phase whose semantic dump the payload holds.
    :param Mapping[str, object] inherited: The parent layer of the phase's overrides.
    :return JsonObject: The payload in its hashed JSON form.
    """
    payload: JsonObject = {
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        **_trainer_core(experiment, replaced_keys(phase, inherited)),
        "phase": {
            key: value
            for key, value in _semantic_phase_dump(phase, ranking=False).items()
            if key != "gates"
        },
        "inherited_effective_overrides": _inherited_values(phase, inherited),
        READING_KEY: reading_settings(experiment, phase),
    }
    if compile_wandb_query(experiment, phase.gates) is not None:
        env = json_object(payload["env"]).items()
        payload["env"] = {name: value for name, value in env if name not in WANDB_DESTINATION_ENV}
    return payload


def _phase_fingerprint(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
) -> str:
    """Hash a phase's identity payload under its parents' winners.

    :param Experiment experiment: Experiment supplying the experiment-level semantics.
    :param Phase phase: Phase being fingerprinted.
    :param dict[str, Winner] inherited_winners: Parent winners supplying inherited overrides.
    :return str: SHA-256 of the canonical payload.
    """
    return canonical_json_sha256(
        _identity_payload(experiment, phase, _inherited_override_payload(phase, inherited_winners))
    )


_ABSENT = object()
_HIDDEN = object()
_MAX_REPORTED_CHANGES = 10
_MAX_REPORTED_VALUE_CHARS = 80
_REPORTED_VALUE_LEAD_CHARS = 24
_RECORDED_VALUES = "the recorded value(s)"


def _recorded_cwd_step(
    experiment: Experiment, changes: Sequence[tuple[str, object, object]]
) -> str | None:
    """Name the recorded trainer directory in the step of a refusal that changed it.

    A refused change of directory is one whose recorded directory still exists (a moved one
    continues), so naming it gives a step that can be followed. A relative name that became an
    absolute one is the exception. The trainer was started outside the project directory, where
    the named directory is the one to return to; or the project left the ``workdir``'s side, so
    the named directory is gone; or the ``workdir`` moved to another parent, under which the
    name resolves to a directory the trainer never ran in. The records cannot tell these apart
    once the tree's move is recorded, so the step states the layout the study recorded and
    never sends the trainer to the named directory without saying when moving the ``workdir``
    or the project back is the step instead.

    :param Experiment experiment: The current config, whose project directory anchors a
        relative name.
    :param Sequence[tuple[str, object, object]] changes: The changed keys with old and new values.
    :return str | None: The step, or ``None`` when the trainer directory did not change.
    """
    recorded, current = next(
        ((old, new) for path, old, new in changes if path == "execution.cwd"), (None, None)
    )
    if not isinstance(recorded, str):
        return None
    directory = with_trainer_directory(experiment, recorded).execution.cwd
    if (
        isinstance(current, str)
        and Path(current).is_absolute()
        and not Path(recorded).is_absolute()
    ):
        layout = (
            f"The study names the trainer directory {recorded!r} relative to the directory that "
            "holds the `workdir`."
        )
        if len(changes) > 1:
            layout = f"Restore {_RECORDED_VALUES}. {layout}"
        if directory is None or not Path(directory).is_dir():
            return (
                f"{layout} Move the project so that the trainer runs in {directory}, or the "
                f"`workdir` back to where it lay, or {FRESH_STUDY}."
            )
        if experiment.execution.cwd is None:
            # Started from another directory is the usual cause, so its step leads.
            return (
                "execution.cwd is unset, so the trainer runs where phasesweep is started: run "
                f"from {directory}, or set execution.cwd to it. If the `workdir` or the project "
                "moved since the study started, move it back instead: the study names the "
                "trainer directory relative to the directory that holds the `workdir`."
            )
        return (
            f"{layout} If the trainer ran in {directory} before, restore execution.cwd to it; "
            f"if the `workdir` or the project moved instead, move it back. Or {FRESH_STUDY}."
        )
    if experiment.execution.cwd is None:
        return (
            "execution.cwd is unset, so the trainer runs where phasesweep is started: run from "
            f"{directory}, or set execution.cwd to it."
        )
    others = _RECORDED_VALUES + " and " if len(changes) > 1 else ""
    return restore_or_new_study(f"{others}execution.cwd to {directory}")


def _changed_payload_keys(
    old: object, new: object, path: str = ""
) -> list[tuple[str, object, object]]:
    """List the dotted key paths whose values differ between two canonical payloads.

    A key present on one side only is reported against ``_ABSENT``.

    :param object old: Stored payload, or the value at ``path`` within it.
    :param object new: Current payload, or the value at ``path`` within it.
    :param str path: Dotted path of the values being compared; empty at the root.
    :return list[tuple[str, object, object]]: Differing paths with old and new values.
    """
    if isinstance(old, dict) and isinstance(new, dict):
        changes: list[tuple[str, object, object]] = []
        for key in sorted(old.keys() | new.keys()):
            changes += _changed_payload_keys(
                old.get(key, _ABSENT), new.get(key, _ABSENT), f"{path}.{key}" if path else key
            )
        return changes
    return [] if _same_value(old, new) else [(path, old, new)]


def _render_value(value: object) -> str:
    """Render one side of a changed key as compact JSON.

    :param object value: Payload value, ``_ABSENT`` or ``_HIDDEN``.
    :return str: The JSON text; ``<absent>`` stands for a missing key, ``<hidden>`` for a
        credential's value.
    """
    if value is _ABSENT:
        return "<absent>"
    if value is _HIDDEN:
        return "<hidden>"
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _same_value(old: object, new: object) -> bool:
    """Say whether two payload values have the same JSON text, which is what the digest hashes.

    Python equality would equate ``8`` with ``8.0``, though their fingerprints differ.

    :param object old: Stored payload value, or ``_ABSENT``.
    :param object new: Current payload value, or ``_ABSENT``.
    :return bool: Whether both render to the same text.
    """
    return _render_value(old) == _render_value(new)


def _render_changed_values(old: object, new: object) -> tuple[str, str]:
    """Render both sides of a changed key as compact JSON, cut to a readable length.

    :param object old: Stored payload value, or ``_ABSENT``.
    :param object new: Current payload value, or ``_ABSENT``.
    :return tuple[str, str]: The old and new text; ``<absent>`` stands for a missing key.
    """
    old_text, new_text = _render_value(old), _render_value(new)
    if max(len(old_text), len(new_text)) <= _MAX_REPORTED_VALUE_CHARS:
        return old_text, new_text
    shared = next(
        (
            index
            for index, pair in enumerate(zip(old_text, new_text, strict=False))
            if pair[0] != pair[1]
        ),
        min(len(old_text), len(new_text)),
    )
    start = max(0, shared - _REPORTED_VALUE_LEAD_CHARS)

    def window(text: str) -> str:
        """Cut ``text`` to the window that starts at ``start``, marking each cut end.

        :param str text: Full rendered value.
        :return str: The window, with ``...`` where text was dropped.
        """
        stop = start + _MAX_REPORTED_VALUE_CHARS
        return f"{'...' if start else ''}{text[start:stop]}{'...' if stop < len(text) else ''}"

    return window(old_text), window(new_text)


def capped_listing(entries: Sequence[str], *, limit: int = _MAX_REPORTED_CHANGES) -> str:
    """Join the first ``limit`` entries of a diagnostic and count the rest.

    :param Sequence[str] entries: The rendered entries, in the order to show them.
    :param int limit: Entries spelled out before the rest are counted.
    :return str: The joined entries, ending ``and N more`` past the cap.
    """
    shown = list(entries[:limit])
    if len(entries) > limit:
        shown.append(f"and {len(entries) - limit} more")
    return "; ".join(shown)


def format_changed_keys(changes: Sequence[tuple[str, object, object]]) -> str:
    """Format the bounded list of config differences shown in phase diagnostics.

    :param Sequence[tuple[str, object, object]] changes: Paths with recorded and current values.
    :return str: The rendered differences and omitted count, or an empty string.
    """
    rendered = []
    for path, old, new in changes:
        old_text, new_text = _render_changed_values(old, new)
        rendered.append(f"{path}: {old_text} -> {new_text}")
    return capped_listing(rendered)


def _hide_credentials(
    changes: Sequence[tuple[str, object, object]],
) -> list[tuple[str, object, object]]:
    """Replace the values of configured ``env`` entries whose names look like credentials.

    A refusal reaches terminals, logs and agent transcripts, so it names such an entry and
    says whether it was added, removed or changed, never its value.

    :param Sequence[tuple[str, object, object]] changes: Paths with recorded and current values.
    :return list[tuple[str, object, object]]: The same changes, such values ``_HIDDEN``.
    """
    hidden = []
    for path, old, new in changes:
        head, _, name = path.partition(".")
        if head == "env" and looks_like_credential(name):
            old = old if old is _ABSENT else _HIDDEN
            new = new if new is _ABSENT else _HIDDEN
        hidden.append((path, old, new))
    return hidden


def restore_or_rename_step(phase: Phase, *, recorded: str) -> str:
    """Offer the rename that reruns a phase whose own keys changed, beside restoring them.

    :param Phase phase: Phase whose own configuration differs from its study's.
    :param str recorded: What to restore, as the refusal can name it.
    :return str: The operator's step.
    """
    return f"Restore {recorded}, or {rename_step(phase.name)}."


def new_study_note(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, object],
    others: Sequence[optuna.Study],
) -> str | None:
    """Say why a phase starts a new study beside the ones it already has, and that they stay.

    The old values come from the phase's last published winner; without one, only new values show.

    :param Experiment experiment: The experiment whose publication holds the old values.
    :param Phase phase: The phase whose addressed study holds no trials yet.
    :param Mapping[str, object] inherited: The parent layer it now inherits.
    :param Sequence[optuna.Study] others: The phase's other studies, oldest first.
    :return str | None: The sentence, or None when no other study holds a trial.
    """
    populated = [study.get_trials(deepcopy=False) for study in others]
    populated = [trials for trials in populated if trials]
    if not populated:
        return None
    from phasesweep.engine.publication import _resolve_publication_pointer
    from phasesweep.engine.read import _latest_parent_overrides

    current = _inherited_values(phase, inherited)
    recorded = _latest_parent_overrides(
        experiment, _resolve_publication_pointer(experiment), None
    ).get(phase.name)
    published = (
        {}
        if recorded is None
        else json_object({key: recorded[key] for key in current if key in recorded})
    )
    changes = _changed_payload_keys(published, current)
    if published or not changes:
        change = format_changed_keys(changes) or "different values"
    else:
        change = capped_listing([f"{path}: {_render_value(new)}" for path, _old, new in changes])
    return (
        f"inherits {change}, so it starts a new study; "
        f"the earlier study keeps its {plural(len(populated[-1]), 'trial')}."
    )


def _identity_record(
    fingerprint: str,
    payload: JsonObject,
    search_spaces: list[SearchSpaceEntry],
) -> PhaseIdentityRecord:
    """Build the identity record a study is bound to.

    :param str fingerprint: Digest of ``payload``.
    :param JsonObject payload: Canonical payload the fingerprint covers.
    :param list[SearchSpaceEntry] search_spaces: Search-space history, ending with the payload's.
    :return PhaseIdentityRecord: The record.
    """
    return {
        "schema_version": PHASE_IDENTITY_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "payload": payload,
        "search_spaces": search_spaces,
    }


def _recorded_inheritance(record: PhaseIdentityRecord) -> JsonObject:
    """Read the parent values a study's identity records as reaching the trainer.

    :param PhaseIdentityRecord record: The study's identity.
    :return JsonObject: The effective inherited override values by key.
    """
    return json_object(record["payload"]["inherited_effective_overrides"])


def _payload_search_space(payload: JsonObject) -> JsonObject:
    """Return the phase search space a fingerprint payload holds.

    :param JsonObject payload: A canonical phase fingerprint payload.
    :raises ValueError: The payload holds no phase search space object.
    :return JsonObject: Its ``phase.search_space``.
    """
    phase = payload.get("phase")
    space = phase.get("search_space") if isinstance(phase, dict) else None
    if not isinstance(space, dict):
        raise ValueError("The fingerprint payload holds no phase.search_space object.")
    return space


def _stamp_identity(study: optuna.Study, record: PhaseIdentityRecord) -> None:
    """Bind a study to an identity in one write.

    :param optuna.Study study: Study being bound to the phase config.
    :param PhaseIdentityRecord record: The identity to record.
    """
    study.set_user_attr(PHASE_IDENTITY_ATTR, record)


def _verify_fingerprint(
    study: optuna.Study,
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
) -> str:
    """Bind the study to the phase's current identity, or refuse the change.

    :param optuna.Study study: Study being verified or stamped.
    :param Experiment experiment: Current experiment config.
    :param Phase phase: Phase whose fingerprint must match.
    :param dict[str, Winner] inherited_winners: Parent winners contributing to identity.
    :raises StudyFingerprintMismatchError: The populated study has no fingerprint or an
        incompatible change.
    :return str: The current fingerprint.
    """
    verdict = _judge_record(
        _recorded_identity(study),
        study.get_trials(deepcopy=False),
        study.study_name,
        experiment,
        phase,
        _inherited_override_payload(phase, inherited_winners),
    )
    if verdict.record is not None:
        if verdict.rebound_from is not None:
            log.warning(
                PhaseWarning(
                    phase.name,
                    f"Rebinding the fingerprint of empty study {study.study_name} "
                    f"({short_digest(verdict.rebound_from)} -> "
                    f"{short_digest(verdict.fingerprint)}): no trial ever ran under the "
                    "previous config.",
                )
            )
        if verdict.gained:
            log.info(
                "[%s] search_space gains %s: its finished trials stand and new configurations "
                "run from draw position %d.",
                phase.name,
                describe_gains(verdict.gained, sampler=phase.sampler),
                verdict.record["search_spaces"][-1]["first_position"],
            )
        _stamp_identity(study, verdict.record)
    return verdict.fingerprint


@dataclass(frozen=True)
class _IdentityVerdict:
    """The outcome of judging a config against a study's recorded identity."""

    #: The current config's fingerprint.
    fingerprint: str
    #: The identity to record, or None when the recorded one stands unchanged.
    record: PhaseIdentityRecord | None
    #: The values each grown key gains over the space the study continues; empty otherwise.
    gained: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: The fingerprint an empty study was bound to before, when it is rebound.
    rebound_from: str | None = None


def _judge_record(
    record: PhaseIdentityRecord | None,
    trials: Sequence[optuna.trial.FrozenTrial],
    study_name: str,
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, object],
) -> _IdentityVerdict:
    """Judge the current config against a recorded identity and its trials, writing nothing.

    With trials, it continues only when ``search_space`` alone changed and keys only gain
    values, or when the change is an ``env`` name the config now passes through.

    :param PhaseIdentityRecord | None record: The recorded identity, or ``None``.
    :param Sequence[optuna.trial.FrozenTrial] trials: The trials the record covers.
    :param str study_name: The study the refusal names.
    :param Experiment experiment: Current experiment config.
    :param Phase phase: Phase the record belongs to.
    :param Mapping[str, object] inherited: The parent layer.
    :raises StudyFingerprintMismatchError: Trials without a record, or a change they cannot
        continue under.
    :return _IdentityVerdict: The current fingerprint and the record to write, if any.
    """
    if record is not None:
        # A read judges a moved trainer directory as the record's own; a run's claim has
        # already recorded the new one (``record_trainer_move``).
        experiment = judged_as_recorded(experiment, _recorded_trainer_directory(record))
    payload = _identity_payload(experiment, phase, inherited)
    fingerprint = canonical_json_sha256(payload)
    space = _payload_search_space(payload)
    fresh = _identity_record(fingerprint, payload, [{"search_space": space, "first_position": 0}])
    if record is None:
        if trials:
            raise StudyFingerprintMismatchError(
                f"Phase {phase.name!r} study {study_name!r} has no semantic fingerprint.",
                remediation=NEW_STUDY_STEP,
            )
        return _IdentityVerdict(fingerprint, fresh)
    if record["fingerprint"] == fingerprint:
        return _IdentityVerdict(fingerprint, None)
    if not trials:
        return _IdentityVerdict(fingerprint, fresh, rebound_from=record["fingerprint"])
    entries = record["search_spaces"]
    # The new space starts at the next whole repeat group.
    drawn = len(set(_draw_positions(trials).values()))
    count = 1 if phase.repeats is None else len(phase.repeats.values)
    first = -(-drawn // count) * count
    base = entries[:-1] if len(entries) > 1 and first <= entries[-1]["first_position"] else entries
    # The payload leaves out every name the config now passes through (``_trainer_core``); a
    # record made while one was a tracked ``env`` value is compared without it too.
    passthrough = frozenset(experiment.execution.effective_passthrough_env())
    base_payload = _without_names(
        _with_search_space(record["payload"], base[-1]["search_space"]), passthrough
    )
    if _same_value(base_payload, payload):
        return _IdentityVerdict(
            fingerprint,
            _identity_record(fingerprint, payload, list(base)),
        )
    growth = _growth_verdicts(base_payload, payload, phase)
    if growth is not None and all(verdict.grows for verdict in growth.values()):
        entry: SearchSpaceEntry = {"search_space": space, "first_position": first}
        grown = [*base, entry]
        return _IdentityVerdict(
            fingerprint,
            _identity_record(fingerprint, payload, grown),
            gained={key: verdict.gained for key, verdict in growth.items() if verdict.gained},
        )
    raise _mismatch_refusal(
        study_name,
        experiment,
        phase,
        existing=record["fingerprint"],
        recorded=base_payload,
        payload=payload,
        growth=growth,
    )


def _without_names(payload: JsonObject, names: frozenset[str]) -> JsonObject:
    """Return a fingerprint payload whose ``env`` leaves out the named variables.

    :param JsonObject payload: A canonical phase fingerprint payload.
    :param frozenset[str] names: Variable names to leave out.
    :return JsonObject: The new payload; ``payload`` is unchanged.
    """
    env = payload.get("env")
    if not isinstance(env, dict):
        return payload
    return {**payload, "env": {name: value for name, value in env.items() if name not in names}}


def _with_search_space(payload: JsonObject, space: JsonObject) -> JsonObject:
    """Return a fingerprint payload with its phase search space replaced.

    :param JsonObject payload: A canonical phase fingerprint payload.
    :param JsonObject space: The search space to put in its place.
    :return JsonObject: The new payload; ``payload`` is unchanged.
    """
    phase = payload.get("phase")
    if not isinstance(phase, dict):
        return payload
    return {**payload, "phase": {**phase, "search_space": space}}


def _growth_verdicts(
    recorded_payload: JsonObject, payload: JsonObject, phase: Phase
) -> dict[str, _GrowthVerdict] | None:
    """Judge each changed search-space key, when ``search_space`` is all that changed.

    :param JsonObject recorded_payload: The payload of the space the study continues.
    :param JsonObject payload: The current payload.
    :param Phase phase: Phase whose sampler judges the change.
    :return dict[str, _GrowthVerdict] | None: A verdict per changed key, or None when anything
        outside ``search_space`` changed or a key was added or removed.
    """
    recorded, current = _payload_search_space(recorded_payload), _payload_search_space(payload)
    if _changed_payload_keys(_with_search_space(recorded_payload, current), payload) or set(
        recorded
    ) != set(current):
        return None
    verdicts: dict[str, _GrowthVerdict] = {}
    for key in sorted(key for key in current if not _same_value(recorded[key], current[key])):
        old, new = recorded[key], current[key]
        if not isinstance(old, dict) or not isinstance(new, dict):
            return None
        verdicts[key] = _search_space_growth(old, new, sampler=phase.sampler)
    return verdicts or None


def _verify_recorded_identity(study: optuna.Study, experiment: Experiment, phase: Phase) -> None:
    """Refuse a populated study whose experiment or phase config changed, before any phase runs.

    A study without a recorded payload or trials is not checked.

    :param optuna.Study study: The phase's existing study; never written.
    :param Experiment experiment: Current experiment config.
    :param Phase phase: Phase the study belongs to.
    :raises StudyFingerprintMismatchError: The config changed in a way the study cannot continue.
    """
    record = _recorded_identity(study)
    if (
        record is None
        or "inherited_effective_overrides" not in record["payload"]
        or not study.get_trials(deepcopy=False)
    ):
        return
    _judge_record(
        record,
        study.get_trials(deepcopy=False),
        study.study_name,
        experiment,
        phase,
        _recorded_inheritance(record),
    )


def _growth_refusal(phase: Phase, growth: Mapping[str, _GrowthVerdict]) -> tuple[str, str] | None:
    """Say why a search space that changed alone cannot continue, and the step for it.

    :param Phase phase: Phase whose search space changed.
    :param Mapping[str, _GrowthVerdict] growth: A verdict per changed key.
    :return tuple[str, str] | None: The sentence and the step, or None when every key grows.
    """
    rename = rename_step(phase.name)
    dropped = {key: verdict.dropped for key, verdict in growth.items() if verdict.dropped}
    if dropped:
        named = "; ".join(f"{key} {', '.join(values)}" for key, values in dropped.items())
        sentences = " ".join(
            f"search_space {key!r} dropped {', '.join(values)};" for key, values in dropped.items()
        )
        return (
            f"{sentences} added values alone keep the study and run only the new ones.",
            f"Put back {named}, or {rename}.",
        )
    for key, verdict in growth.items():
        if verdict.refusal is not None:
            lead = (
                f"Restore {_RECORDED_VALUES}"
                if verdict.route is None
                else verdict.route.format(phase=phase.name)
            )
            return f"search_space {key!r} {verdict.refusal}.", f"{lead}, or {rename}."
    return None


def _mismatch_refusal(
    study_name: str,
    experiment: Experiment,
    phase: Phase,
    *,
    existing: str,
    recorded: JsonObject,
    payload: JsonObject,
    growth: Mapping[str, _GrowthVerdict] | None = None,
) -> StudyFingerprintMismatchError:
    """Build the refusal of a populated study whose recorded fingerprint differs from ``payload``.

    :param str study_name: The populated study.
    :param Experiment experiment: Current experiment config.
    :param Phase phase: Phase the study belongs to.
    :param str existing: The fingerprint the study recorded.
    :param JsonObject recorded: The payload of the config the study's trials ran under.
    :param JsonObject payload: The current payload, whose digest differs from ``existing``.
    :param Mapping[str, _GrowthVerdict] | None growth: A verdict per changed key when only the
        search space changed.
    :return StudyFingerprintMismatchError: The refusal, naming the keys that changed.
    """
    changes = _changed_payload_keys(recorded, payload)
    cwd_step = _recorded_cwd_step(experiment, changes)
    cwd_unset = experiment.execution.cwd is None and cwd_step is not None
    refused = None if growth is None else _growth_refusal(phase, growth)
    # Equal payloads with different digests: only the digests can be shown.
    if not changes:
        way_forward = NEW_STUDY_STEP
        found = (
            f" (fingerprint {short_digest(existing)} != "
            f"{short_digest(canonical_json_sha256(payload))})."
        )
    else:
        found = f". Changed: {format_changed_keys(_hide_credentials(changes))}."
        if refused is not None:
            found += f" {refused[0]}"
            way_forward = refused[1]
        elif all(path.startswith("phase.") for path, _old, _new in changes):
            way_forward = restore_or_rename_step(phase, recorded=_RECORDED_VALUES)
        elif cwd_step is not None:
            way_forward = cwd_step
        else:
            way_forward = restore_or_new_study(_RECORDED_VALUES)
    return StudyFingerprintMismatchError(
        f"Study {study_name!r} was created with a different config{found}",
        action=OperatorAction.FIX_CONFIG if cwd_unset else None,
        remediation=cwd_step if cwd_unset and cwd_step is not None else way_forward,
    )
