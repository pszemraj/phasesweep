"""Publication manifests, immutable summary validation and the last-success pointer."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import yaml

import phasesweep.engine.paths as path_ops
from phasesweep.config.common import SAFE_NAME_PATTERN, is_sha256_hex
from phasesweep.config.models import Constraint, Experiment, Metric, _metric_semantics_payload
from phasesweep.config.search import Repeats
from phasesweep.engine.bounds import selection_bounds
from phasesweep.engine.confound import _validate_confound_block
from phasesweep.engine.errors import PublicationAccessError, PublicationIntegrityError
from phasesweep.engine.optuna import _study_phase, _TrialRef
from phasesweep.engine.repeats import _check_repeats_axis, _validate_repeats_block
from phasesweep.engine.state import (
    _GENERATION_FILE_FILENAMES,
    GENERATION_CONFIG_SNAPSHOT_FILENAME,
    PublicationState,
    Winner,
    _parse_winner_source,
    _validate_observed_block,
)
from phasesweep.errors import OTHER_FORMAT_STEP
from phasesweep.formats import (
    GENERATION_SUMMARY_SCHEMA_VERSION,
    PUBLICATION_POINTER_SCHEMA_VERSION,
    REPRODUCIBILITY_SCHEMA_VERSION,
)
from phasesweep.runtime.files import file_sha256, read_bytes_below
from phasesweep.runtime.json import (
    JsonObject,
    RecordFormatError,
    json_float,
    json_list,
    json_map,
    json_object,
    json_required,
    strict_json_loads,
    versioned_object,
)


class PlannedPhase(NamedTuple):
    """One entry of a generation's recorded phase plan."""

    name: str
    comment: str | None


class GenerationProvenance(NamedTuple):
    """Validated configuration and reproducibility facts from the provenance files."""

    phase_plan: tuple[PlannedPhase, ...]
    bounds: JsonObject
    metric: JsonObject
    inherits: Mapping[str, tuple[str, ...]]
    repeats: Mapping[str, Repeats | None]
    argparse_trainer_config: JsonObject | None
    config_snapshot: bytes


@dataclass(frozen=True)
class ValidatedPublication:
    """Everything one validation of a generation read, so no consumer rereads an artifact."""

    generation_id: str
    summary: Mapping[str, object]
    #: The exact summary bytes the validation read.
    summary_bytes: bytes
    phase_plan: tuple[PlannedPhase, ...]
    #: Each planned phase's parents, from the config snapshot.
    inherits: Mapping[str, tuple[str, ...]]
    metric: JsonObject
    #: The bounds under which this generation's winners were selected.
    bounds: JsonObject
    #: Every manifest-listed winner, decoded in full, keyed by the phase that exposes it.
    winners: Mapping[str, Winner]
    argparse_trainer_config: JsonObject | None
    config_snapshot: bytes


@dataclass(frozen=True)
class _PointerTarget:
    """The generation a last-success pointer names, and its summary's size and digest."""

    generation_id: str
    summary_size_bytes: int
    summary_sha256: str


def _parse_phase_plan(raw: object) -> tuple[PlannedPhase, ...] | None:
    """Parse a recorded phase plan of safe names and optional string comments.

    :param object raw: A summary's ``phase_plan`` value, or a config snapshot's ``phases``.
    :return tuple[PlannedPhase, ...] | None: The phases in execution order, or ``None`` when
        the plan is absent, empty or has a malformed entry.
    """
    if not isinstance(raw, list) or not raw:
        return None
    plan: list[PlannedPhase] = []
    for item in raw:
        if not isinstance(item, Mapping):
            return None
        name = item.get("name")
        comment = item.get("comment")
        if not isinstance(name, str) or not SAFE_NAME_PATTERN.fullmatch(name):
            return None
        if comment is not None and not isinstance(comment, str):
            return None
        plan.append(PlannedPhase(name, comment))
    return tuple(plan)


def _parse_manifest(
    raw: object,
) -> tuple[dict[str, Mapping[str, object]], dict[str, Mapping[str, object]]] | None:
    """Parse a summary's artifact manifest, which must list every provenance file.

    :param object raw: The summary's ``artifacts`` value.
    :return tuple[dict[str, Mapping[str, object]], dict[str, Mapping[str, object]]] | None: The
        winner entries by phase and the provenance-file entries by kind, or ``None`` when an
        entry is malformed or listed twice, or a provenance file is not listed.
    """
    if not isinstance(raw, list):
        return None
    winners: dict[str, Mapping[str, object]] = {}
    files: dict[str, Mapping[str, object]] = {}
    for entry in raw:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("sha256"), str):
            return None
        kind, phase = entry.get("kind"), entry.get("phase")
        if kind == "winner" and isinstance(phase, str):
            entries, name = winners, phase
        elif (
            isinstance(kind, str)
            and kind in _GENERATION_FILE_FILENAMES
            and entry.get("path") == _GENERATION_FILE_FILENAMES[kind]
        ):
            entries, name = files, kind
        else:
            return None
        if name in entries:
            return None
        entries[name] = entry
    return (winners, files) if set(files) == set(_GENERATION_FILE_FILENAMES) else None


def _parse_phase_entries(raw: object) -> dict[str, Mapping[str, object]] | None:
    """Parse a summary's phase winner list.

    :param object raw: The summary's ``phases`` value.
    :return dict[str, Mapping[str, object]] | None: The entries by phase name, or ``None`` when
        one is malformed or listed twice.
    """
    if not isinstance(raw, list):
        return None
    entries: dict[str, Mapping[str, object]] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            return None
        name = item.get("name")
        if not isinstance(name, str) or name in entries:
            return None
        entries[name] = item
    return entries


def _generation_artifact_manifest(
    experiment: Experiment, generation_id: str
) -> list[dict[str, str]]:
    """List and hash the provenance files and winner artifacts a generation holds.

    :param Experiment experiment: Experiment whose generation is summarized.
    :param str generation_id: Generation to scan.
    :return list[dict[str, str]]: A ``{"kind", "path", "sha256"}`` entry per provenance file,
        then a ``{"kind", "phase", "sha256"}`` entry per winner in phase order.
    """
    generation_dir = path_ops._generation_dir(path_ops._experiment_dir(experiment), generation_id)
    items: list[dict[str, str]] = []
    for kind, filename in _GENERATION_FILE_FILENAMES.items():
        artifact = generation_dir / filename
        if artifact.is_file():
            items.append({"kind": kind, "path": filename, "sha256": file_sha256(artifact)})
    for _, phase, artifact in path_ops._winner_paths(generation_dir):
        if artifact.is_file():
            items.append({"kind": "winner", "phase": phase, "sha256": file_sha256(artifact)})
    return items


def _unusable(path: Path, root: Path, problem: str) -> PublicationIntegrityError:
    """Build the error for a publication file that cannot be used.

    :param Path path: The file.
    :param Path root: The experiment directory, left out of the message so that MCP can show it.
    :param str problem: What is wrong with the file, as the sentence's predicate.
    :return PublicationIntegrityError: The error.
    """
    return PublicationIntegrityError(f"{path.relative_to(root)} {problem}.")


def _damaged(path: Path, root: Path) -> PublicationIntegrityError:
    """Build the error for a publication file whose content is not what PhaseSweep writes.

    :param Path path: The file.
    :param Path root: The experiment directory.
    :return PublicationIntegrityError: The error.
    """
    return _unusable(path, root, "is damaged")


def _read_bytes(path: Path, root: Path) -> bytes:
    """Read a publication file below the experiment directory, refusing symlinks below it.

    :param Path path: File to read.
    :param Path root: The experiment directory, as :func:`path_ops._experiment_dir` names it;
        a link there is followed, as the writers follow it.
    :raises PublicationAccessError: The current user may not read the file.
    :raises OSError: The file is missing, a symlink, or cannot be read.
    :return bytes: The file's exact bytes.
    """
    try:
        return read_bytes_below(path, root=root)
    except PermissionError as exc:
        raise PublicationAccessError(
            f"{path.relative_to(root)} cannot be read as this user (permission denied)."
        ) from exc


def _read_published(
    path: Path, root: Path, *, sha256: object = None, size: int | None = None
) -> bytes:
    """Read a generation's file, refusing one that is gone or not the bytes that were published.

    :param Path path: File to read.
    :param Path root: The experiment directory.
    :param object sha256: The file's recorded digest, defaults to None for no comparison.
    :param int | None size: The file's recorded size, defaults to None for no comparison.
    :raises PublicationAccessError: The current user may not read the file.
    :raises PublicationIntegrityError: The file is missing, unreadable or changed.
    :return bytes: The file's exact bytes.
    """
    try:
        content = _read_bytes(path, root)
    except OSError as exc:
        raise _unusable(path, root, "is missing or cannot be read") from exc
    if (size is not None and len(content) != size) or (
        sha256 is not None and hashlib.sha256(content).hexdigest() != sha256
    ):
        raise _unusable(path, root, "changed after it was published")
    return content


def _read_pointer_target(experiment: Experiment) -> _PointerTarget | None:
    """Read the last-success pointer.

    :param Experiment experiment: Experiment whose pointer is read.
    :raises PublicationAccessError: The pointer cannot be read by the current user.
    :return _PointerTarget | None: Its target, or ``None`` when the pointer is missing,
        unreadable, malformed, names another experiment or an unsafe generation id.
    """
    pointer_path = path_ops._last_successful_generation_path(experiment)
    try:
        payload = versioned_object(
            yaml.safe_load(
                _read_bytes(pointer_path, path_ops._experiment_dir(experiment)).decode("utf-8")
            ),
            record="the last-success pointer",
            version=PUBLICATION_POINTER_SCHEMA_VERSION,
        )
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if payload.get("experiment") != experiment.experiment:
        return None
    target_id = payload.get("generation_id")
    size = payload.get("summary_size_bytes")
    digest = payload.get("summary_sha256")
    if (
        not isinstance(target_id, str)
        or not SAFE_NAME_PATTERN.fullmatch(target_id)
        or type(size) is not int
        or size < 0
        or not is_sha256_hex(digest)
    ):
        return None
    return _PointerTarget(target_id, size, digest)


def _read_summary(
    experiment: Experiment, generation_id: str, *, anchor: _PointerTarget | None = None
) -> tuple[JsonObject, bytes]:
    """Read a generation's summary, which must name the experiment and the generation.

    :param Experiment experiment: Experiment that owns the generation.
    :param str generation_id: Generation whose summary is read.
    :param _PointerTarget | None anchor: Pointer whose summary size and digest the bytes must
        match, or ``None``.
    :raises PublicationAccessError: The summary cannot be read by the current user.
    :raises PublicationIntegrityError: The summary is missing, unreadable, names another
        experiment or generation, is in another format, or disagrees with ``anchor``.
    :return tuple[JsonObject, bytes]: The summary and its exact bytes.
    """
    path = path_ops._generation_summary_path(experiment, generation_id)
    root = path_ops._experiment_dir(experiment)
    if anchor is None:
        content = _read_published(path, root)
    else:
        content = _read_published(
            path, root, sha256=anchor.summary_sha256, size=anchor.summary_size_bytes
        )
    try:
        summary = versioned_object(
            yaml.safe_load(content),
            record=str(path.relative_to(root)),
            version=GENERATION_SUMMARY_SCHEMA_VERSION,
        )
    except RecordFormatError as exc:
        # The summary's studies may sit in an explicit ledger, which a new name leaves behind.
        raise PublicationIntegrityError(f"{exc}.", remediation=OTHER_FORMAT_STEP) from exc
    except (ValueError, yaml.YAMLError) as exc:
        raise _damaged(path, root) from exc
    if (
        summary.get("experiment") != experiment.experiment
        or summary.get("generation_id") != generation_id
    ):
        raise _damaged(path, root)
    return summary, content


def winner_trial_dirs(record: object) -> list[str]:
    """Name the trial directories a winner record names: its own, then each repeat member's.

    Publication validation and prune both read a record's directories here, so a reference one
    of them accepts the other accepts too.

    :param object record: The parsed winner file.
    :raises ValueError: The record is not a mapping, its repeats block holds no list of member
        records, or a value is not a ``<phase>/<name>`` trial directory reference.
    :return list[str]: The references, relative to the experiment directory, the winner's first.
    """
    if not isinstance(record, Mapping):
        raise ValueError("not a mapping")
    references = [
        path_ops._parse_trial_dir_reference(record.get("trial_dir"), label="winner trial_dir")
    ]
    repeats = record.get("repeats")
    if repeats is None:
        return references
    members = repeats.get("members") if isinstance(repeats, Mapping) else None
    if not isinstance(members, list) or not all(isinstance(item, Mapping) for item in members):
        raise ValueError("no list of repeats member records")
    return references + [
        path_ops._parse_trial_dir_reference(item.get("trial_dir"), label="repeats member trial_dir")
        for item in members
    ]


def _decode_winner(
    payload: Mapping[str, object], phase: str, *, experiment_name: str, metric_name: str | None
) -> Winner:
    """Decode a winner file into the complete winner it records, checking every field's shape.

    :param Mapping[str, object] payload: The parsed winner file.
    :param str phase: Phase the winner is exposed under.
    :param str experiment_name: Experiment whose study must have selected the winner.
    :param str | None metric_name: Name the metric is recorded under, or ``None`` to read the
        record's one metric under whatever name it was recorded with.
    :raises ValueError: A field is missing or malformed.
    :return Winner: The winner, with every persisted field set.
    """
    # Evidence imports the artifact-root checks, which import this module.
    from phasesweep.engine.evidence import check_objective_provenance

    block = json_object(payload.get("metric"))
    if metric_name is None:
        (metric_name,) = (key for key in block if key != "goal")
    metric = json_float(block.get(metric_name), label="metric", finite=True)
    # Carried winners retain their original execution identities.
    source = _parse_winner_source(payload.get("winner_source"), expected_phase=phase)
    phase_fingerprint = payload.get("phase_fingerprint")
    trainer_env_digest = payload.get("trainer_env_digest")
    study_name = payload.get("study_name")
    study_outcome_sequence = payload.get("study_outcome_sequence")
    constraints = json_map(payload.get("constraints"), int, float)
    gates = payload.get("gates")
    if (
        (source.trial_number, source.generation_id, source.attempt_id)
        != (payload.get("trial_number"), payload.get("generation_id"), payload.get("attempt_id"))
        or not SAFE_NAME_PATTERN.fullmatch(source.generation_id)
        or not is_sha256_hex(phase_fingerprint)
        or not is_sha256_hex(trainer_env_digest)
        or not isinstance(study_name, str)
        or _study_phase(study_name) != (experiment_name, phase)
        or type(study_outcome_sequence) is not int
        or study_outcome_sequence < 1
        or constraints is None
        or not isinstance(gates, list)
    ):
        raise ValueError(f"the winner record of phase {phase!r} is damaged")
    confound = _validate_confound_block(payload.get("confound"), winner_trial=source.trial_number)
    observed = _validate_observed_block(payload.get("observed"))
    repeats = _validate_repeats_block(
        payload, metric_value=metric, ranked_groups=confound["ranked_groups"]
    )
    provenance = json_object(payload.get("objective_provenance"))
    check_objective_provenance(provenance)
    records = {
        key: json_object(payload.get(key))
        for key in ("params", "effective_overrides", "completion", "trainer_input")
    }
    return Winner(
        trial_number=source.trial_number,
        params=records["params"],
        effective_overrides=records["effective_overrides"],
        metric=metric,
        constraints={name: json_float(value, label=name) for name, value in constraints.items()},
        gates=[json_object(gate) for gate in gates],
        completion=records["completion"],
        phase_fingerprint=phase_fingerprint,
        study_name=study_name,
        study_outcome_sequence=study_outcome_sequence,
        generation_id=source.generation_id,
        attempt_id=source.attempt_id,
        trial_dir=winner_trial_dirs(payload)[0],
        source=source,
        objective_provenance=provenance,
        trainer_input=records["trainer_input"],
        trainer_env_digest=trainer_env_digest,
        confound=confound,
        observed=observed,
        repeats=repeats,
    )


def published_trial_ref(winner: Winner) -> _TrialRef:
    """Name a decoded published winner's trial and the counts its study held when it was selected.

    :param Winner winner: A winner :func:`_decode_winner` returned.
    :return _TrialRef: Its trial identity, study and completion counts.
    """
    finished, measured = (
        count if type(count := winner.completion.get(key)) is int and count >= 0 else None
        for key in ("finished_trials", "measured_trials")
    )
    return _TrialRef(
        winner.trial_number,
        winner.generation_id,
        winner.attempt_id,
        finished,
        measured,
        study_name=winner.study_name,
    )


def summary_phase_entry(phase: str, winner: Winner) -> dict[str, object]:
    """Project a winner onto its summary entry, which run writes and validation compares.

    The entry mirrors only what readers take from the summary: the phase names the MCP result
    snapshot rebinds, and the metric and overrides of the MLflow winner references.

    :param str phase: Phase the winner is exposed under.
    :param Winner winner: The phase's winner.
    :return dict[str, object]: The phase's ``name``, ``metric`` and ``effective_overrides``.
    """
    return {
        "name": phase,
        "metric": winner.metric,
        "effective_overrides": winner.effective_overrides,
    }


def _validate_generation(
    experiment: Experiment, generation_id: str, *, anchor: _PointerTarget | None = None
) -> ValidatedPublication:
    """Validate a generation's summary and every artifact its manifest lists.

    :param Experiment experiment: Experiment that owns the generation.
    :param str generation_id: Generation to validate.
    :param _PointerTarget | None anchor: Pointer whose summary size and digest the summary
        must match, or ``None``.
    :raises PublicationAccessError: An artifact cannot be read by the current user.
    :raises PublicationIntegrityError: The summary or an artifact is missing, altered,
        unparsable, unlisted, or disagrees with the summary or the config snapshot.
    :return ValidatedPublication: Everything the validation read.
    """
    summary, summary_bytes = _read_summary(experiment, generation_id, anchor=anchor)
    root = path_ops._experiment_dir(experiment)
    generation_dir = path_ops._generation_dir(root, generation_id)
    summary_path = path_ops._generation_summary_path(experiment, generation_id)

    manifest = _parse_manifest(summary.get("artifacts"))
    if manifest is None:
        raise _damaged(summary_path, root)
    listed, listed_files = manifest
    provenance = _validate_generation_provenance_files(
        experiment, generation_id, summary, listed_files
    )
    entries = _parse_phase_entries(summary.get("phases"))
    if entries is None or set(entries) != set(listed):
        raise _damaged(summary_path, root)

    winners: dict[str, Winner] = {}
    for name, listing in listed.items():
        winner_path = path_ops._phase_winner_path(generation_dir, name)
        content = _read_published(winner_path, root, sha256=listing["sha256"])
        try:
            winners[name] = _decode_published_winner(
                yaml.safe_load(content), name, entries[name], experiment.experiment, provenance
            )
        except (ValueError, yaml.YAMLError) as exc:
            raise _damaged(winner_path, root) from exc
    for _, phase, winner_path in path_ops._winner_paths(generation_dir):
        if phase not in listed:
            raise _unusable(winner_path, root, "is not listed in summary.yaml")
    return ValidatedPublication(
        generation_id=generation_id,
        summary=summary,
        summary_bytes=summary_bytes,
        phase_plan=provenance.phase_plan,
        inherits=provenance.inherits,
        metric=provenance.metric,
        bounds=provenance.bounds,
        winners=winners,
        argparse_trainer_config=provenance.argparse_trainer_config,
        config_snapshot=provenance.config_snapshot,
    )


def _validate_generation_provenance_files(
    experiment: Experiment,
    generation_id: str,
    summary: Mapping[str, object],
    listed_files: Mapping[str, Mapping[str, object]],
) -> GenerationProvenance:
    """Validate the config snapshot and reproducibility record against the manifest and summary.

    :param Experiment experiment: Experiment that owns the generation.
    :param str generation_id: Generation being validated.
    :param Mapping[str, object] summary: The generation's summary.
    :param Mapping[str, Mapping[str, object]] listed_files: Manifest entries of the provenance
        files, keyed by kind.
    :raises PublicationAccessError: A provenance file cannot be read by the current user.
    :raises PublicationIntegrityError: A provenance file is missing, altered or unparsable, or
        disagrees with the summary.
    :return GenerationProvenance: The facts the files record.
    """
    root = path_ops._experiment_dir(experiment)
    summary_path = path_ops._generation_summary_path(experiment, generation_id)
    snapshot_path = path_ops._generation_config_snapshot_path(root, generation_id)
    record_path = path_ops._generation_reproducibility_path(root, generation_id)
    snapshot_digest = listed_files["config_snapshot"]["sha256"]
    snapshot_bytes = _read_published(snapshot_path, root, sha256=snapshot_digest)
    record_bytes = _read_published(
        record_path, root, sha256=listed_files["reproducibility"]["sha256"]
    )

    try:
        snapshot = yaml.safe_load(snapshot_bytes)
    except (ValueError, yaml.YAMLError) as exc:
        raise _damaged(snapshot_path, root) from exc
    if not isinstance(snapshot, Mapping) or snapshot.get("experiment") != experiment.experiment:
        raise _damaged(snapshot_path, root)

    try:
        record = versioned_object(
            strict_json_loads(record_bytes.decode("utf-8")),
            record=str(record_path.relative_to(root)),
            version=REPRODUCIBILITY_SCHEMA_VERSION,
        )
    except RecordFormatError as exc:
        raise PublicationIntegrityError(f"{exc}.") from exc
    except ValueError as exc:
        raise _damaged(record_path, root) from exc
    recorded_snapshot = record.get("config_snapshot")
    if (
        (record.get("experiment"), record.get("generation_id"))
        != (experiment.experiment, generation_id)
        or not isinstance(recorded_snapshot, Mapping)
        or recorded_snapshot.get("path") != GENERATION_CONFIG_SNAPSHOT_FILENAME
        or recorded_snapshot.get("sha256") != snapshot_digest
    ):
        raise _damaged(record_path, root)

    try:
        provenance = _parse_config_snapshot(snapshot, snapshot_bytes)
    except ValueError as exc:
        # The bytes are the published ones, so another PhaseSweep's config model wrote them.
        raise _unusable(snapshot_path, root, "is not a config this PhaseSweep reads") from exc
    if (
        summary.get("config_fingerprint") != record.get("config_fingerprint")
        or summary.get("phase_plan") != [phase._asdict() for phase in provenance.phase_plan]
        or summary.get("metric") != provenance.metric
    ):
        raise _damaged(summary_path, root)
    return provenance


def _parse_config_snapshot(snapshot: Mapping[str, object], content: bytes) -> GenerationProvenance:
    """Read the facts a published result takes from its config snapshot.

    :param Mapping[str, object] snapshot: The parsed snapshot.
    :param bytes content: The snapshot's exact bytes.
    :raises ValueError: A fact is missing or malformed, or a phase names a parent that is not
        planned before it.
    :return GenerationProvenance: The facts.
    """
    metric = Metric.model_validate(snapshot.get("metric"))
    phases = snapshot.get("phases")
    phase_plan = _parse_phase_plan(phases)
    constraints = snapshot.get("constraints", [])
    if phase_plan is None or not isinstance(phases, list) or not isinstance(constraints, list):
        raise ValueError("phases or constraints is malformed")
    inherits: dict[str, tuple[str, ...]] = {}
    repeats: dict[str, Repeats | None] = {}
    for planned, phase in zip(phase_plan, phases, strict=True):
        parents = json_list(phase.get("inherits"), str)
        if parents is None or not inherits.keys() >= set(parents):
            raise ValueError(f"phase {planned.name!r} inherits from no phase before it")
        inherits[planned.name] = tuple(parents)
        axis = phase.get("repeats")
        repeats[planned.name] = None if axis is None else Repeats.model_validate(axis)
    return GenerationProvenance(
        phase_plan=phase_plan,
        bounds=selection_bounds(metric, [Constraint.model_validate(raw) for raw in constraints]),
        metric=_metric_semantics_payload(metric),
        inherits=inherits,
        repeats=repeats,
        argparse_trainer_config=(
            json_object(snapshot.get("trainer_config"))
            if snapshot.get("override_format") == "argparse"
            else None
        ),
        config_snapshot=content,
    )


def _decode_published_winner(
    payload: object,
    phase: str,
    entry: Mapping[str, object],
    experiment_name: str,
    provenance: GenerationProvenance,
) -> Winner:
    """Decode a winner file that must agree with its generation's summary and config snapshot.

    :param object payload: The parsed winner file.
    :param str phase: Phase the manifest lists the winner under.
    :param Mapping[str, object] entry: The phase's entry in the summary.
    :param str experiment_name: Experiment whose study must have selected the winner.
    :param GenerationProvenance provenance: The generation's metric and repeat axes.
    :raises ValueError: The winner is malformed or disagrees with either file.
    :return Winner: The winner.
    """
    payload = json_object(payload)
    winner = _decode_winner(
        payload,
        phase,
        experiment_name=experiment_name,
        metric_name=json_required(provenance.metric["name"], str, label="name"),
    )
    if (
        payload.get("phase") != phase
        or json_object(payload["metric"]).get("goal") != provenance.metric["goal"]
        or dict(entry) != summary_phase_entry(phase, winner)
        or phase not in provenance.repeats
    ):
        raise ValueError(f"the winner record of phase {phase!r} is damaged")
    _check_repeats_axis(winner.repeats, provenance.repeats[phase])
    return winner


def raise_for_unusable_publication(state: str, error: str | None, root: Path) -> None:
    """Refuse a publication that could not be validated.

    :param str state: The verdict's publication state.
    :param str | None error: The verdict's diagnostic, which names files relative to ``root``.
    :param Path root: The experiment directory.
    :raises PublicationAccessError: Read permission prevents validation.
    :raises PublicationIntegrityError: The recorded publication no longer validates.
    """
    if state not in {"permission_denied", "failed"}:
        return
    refusal = PublicationAccessError if state == "permission_denied" else PublicationIntegrityError
    raise refusal(f"The published result in {root} cannot be used: {error}")


@dataclass(frozen=True)
class PublicationPointer:
    """The verdict on an experiment's last-success pointer: ``ok``, ``absent``, ``failed`` or ``permission_denied``."""

    state: PublicationState
    #: The pointer's target, or ``None`` when there is no pointer or it names no generation.
    generation_id: str | None
    #: Diagnostic for ``failed`` and ``permission_denied``, naming the file relative to the
    #: experiment directory so that MCP can show it.
    error: str | None
    #: Everything the validation read, set exactly when ``state`` is ``ok``.
    validated: ValidatedPublication | None = field(default=None, compare=False, repr=False)


def _resolve_publication_pointer(experiment: Experiment) -> PublicationPointer:
    """Resolve the last-success pointer and validate the generation it names.

    :param Experiment experiment: Experiment whose pointer is resolved.
    :return PublicationPointer: The verdict.
    """
    path = path_ops._last_successful_generation_path(experiment)
    try:
        path.lstat()
    except FileNotFoundError:
        return PublicationPointer(state="absent", generation_id=None, error=None)
    except OSError:
        pass
    try:
        target = _read_pointer_target(experiment)
    except PublicationAccessError as exc:
        return PublicationPointer(state="permission_denied", generation_id=None, error=str(exc))
    if target is None:
        damage = _damaged(path, path_ops._experiment_dir(experiment))
        return PublicationPointer(state="failed", generation_id=None, error=str(damage))
    try:
        validated = _validate_generation(experiment, target.generation_id, anchor=target)
    except PublicationAccessError as exc:
        return PublicationPointer("permission_denied", target.generation_id, str(exc))
    except PublicationIntegrityError as exc:
        return PublicationPointer("failed", target.generation_id, str(exc))
    return PublicationPointer("ok", target.generation_id, None, validated)


def usable_publication(experiment: Experiment) -> ValidatedPublication | None:
    """Return the experiment's validated publication, refusing one that does not validate.

    :param Experiment experiment: Experiment whose publication is read.
    :raises PublicationAccessError: The publication cannot be read as the current user.
    :raises PublicationIntegrityError: The publication is unreadable, malformed, or fails
        validation.
    :return ValidatedPublication | None: Everything the validation read, or ``None`` when
        nothing was ever published.
    """
    pointer = _resolve_publication_pointer(experiment)
    raise_for_unusable_publication(
        pointer.state, pointer.error, path_ops._experiment_dir(experiment)
    )
    return pointer.validated
