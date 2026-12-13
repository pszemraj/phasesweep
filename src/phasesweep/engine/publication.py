"""Publication manifests, immutable summary validation and the last-success pointer."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NamedTuple

import yaml

import phasesweep.engine.paths as path_ops
from phasesweep.config.common import SAFE_NAME_PATTERN, is_sha256_hex
from phasesweep.config.models import Constraint, Experiment, Metric, _metric_semantics_payload
from phasesweep.config.search import Repeats
from phasesweep.engine.bounds import selection_bounds
from phasesweep.engine.code_state import CodeState
from phasesweep.engine.confound import ConfoundBlock, _validate_confound_block
from phasesweep.engine.errors import (
    PublicationAccessError,
    PublicationIntegrityError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.optuna import _study_phase, _TrialRef
from phasesweep.engine.provenance import _parse_code_revision
from phasesweep.engine.repeats import RepeatsRecord, _check_repeats_axis, _validate_repeats_block
from phasesweep.engine.state import (
    _GENERATION_FILE_FILENAMES,
    GENERATION_CONFIG_SNAPSHOT_FILENAME,
    PublicationState,
    Winner,
    _parse_winner_source,
    _validate_observed_block,
)
from phasesweep.errors import OTHER_FORMAT_STEP, as_sentence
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

    bounds: JsonObject
    metric: JsonObject
    inherits: Mapping[str, tuple[str, ...]]
    repeats: Mapping[str, Repeats | None]
    argparse_trainer_config: JsonObject | None
    code_revision: CodeState | None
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
    code_revision: CodeState | None
    config_snapshot: bytes


@dataclass(frozen=True)
class _PointerTarget:
    """The generation a last-success pointer names, and its summary's size and digest."""

    generation_id: str
    summary_size_bytes: int
    summary_sha256: str


def _parse_phase_plan(raw: object) -> tuple[PlannedPhase, ...] | None:
    """Parse a recorded phase plan of safe names and optional string comments.

    :param object raw: The summary's ``phase_plan`` value.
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


def _invalid(
    generation_id: str, reason: str, *, remediation: str | None = None
) -> PublicationIntegrityError:
    """Build the error for a generation that fails validation.

    :param str generation_id: Generation being validated.
    :param str reason: What failed.
    :param str | None remediation: The operator's step, when it is not the class default.
    :return PublicationIntegrityError: The error.
    """
    return PublicationIntegrityError(
        f"Generation {generation_id!r} manifest validation failed: {as_sentence(reason)}",
        remediation=remediation,
    )


def _read_bytes(path: Path, root: Path, subject: str) -> bytes:
    """Read a publication file below the experiment directory, refusing symlinks below it.

    :param Path path: File to read.
    :param Path root: The experiment directory, as :func:`path_ops._experiment_dir` names it;
        a link there is followed, as the writers follow it.
    :param str subject: The file, named by role, never by path.
    :raises PublicationAccessError: The current user may not read the file.
    :raises OSError: The file is missing, a symlink, or cannot be read.
    :return bytes: The file's exact bytes.
    """
    try:
        return read_bytes_below(path, root=root)
    except PermissionError as exc:
        raise PublicationAccessError(
            f"The {subject} is not readable as this user (permission denied)."
        ) from exc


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
                _read_bytes(
                    pointer_path, path_ops._experiment_dir(experiment), "last-success pointer"
                ).decode("utf-8")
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
    unusable = (
        f"the summary is missing, unreadable, or does not name experiment "
        f"{experiment.experiment!r} and this generation"
    )
    try:
        content = _read_bytes(
            path, path_ops._experiment_dir(experiment), f"generation {generation_id!r} summary"
        )
    except OSError as exc:
        raise _invalid(generation_id, unusable) from exc
    if anchor is not None and (len(content), hashlib.sha256(content).hexdigest()) != (
        anchor.summary_size_bytes,
        anchor.summary_sha256,
    ):
        raise _invalid(
            generation_id,
            "the summary's byte length or digest does not match the last-success pointer",
        )
    try:
        summary = versioned_object(
            yaml.safe_load(content),
            record="the summary",
            version=GENERATION_SUMMARY_SCHEMA_VERSION,
        )
    except RecordFormatError as exc:
        # The summary's studies may sit in an explicit ledger, which a new name leaves behind.
        raise _invalid(generation_id, str(exc), remediation=OTHER_FORMAT_STEP) from exc
    except (ValueError, yaml.YAMLError) as exc:
        raise _invalid(generation_id, unusable) from exc
    if (
        summary.get("experiment") != experiment.experiment
        or summary.get("generation_id") != generation_id
    ):
        raise _invalid(generation_id, unusable)
    return summary, content


def _winner_measurements(
    payload: Mapping[str, object], trial_number: int, metric: float
) -> tuple[ConfoundBlock, dict[str, float], RepeatsRecord | None]:
    """Decode diagnostics and observations recorded by a winner.

    :param Mapping[str, object] payload: Decoded winner artifact.
    :param int trial_number: Local trial number the diagnostics describe.
    :param float metric: Winning metric used to check repeat diagnostics.
    :return tuple[ConfoundBlock, dict[str, float], RepeatsRecord | None]: Recorded measurements.
    :raises ValueError: A block disagrees with the winner or is malformed.
    """
    block = "confound"
    try:
        confound = _validate_confound_block(payload.get("confound"), winner_trial=trial_number)
        block = "observed"
        observed = _validate_observed_block(payload.get("observed"))
        block = "repeats"
        repeats = _validate_repeats_block(
            payload, metric_value=metric, ranked_groups=confound["ranked_groups"]
        )
    except ValueError as exc:
        raise ValueError(f"has no valid {block} block ({exc})") from exc
    return confound, observed, repeats


def winner_trial_dirs(record: object) -> list[str]:
    """Name the trial directories a winner record names: its own, then each repeat member's.

    Publication validation and prune both read a record's directories here, so a name one of
    them accepts the other accepts too.

    :param object record: The parsed winner file.
    :raises ValueError: The record is not a mapping, its repeats block holds no list of member
        records, or a name is not one trial directory name inside the phase.
    :return list[str]: The directory names, the winner's first.
    """
    if not isinstance(record, Mapping):
        raise ValueError("not a mapping")
    names = [path_ops._parse_trial_dir_name(record.get("trial_dir"), label="winner trial_dir")[0]]
    repeats = record.get("repeats")
    if repeats is None:
        return names
    members = repeats.get("members") if isinstance(repeats, Mapping) else None
    if not isinstance(members, list) or not all(isinstance(item, Mapping) for item in members):
        raise ValueError("no list of repeats member records")
    return names + [
        path_ops._parse_trial_dir_name(item.get("trial_dir"), label="repeats member trial_dir")[0]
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
    :raises ValueError: A field is missing or malformed; the message names the phase.
    :return Winner: The winner, with every persisted field set.
    """
    # Evidence imports the artifact-root checks, which import this module.
    from phasesweep.engine.evidence import _validate_objective_provenance

    def invalid(reason: str) -> ValueError:
        """Build a malformed-winner error that identifies the phase.

        :param str reason: Invalid field or value to describe after the phase name.
        :return ValueError: Error with the phase name prepended.
        """
        return ValueError(f"winner for phase {phase!r} {reason}")

    block = payload.get("metric")
    if not isinstance(block, Mapping):
        raise invalid("has no valid metric")
    if metric_name is None:
        recorded = [key for key in block if key != "goal"]
        if len(recorded) != 1:
            raise invalid("has no valid metric")
        metric_name = str(recorded[0])
    try:
        metric = json_float(block.get(metric_name), label="metric", finite=True)
    except ValueError as exc:
        raise invalid(f"has no valid metric ({exc})") from exc
    # Carried winners retain their original execution identities.
    for id_field in ("generation_id", "attempt_id"):
        recorded_id = payload.get(id_field)
        if (
            not isinstance(recorded_id, str)
            or not recorded_id
            or (id_field == "generation_id" and not SAFE_NAME_PATTERN.fullmatch(recorded_id))
        ):
            raise invalid(f"has no valid {id_field}")
    phase_fingerprint = payload.get("phase_fingerprint")
    if not is_sha256_hex(phase_fingerprint):
        raise invalid("has no valid phase_fingerprint")
    study_name = payload.get("study_name")
    if not isinstance(study_name, str) or _study_phase(study_name) != (experiment_name, phase):
        raise invalid("has no valid study_name")
    study_outcome_sequence = payload.get("study_outcome_sequence")
    if type(study_outcome_sequence) is not int or study_outcome_sequence < 1:
        raise invalid("has no valid study_outcome_sequence")
    try:
        source = _parse_winner_source(payload.get("winner_source"), expected_phase=phase)
    except ValueError as exc:
        raise invalid(f"has no valid winner_source ({exc})") from exc
    for id_field, parsed_value in (
        ("trial_number", source.trial_number),
        ("generation_id", source.generation_id),
        ("attempt_id", source.attempt_id),
    ):
        if parsed_value != payload.get(id_field):
            raise invalid(f"has a winner_source that disagrees with its {id_field}")
    if not isinstance(payload.get("completion"), Mapping):
        raise invalid("has no completion metadata")
    try:
        confound, observed, repeats = _winner_measurements(payload, source.trial_number, metric)
    except ValueError as exc:
        raise invalid(str(exc)) from exc
    try:
        # After the repeats block validated, so only a directory name can fail here.
        trial_dir = winner_trial_dirs(payload)[0]
    except ValueError as exc:
        raise invalid(f"has {exc}") from exc
    records: dict[str, JsonObject] = {}
    for key in ("params", "effective_overrides", "completion", "trainer_input"):
        try:
            records[key] = json_object(payload.get(key))
        except ValueError as exc:
            raise invalid(f"has no valid {key} ({exc})") from exc
    raw_constraints = json_map(payload.get("constraints"), int, float)
    raw_gates = payload.get("gates")
    try:
        if raw_constraints is None:
            raise ValueError("constraints must map names to numbers")
        constraints = {key: float(value) for key, value in raw_constraints.items()}
        if not isinstance(raw_gates, list):
            raise ValueError("gates must be a list")
        gates = [json_object(gate) for gate in raw_gates]
    except (ValueError, OverflowError) as exc:
        raise invalid(f"has no valid constraints or gates ({exc})") from exc
    try:
        provenance = json_object(payload.get("objective_provenance"))
        _validate_objective_provenance(provenance, subject=f"winner for phase {phase!r}")
    except (ValueError, TrialEvidenceMissingError) as exc:
        raise ValueError(str(exc)) from exc
    trainer_env_digest = payload.get("trainer_env_digest")
    if not is_sha256_hex(trainer_env_digest):
        raise invalid("has no valid trainer_env_digest")
    return Winner(
        trial_number=source.trial_number,
        params=records["params"],
        effective_overrides=records["effective_overrides"],
        metric=metric,
        constraints=constraints,
        gates=gates,
        completion=records["completion"],
        phase_fingerprint=phase_fingerprint,
        study_name=study_name,
        study_outcome_sequence=study_outcome_sequence,
        generation_id=source.generation_id,
        attempt_id=source.attempt_id,
        trial_dir=trial_dir,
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
    fail = partial(_invalid, generation_id)
    artifact_root = path_ops._experiment_dir(experiment)
    generation_dir = path_ops._generation_dir(artifact_root, generation_id)

    raw_artifacts: object = summary.get("artifacts")
    if not isinstance(raw_artifacts, list):
        raise fail("summary has no artifact manifest")
    listed: dict[str, Mapping[str, object]] = {}
    listed_files: dict[str, Mapping[str, object]] = {}
    for entry in raw_artifacts:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("sha256"), str):
            raise fail("summary artifact entry is malformed")
        kind = entry.get("kind")
        if kind in _GENERATION_FILE_FILENAMES:
            if entry.get("path") != _GENERATION_FILE_FILENAMES[str(kind)]:
                raise fail(f"{kind} manifest entry names an unexpected path")
            if str(kind) in listed_files:
                raise fail(f"duplicate artifact entry for {kind}")
            listed_files[str(kind)] = entry
            continue
        if kind != "winner" or not isinstance(entry.get("phase"), str):
            raise fail("summary artifact entry is malformed")
        name = str(entry["phase"])
        if name in listed:
            raise fail(f"duplicate artifact entry for winner {name!r}")
        listed[name] = entry
    provenance = _validate_generation_provenance_files(
        artifact_root, generation_id, summary, listed_files
    )
    metric = provenance.metric
    metric_name = json_required(metric["name"], str, label="name")
    phase_plan = _parse_phase_plan(summary.get("phase_plan"))
    if phase_plan is None:
        raise fail("summary phase plan is malformed")

    raw_phases: object = summary.get("phases")
    if not isinstance(raw_phases, list):
        raise fail("summary has no phase winner list")
    phase_items: dict[str, Mapping[str, object]] = {}
    for item in raw_phases:
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            raise fail("summary phase winner entry is malformed")
        name = str(item["name"])
        if name in phase_items:
            raise fail(f"duplicate phase winner entry {name!r}")
        phase_items[name] = item
        if name not in listed:
            raise fail(f"phase {name!r} winner is not listed in the artifact manifest")

    for name in listed:
        if name not in phase_items:
            raise fail(f"artifact manifest lists a winner for unknown phase {name!r}")

    winners: dict[str, Winner] = {}
    for name, entry in listed.items():
        artifact_path = path_ops._phase_winner_path(generation_dir, name)
        try:
            content = _read_bytes(
                artifact_path,
                artifact_root,
                f"generation {generation_id!r} winner artifact for phase {name!r}",
            )
        except OSError as exc:
            raise fail(f"winner artifact for phase {name!r} is missing or unreadable") from exc
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise fail(f"winner artifact for phase {name!r} does not match its recorded hash")
        try:
            payload = yaml.safe_load(content)
        except (ValueError, yaml.YAMLError) as exc:
            raise fail(f"winner artifact for phase {name!r} is not parseable") from exc
        if not isinstance(payload, Mapping):
            raise fail(f"winner artifact for phase {name!r} is not a mapping")
        if payload.get("phase") != name:
            raise fail(f"winner artifact for phase {name!r} names a different phase")
        metric_block = payload.get("metric")
        if not isinstance(metric_block, Mapping) or metric_block.get("goal") != metric["goal"]:
            raise fail(f"winner for phase {name!r} has a mismatched metric goal")
        try:
            winner = _decode_winner(
                payload, name, experiment_name=experiment.experiment, metric_name=metric_name
            )
        except ValueError as exc:
            raise fail(str(exc)) from exc
        item, mirrored = phase_items[name], summary_phase_entry(name, winner)
        for key in [*mirrored, *item]:
            if (key in item) != (key in mirrored) or item.get(key) != mirrored.get(key):
                label = "metric value" if key == "metric" else key
                raise fail(f"winner for phase {name!r} disagrees with the summary {label}")
        try:
            if name not in provenance.repeats:
                raise ValueError("the config snapshot plans no such phase")
            _check_repeats_axis(winner.repeats, provenance.repeats[name])
        except ValueError as exc:
            raise fail(f"winner for phase {name!r} has no valid repeats block ({exc})") from exc
        winners[name] = winner
    for _, phase, _ in path_ops._winner_paths(generation_dir):
        if phase not in listed:
            raise fail(f"namespace contains an unlisted winner artifact for phase {phase!r}")
    return ValidatedPublication(
        generation_id=generation_id,
        summary=summary,
        summary_bytes=summary_bytes,
        phase_plan=phase_plan,
        inherits=provenance.inherits,
        metric=metric,
        bounds=provenance.bounds,
        winners=winners,
        argparse_trainer_config=provenance.argparse_trainer_config,
        code_revision=provenance.code_revision,
        config_snapshot=provenance.config_snapshot,
    )


def _validate_generation_provenance_files(
    artifact_root: Path,
    generation_id: str,
    summary: Mapping[str, object],
    listed_files: Mapping[str, Mapping[str, object]],
) -> GenerationProvenance:
    """Validate the config snapshot and reproducibility record against the manifest and summary.

    :param Path artifact_root: The experiment directory holding the generation.
    :param str generation_id: Generation being validated.
    :param Mapping[str, object] summary: The generation's summary.
    :param Mapping[str, Mapping[str, object]] listed_files: Manifest entries of the provenance
        files, keyed by kind.
    :raises PublicationAccessError: A provenance file cannot be read by the current user.
    :raises PublicationIntegrityError: A provenance file is unlisted, missing, altered,
        unparsable, or disagrees with the summary.
    :return GenerationProvenance: The facts the files record.
    """
    fail = partial(_invalid, generation_id)
    generation_dir = path_ops._generation_dir(artifact_root, generation_id)
    for kind, filename in _GENERATION_FILE_FILENAMES.items():
        if (generation_dir / filename).is_file() and kind not in listed_files:
            raise fail(f"namespace contains an unlisted {kind} artifact")
    if set(listed_files) != set(_GENERATION_FILE_FILENAMES):
        raise fail("summary does not list the complete generation provenance record")

    contents: dict[str, bytes] = {}
    digests: dict[str, str] = {}
    for kind, filename in _GENERATION_FILE_FILENAMES.items():
        try:
            content = _read_bytes(
                generation_dir / filename,
                artifact_root,
                f"generation {generation_id!r} {kind} artifact",
            )
        except OSError as exc:
            raise fail(f"{kind} artifact is missing or unreadable") from exc
        digest = hashlib.sha256(content).hexdigest()
        if digest != listed_files[kind]["sha256"]:
            raise fail(f"{kind} artifact does not match its recorded hash")
        contents[kind] = content
        digests[kind] = digest

    try:
        snapshot = yaml.safe_load(contents["config_snapshot"])
    except (ValueError, yaml.YAMLError) as exc:
        raise fail("config_snapshot artifact is not parseable") from exc
    if not isinstance(snapshot, Mapping):
        raise fail("config_snapshot artifact is not a mapping")
    if snapshot.get("experiment") != summary.get("experiment"):
        raise fail("config_snapshot artifact names a different experiment")

    try:
        record = versioned_object(
            strict_json_loads(contents["reproducibility"].decode("utf-8")),
            record="the record",
            version=REPRODUCIBILITY_SCHEMA_VERSION,
        )
    except ValueError as exc:
        raise fail(f"reproducibility artifact cannot be read ({exc})") from exc
    recorded_identity = (record.get("experiment"), record.get("generation_id"))
    if recorded_identity != (summary.get("experiment"), summary.get("generation_id")):
        raise fail("reproducibility artifact names a different generation")
    recorded_snapshot = record.get("config_snapshot")
    if (
        not isinstance(recorded_snapshot, Mapping)
        or recorded_snapshot.get("path") != GENERATION_CONFIG_SNAPSHOT_FILENAME
        or recorded_snapshot.get("sha256") != digests["config_snapshot"]
    ):
        raise fail("reproducibility artifact does not anchor the config snapshot it published")

    if summary.get("config_fingerprint") != record.get("config_fingerprint"):
        raise fail("summary config fingerprint disagrees with the reproducibility artifact")
    try:
        code_revision = _parse_code_revision(record)
    except ValueError as exc:
        raise fail(f"reproducibility artifact has a malformed code_revision ({exc})") from exc

    snapshot_phases = snapshot.get("phases")
    if not isinstance(snapshot_phases, list) or any(
        not isinstance(phase, Mapping) or not isinstance(phase.get("name"), str)
        for phase in snapshot_phases
    ):
        raise fail("config_snapshot artifact has a malformed phase plan")
    expected_phase_plan = [
        {"name": phase["name"], "comment": phase.get("comment")} for phase in snapshot_phases
    ]
    if summary.get("phase_plan") != expected_phase_plan:
        raise fail("summary phase plan disagrees with the config_snapshot artifact")

    try:
        snapshot_metric = Metric.model_validate(snapshot.get("metric"))
    except ValueError as exc:
        raise fail("config_snapshot artifact has malformed metric semantics") from exc
    metric = _metric_semantics_payload(snapshot_metric)
    if summary.get("metric") != metric:
        raise fail("summary metric semantics disagree with the config_snapshot artifact")
    raw_constraints = snapshot.get("constraints", [])
    if not isinstance(raw_constraints, list):
        raise fail("config_snapshot artifact has malformed constraints")
    try:
        constraints = [Constraint.model_validate(raw) for raw in raw_constraints]
    except ValueError as exc:
        raise fail("config_snapshot artifact has malformed constraints") from exc

    # Every parent must name a phase planned before its child.
    inherits: dict[str, tuple[str, ...]] = {}
    repeats: dict[str, Repeats | None] = {}
    for phase in snapshot_phases:
        parents = phase.get("inherits")
        if not isinstance(parents, list) or any(
            not isinstance(parent, str) or parent not in inherits for parent in parents
        ):
            raise fail("config_snapshot artifact has a malformed inheritance graph")
        inherits[phase["name"]] = tuple(parents)
        try:
            raw_repeats = phase.get("repeats")
            repeats[phase["name"]] = (
                None if raw_repeats is None else Repeats.model_validate(raw_repeats)
            )
        except ValueError as exc:
            raise fail(
                f"config_snapshot artifact has a malformed repeats block for {phase['name']!r}"
            ) from exc
    argparse_trainer_config: JsonObject | None = None
    if snapshot.get("override_format") == "argparse":
        try:
            argparse_trainer_config = json_object(snapshot.get("trainer_config"))
        except ValueError as exc:
            raise fail("config_snapshot artifact has a malformed trainer_config") from exc
    return GenerationProvenance(
        bounds=selection_bounds(snapshot_metric, constraints),
        metric=metric,
        inherits=inherits,
        repeats=repeats,
        argparse_trainer_config=argparse_trainer_config,
        code_revision=code_revision,
        config_snapshot=contents["config_snapshot"],
    )


def raise_for_unusable_publication(
    experiment_name: str, state: str, error: str | None, namespace_root: Path
) -> None:
    """Refuse a publication that could not be validated.

    :param str experiment_name: Experiment the verdict belongs to.
    :param str state: The verdict's publication state.
    :param str | None error: The verdict's diagnostic.
    :param Path namespace_root: Artifact directory to name in the step.
    :raises PublicationAccessError: Read permission prevents validation.
    :raises PublicationIntegrityError: The recorded publication no longer validates.
    """
    if state not in {"permission_denied", "failed"}:
        return
    detail = as_sentence(error)
    subject = f"Experiment {experiment_name!r}"
    if state == "permission_denied":
        raise PublicationAccessError(
            f"{subject} records a publication that cannot be validated as the current user: "
            f"{detail} Re-read it as the publishing user or restore read permission."
        )
    raise PublicationIntegrityError(
        f"{subject} records a publication that no longer validates: {detail} "
        f"Inspect or restore the generation namespace under {namespace_root} before "
        "running anything over this tree."
    )


@dataclass(frozen=True)
class PublicationPointer:
    """The verdict on an experiment's last-success pointer: ``ok``, ``absent``, ``failed`` or ``permission_denied``."""

    state: PublicationState
    #: The pointer's target, or ``None`` when there is no pointer or it names no generation.
    generation_id: str | None
    #: Path-free diagnostic for ``failed`` and ``permission_denied``.
    error: str | None
    #: Everything the validation read, set exactly when ``state`` is ``ok``.
    validated: ValidatedPublication | None = field(default=None, compare=False, repr=False)


def _resolve_publication_pointer(experiment: Experiment) -> PublicationPointer:
    """Resolve the last-success pointer and validate the generation it names.

    :param Experiment experiment: Experiment whose pointer is resolved.
    :return PublicationPointer: The verdict.
    """
    try:
        path_ops._last_successful_generation_path(experiment).lstat()
    except FileNotFoundError:
        return PublicationPointer(state="absent", generation_id=None, error=None)
    except OSError:
        pass
    try:
        target = _read_pointer_target(experiment)
    except PublicationAccessError as exc:
        return PublicationPointer(state="permission_denied", generation_id=None, error=str(exc))
    if target is None:
        return PublicationPointer(
            state="failed",
            generation_id=None,
            error=(
                f"The last-success pointer for experiment {experiment.experiment!r} is "
                "unreadable, malformed, or does not name a generation this experiment published."
            ),
        )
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
        experiment.experiment, pointer.state, pointer.error, path_ops._experiment_dir(experiment)
    )
    return pointer.validated
