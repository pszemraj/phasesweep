"""Trial and winner evidence validation."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from typing import NoReturn, TypeGuard

import optuna

from phasesweep.config.common import is_sha256_hex
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import (
    TrialEvidenceMissingError,
)
from phasesweep.engine.fingerprints import recorded_gates, recorded_reading
from phasesweep.engine.optuna import taken_from
from phasesweep.engine.paths import _attempt_dir, _experiment_dir, _phase_dir, _trial_dir_reference
from phasesweep.engine.repeats import evidence_members
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_DIR_ATTR,
    Winner,
    _required_trial_dir,
    constraint_attr,
)
from phasesweep.engine.trial_dirs import (
    ProducingAttempt,
    _expected_trial_dir_name,
    _unavailable_trial_directory,
    producing_attempts,
)
from phasesweep.errors import (
    NEW_STUDY_STEP,
    OTHER_FORMAT_STEP,
    OperatorAction,
    as_sentence,
    short_digest,
)
from phasesweep.evidence.baseline import EvidenceBaseline, read_evidence_baseline, trial_read_paths
from phasesweep.evidence.evaluation import (
    EARLIER_FILE_SUFFIX,
    StaleEvidenceError,
    TrialPathError,
    _require_before_next_launch,
    extractor_config_fingerprint,
    resolve_evidence_file,
    retained_evidence_dir,
    retained_evidence_files,
    trial_file,
    written_before_launch,
)
from phasesweep.evidence.mlflow import compile_query as compile_mlflow_query
from phasesweep.evidence.models import (
    EXTRACTOR_KINDS,
    JsonExtractor,
    WandbExtractor,
    compile_wandb_query,
    is_captured_stream,
    validate_trial_path,
    validate_wandb_capture,
)
from phasesweep.formats import EVIDENCE_PROVENANCE_SCHEMA_VERSION, TRAINER_INPUT_SCHEMA_VERSION
from phasesweep.runtime.commands import TRAINER_INPUTS
from phasesweep.runtime.files import (
    file_sha256,
    fsync_directory,
)
from phasesweep.runtime.json import JsonObject, RecordFormatError, number_or_none, versioned_object
from phasesweep.runtime.process import (
    read_attempt_lifecycle,
)
from phasesweep.runtime.terminal import REPORT_LOGGER, plural

report = logging.getLogger(REPORT_LOGGER)


def _selection_candidate_identity(trial: optuna.trial.FrozenTrial) -> tuple[str, str] | None:
    """Return the attempt identity of a COMPLETE trial with a finite value, ignoring bounds.

    :param optuna.trial.FrozenTrial trial: Persisted trial to classify.
    :return tuple[str, str] | None: ``(generation_id, attempt_id)`` for a
        selection-eligible trial, ``None`` for one that can never win.
    """
    if trial.state != optuna.trial.TrialState.COMPLETE:
        return None
    if trial.value is None or not math.isfinite(trial.value):
        return None
    generation_id = trial.user_attrs.get(GENERATION_ID_ATTR)
    attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if not isinstance(generation_id, str) or not generation_id:
        return None
    if not isinstance(attempt_id, str) or not attempt_id:
        return None
    return generation_id, attempt_id


def _trial_objective_provenance(trial: optuna.trial.FrozenTrial) -> JsonObject:
    """Decode a trial's frozen objective-evidence provenance record.

    :param optuna.trial.FrozenTrial trial: Trial whose provenance attr is read.
    :return JsonObject: The parsed record.
    :raises TrialEvidenceMissingError: The record is absent, corrupt, or has an
        unsupported shape.
    """
    if OBJECTIVE_PROVENANCE_ATTR not in trial.user_attrs:
        raise TrialEvidenceMissingError(
            f"Trial {trial.number} has no {OBJECTIVE_PROVENANCE_ATTR!r} evidence."
        )
    raw = trial.user_attrs[OBJECTIVE_PROVENANCE_ATTR]
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else None
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, dict):
        raise TrialEvidenceMissingError(
            f"Trial {trial.number} has malformed {OBJECTIVE_PROVENANCE_ATTR!r} evidence."
        )
    _validate_objective_provenance(parsed, subject=f"Trial {trial.number}")
    return parsed


def _file_evidence_fields(source: Mapping[str, object]) -> tuple[str, str, int]:
    """Decode the provenance fields that identify exact scalar evidence bytes.

    :param Mapping[str, object] source: Recorded local file evidence.
    :raises ValueError: A path, digest or size is missing or invalid.
    :return tuple[str, str, int]: Configured path, recorded digest and number of bytes.
    """
    path, digest, size = source.get("path"), source.get("sha256"), source.get("size_bytes")
    if (
        not isinstance(path, str)
        or not path
        or not is_sha256_hex(digest)
        or type(size) is not int
        or size < 0
    ):
        raise ValueError("missing file source path, size, or digest")
    return validate_trial_path(path), digest, size


@dataclass(frozen=True)
class _SharedMeasurement:
    """A file a measured attempt recorded by digest that still refers to a reused trainer directory."""

    attempt_id: str
    path: str
    digest: str
    size: int
    #: The generated input PhaseSweep wrote for the attempt before its trainer started, which
    #: an earlier attempt can never have written.
    trainer_input: bool = False


@dataclass
class _SharedFiles:
    """What the measured attempts that trained in one trainer directory read there."""

    #: Each objective and constraint file and trainer input, as the ledger records it.
    measurements: set[_SharedMeasurement] = field(default_factory=set)
    #: Every measured attempt by ID, with the value files that the JSON gates of every reading
    #: of it read, whatever its verdict; no record holds their digests.
    gate_values: dict[str, set[str]] = field(default_factory=dict)


def _trainer_input_measurement(
    trial: optuna.trial.FrozenTrial, attempt_id: str
) -> _SharedMeasurement | None:
    """Return the generated input an attempt's row records, which a later launch rewrites.

    Its bytes name the tree where it now is, so a launch after a move writes other bytes.

    :param optuna.trial.FrozenTrial trial: A row holding the attempt.
    :param str attempt_id: The attempt.
    :return _SharedMeasurement | None: The input to keep, or ``None`` when the row records none.
    """
    try:
        path, digest, size = _trainer_input_fields(
            trial.user_attrs.get(TRAINER_INPUT_ATTR), subject=f"Trial {trial.number}"
        )
    except TrialEvidenceMissingError:
        return None
    return _SharedMeasurement(attempt_id, path, digest, size, trainer_input=True)


def _measured_files(
    attempt_id: str, provenance: JsonObject | None, observations: Iterable[JsonObject] = ()
) -> set[_SharedMeasurement]:
    """Identify the files a measurement read, including any observations still in memory.

    :param str attempt_id: Attempt that supplied the measurement.
    :param JsonObject | None provenance: Objective and constraint evidence, or None to keep only
        observation sources before the directory's first reuse.
    :param Iterable[JsonObject] observations: Local observation sources, absent from the ledger.
    :return set[_SharedMeasurement]: Sources outside the attempt's own captured streams.
    """
    sources = list(observations)
    if provenance is not None:
        files = provenance.get("local_constraint_files", [])
        objective = provenance["source"]
        assert isinstance(files, list) and isinstance(objective, dict)
        sources.extend(item for item in files if isinstance(item, dict))
        if objective["kind"] == "file":
            sources.append(objective)
    measured = set()
    for source in sources:
        path, digest, size = _file_evidence_fields(source)
        if not is_captured_stream(path):
            measured.add(_SharedMeasurement(attempt_id, path, digest, size))
    return measured


def _shared_measurements(studies: Iterable[optuna.Study]) -> dict[str, _SharedFiles]:
    """Index what measured attempts read from directories a later launch or prune may change.

    Once one reading measured an attempt, the gates of every reading of it count: a reading that failed it on one gate still passed it on the files of the others.

    :param Iterable[optuna.Study] studies: Studies including the phases that took these measurements.
    :return dict[str, _SharedFiles]: The files by the original trainer directory's phase and name.
    """
    by_directory: dict[str, _SharedFiles] = {}
    gated: dict[tuple[str, str], set[str]] = {}
    for study in studies:
        gate_values = {
            path.relative
            for path in trial_read_paths(recorded_gates(recorded_reading(study)))
            if path.kind == "value"
        }
        for trial in study.get_trials(deepcopy=False):
            attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
            if not trial.state.is_finished() or not isinstance(attempt_id, str):
                continue
            try:
                directory = _trial_dir_reference(_required_trial_dir(trial))
            except ValueError:
                continue
            read = gated.setdefault((directory, attempt_id), set())
            read.update(gate_values)
            if _selection_candidate_identity(trial) is None:
                continue
            shared = by_directory.setdefault(directory, _SharedFiles())
            shared.gate_values[attempt_id] = read
            if (trainer_input := _trainer_input_measurement(trial, attempt_id)) is not None:
                shared.measurements.add(trainer_input)
            try:
                provenance = _trial_objective_provenance(trial)
            except (TrialEvidenceMissingError, ValueError):
                continue
            shared.measurements.update(_measured_files(attempt_id, provenance))
    return by_directory


def _preserve_shared_measurements(
    trial_dir: Path, measurements: Collection[_SharedMeasurement]
) -> None:
    """Copy measured files that still match their digest into their attempts' retained evidence.

    :param Path trial_dir: Directory the trainer will reuse.
    :param Collection[_SharedMeasurement] measurements: Measurements at risk from writes here.
    :raises TrialEvidenceMissingError: The launch baseline needed for attribution is unreadable.
    :raises OSError: A source could not be inspected, or matching bytes could not be retained.
    """
    for measurement in measurements:
        attempt_dir = _attempt_dir(trial_dir.parent, measurement.attempt_id)
        retained = retained_evidence_files(attempt_dir, measurement.path).get(measurement.digest)
        if retained is not None and file_sha256(retained) == measurement.digest:
            continue
        try:
            original = trial_file(trial_dir, attempt_dir, measurement.path)
            info = original.stat()
            if not S_ISREG(info.st_mode) or info.st_size != measurement.size:
                continue
            source = original.open("rb")
        except (FileNotFoundError, TrialPathError):
            continue
        staged = None
        with source:
            directory = retained_evidence_dir(attempt_dir, measurement.path)
            name = measurement.digest
            if not measurement.trainer_input:
                try:
                    baseline = read_evidence_baseline(attempt_dir)
                except ValueError as exc:
                    raise TrialEvidenceMissingError(str(exc)) from exc
                if written_before_launch(
                    trial_dir, attempt_dir, baseline, measurement.path, original
                ):
                    name += EARLIER_FILE_SUFFIX
            destination = trial_file(
                attempt_dir,
                attempt_dir,
                (retained or directory / name).relative_to(attempt_dir),
            )
            directory.mkdir(parents=True, exist_ok=True)
            prefix = f".capture-{measurement.digest}-"
            # Reruns of this directory are serialized. A killed run can leave its stage behind.
            for abandoned in directory.glob(f"{prefix}*"):
                abandoned.unlink()
            try:
                with NamedTemporaryFile(dir=directory, prefix=prefix, delete=False) as handle:
                    staged = Path(handle.name)
                    shutil.copyfileobj(source, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                if file_sha256(staged) == measurement.digest:
                    staged.replace(destination)
                    fsync_directory(directory)
                    fsync_directory(directory.parent)
                    fsync_directory(attempt_dir)
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)


def _preserve_attempt_files(
    trial_dir: Path,
    attempt_id: str,
    paths: Iterable[str],
    next_launch: EvidenceBaseline | str | None,
) -> list[Path]:
    """Copy into an attempt's retained evidence each value file a re-read of it would read here now.

    No record holds these files' digests, so a file counts as the attempt's by the rule its
    re-read applies: the next launch in the directory left it as its baseline stamped it, or
    no launch followed. A file a retained copy already supplies keeps that copy.

    :param Path trial_dir: The trainer directory the attempt trained in.
    :param str attempt_id: The measured attempt.
    :param Iterable[str] paths: Configured value paths a reading of the attempt reads.
    :param EvidenceBaseline | str | None next_launch: What the first later launch in the
        directory recorded (:func:`phasesweep.engine.trial_dirs.next_launch_after`).
    :raises TrialPathError: A retained copy of a path is unusable.
    :raises TrialEvidenceMissingError: The launch baseline needed for attribution is unreadable.
    :raises OSError: A file could not be inspected or copied.
    :return list[Path]: The files that changed while being copied, which no copy holds.
    """
    attempt_dir = _attempt_dir(trial_dir.parent, attempt_id)
    changed: list[Path] = []
    for relative in sorted(set(paths)):
        try:
            source = trial_file(trial_dir, attempt_dir, relative)
        except TrialPathError:
            continue
        if not source.is_file():
            continue
        digest = file_sha256(source)
        # A reader takes the one copy a path has, so another retained copy wins.
        if retained_evidence_files(attempt_dir, relative).keys() - {digest}:
            # The retained version is authoritative only while it is readable and intact.
            resolve_evidence_file(trial_dir, attempt_dir, relative)
            continue
        try:
            _require_before_next_launch(next_launch, trial_dir, relative, source)
        except StaleEvidenceError:
            continue
        measurement = _SharedMeasurement(attempt_id, relative, digest, source.stat().st_size)
        _preserve_shared_measurements(trial_dir, [measurement])
        if digest not in retained_evidence_files(attempt_dir, relative):
            changed.append(source)
    return changed


def _validate_objective_provenance(provenance: Mapping[str, object], *, subject: str) -> None:
    """Require a present objective record to retain its source binding.

    :param Mapping[str, object] provenance: Parsed trial or winner provenance.
    :param str subject: Trial or winner label for the diagnostic.
    :raises TrialEvidenceMissingError: The record is incomplete or malformed.
    """

    def fail(reason: str) -> NoReturn:
        """Raise a standardized malformed-provenance error.

        :raises TrialEvidenceMissingError: Always, naming ``subject`` and ``reason``.
        """
        raise TrialEvidenceMissingError(
            f"{subject} has malformed {OBJECTIVE_PROVENANCE_ATTR!r} evidence ({reason})."
        )

    try:
        versioned_object(
            provenance,
            record=f"{subject} has {OBJECTIVE_PROVENANCE_ATTR!r} evidence that",
            version=EVIDENCE_PROVENANCE_SCHEMA_VERSION,
        )
    except RecordFormatError as exc:
        raise TrialEvidenceMissingError(
            f"{exc}.",
            action=OperatorAction.FRESH_NAMESPACE,
            # The evidence is a trial attribute, so it stays in an explicit ledger.
            remediation=OTHER_FORMAT_STEP,
            other_format=True,
        ) from exc
    except ValueError as exc:
        fail(str(exc))
    extractor = provenance.get("extractor")
    if not isinstance(extractor, Mapping):
        fail("missing extractor identity")
    kind = extractor.get("kind")
    if kind not in EXTRACTOR_KINDS or not is_sha256_hex(extractor.get("config_sha256")):
        fail("invalid extractor identity")
    if not isinstance(provenance.get("recorded_at"), str) or not provenance["recorded_at"]:
        fail("missing capture time")
    source = provenance.get("source")
    if not isinstance(source, Mapping):
        fail("missing source")
    constraint_files = provenance.get("local_constraint_files", [])
    if not isinstance(constraint_files, list):
        fail("invalid local constraint files")
    for file in constraint_files:
        if not isinstance(file, Mapping):
            fail("invalid local constraint file")
        try:
            _file_evidence_fields(file)
        except ValueError as exc:
            fail(f"invalid local constraint file: {exc}")
    capture = provenance.get("remote_capture")
    if isinstance(capture, Mapping) and capture.get("kind") == "mlflow":
        from phasesweep.evidence.mlflow import validate_capture

        try:
            validate_capture(capture)
        except (ValueError, KeyError, TypeError) as exc:
            fail(f"invalid MLflow capture: {exc}")
    elif capture is not None:
        try:
            validate_wandb_capture(capture)
        except ValueError as exc:
            fail(str(exc))
    if kind == "mlflow":
        if (
            source.get("kind") != "mlflow"
            or not isinstance(capture, Mapping)
            or capture.get("kind") != "mlflow"
        ):
            fail("MLflow objective has no native capture")
        point = capture["observations"].get(source.get("selection"))
        evaluation = source.get("evaluation")
        if (
            not isinstance(point, Mapping)
            or not isinstance(evaluation, Mapping)
            or evaluation.get("progress") != {"axis": "step", "value": point["step"]}
            or evaluation.get("timestamp") != point["timestamp"]
        ):
            fail("MLflow objective has no matching native position")
        return
    if kind == "wandb":
        if source.get("kind") != "wandb" or not isinstance(capture, Mapping):
            fail("W&B objective has no remote capture")
        key = source.get("metric_key")
        if not isinstance(key, str) or not key or key not in capture["values"]:
            fail("W&B objective has no captured metric key")
        evaluation = source.get("evaluation")
        progress = evaluation.get("progress") if isinstance(evaluation, Mapping) else None
        if not _valid_progress_record(progress, nullable=True):
            fail("W&B objective has no evaluation-axis record")
        return
    if source.get("kind") != "file":
        fail("missing file source")
    try:
        _file_evidence_fields(source)
    except ValueError as exc:
        fail(str(exc))
    if kind == "json_envelope":
        evaluation = source.get("evaluation")
        if (
            not isinstance(evaluation, Mapping)
            or not isinstance(evaluation.get("checkpoint"), str)
            or not evaluation["checkpoint"]
            or type(evaluation.get("step")) is not int
            or evaluation["step"] < 0
        ):
            fail("envelope objective has no evaluation checkpoint or step")
        if not _valid_progress_record(evaluation.get("progress"), nullable=False):
            fail("envelope objective has no evaluation-axis position")


def _valid_progress_record(record: object, *, nullable: bool) -> TypeGuard[Mapping[str, object]]:
    """Check a recorded evaluation-axis position: ``{axis, value}``.

    :param object record: Parsed ``source.evaluation.progress`` record.
    :param bool nullable: Whether ``value`` may be ``None``, meaning the
        source could not say where the objective was measured.
    :return TypeGuard[Mapping[str, object]]: Whether the record names an axis
        and a valid position.
    """
    if not isinstance(record, Mapping) or set(record) != {"axis", "value"}:
        return False
    if not isinstance(record["axis"], str) or not record["axis"]:
        return False
    if record["value"] is None:
        return nullable
    return number_or_none(record["value"], nonnegative=True) is not None


def _verify_objective_source_evidence(
    trial_dir: Path,
    attempt_dir: Path,
    provenance: Mapping[str, object],
    *,
    subject: str,
    verify_digest: bool,
) -> None:
    """Verify the files an objective's provenance records, the objective's source and each constraint file.

    :param Path trial_dir: The trial directory.
    :param Path attempt_dir: The producing attempt's directory.
    :param Mapping[str, object] provenance: Objective provenance that passed ``_validate_objective_provenance``.
    :param str subject: Trial label for a refusal.
    :param bool verify_digest: Also hash each file.
    :raises TrialEvidenceMissingError: A recorded file is missing, unreadable, outside the
        attempt, or no longer the recorded bytes.
    """
    source = provenance["source"]
    constraint_files = provenance.get("local_constraint_files", [])
    assert isinstance(source, Mapping) and isinstance(constraint_files, list)
    recorded = [("objective", source)] if source["kind"] == "file" else []
    recorded += [("constraint", file) for file in constraint_files]
    for role, file in recorded:
        # _validate_objective_provenance refused any path but a trial-relative one.
        path = str(file["path"])
        _verify_recorded_file(
            trial_dir,
            attempt_dir,
            path,
            subject=subject,
            what=f"its {role} evidence in {path!r}",
            size=int(file["size_bytes"]),
            digest=str(file["sha256"]),
            verify_digest=verify_digest,
        )


def _verify_recorded_file(
    trial_dir: Path,
    attempt_dir: Path,
    relative: str,
    *,
    subject: str,
    what: str,
    size: int,
    digest: str,
    verify_digest: bool,
) -> None:
    """Refuse a recorded file that is gone, outside its directory, or no longer as recorded.

    :param Path trial_dir: The trial directory.
    :param Path attempt_dir: The producing attempt's directory.
    :param str relative: The file's configured path.
    :param str subject: Trial label for a refusal.
    :param str what: What the record names, for a refusal.
    :param int size: Recorded size in bytes.
    :param str digest: Recorded SHA-256, which also selects a retained copy.
    :param bool verify_digest: Also hash the file and compare it with ``digest``.
    :raises TrialEvidenceMissingError: The file is missing, not regular, unreadable,
        outside its directory, or of another size or digest.
    """
    try:
        path, _ = resolve_evidence_file(trial_dir, attempt_dir, relative, digest=digest)
    except TrialPathError as exc:
        raise TrialEvidenceMissingError(f"{subject} recorded {what}, but {exc}") from exc
    try:
        info = path.stat()
        if not S_ISREG(info.st_mode):
            raise TrialEvidenceMissingError(
                f"{subject} recorded {what}, but {str(path)!r} is not a regular file."
            )
        if info.st_size != size:
            raise TrialEvidenceMissingError(
                f"{subject} recorded {what} as {size} bytes, but that file is now "
                f"{info.st_size} bytes at {str(path)!r}."
            )
        actual_digest = file_sha256(path) if verify_digest else digest
    except OSError as exc:
        raise TrialEvidenceMissingError(
            f"{subject} recorded {what}, which is missing or unreadable at {str(path)!r}."
        ) from exc
    if actual_digest != digest:
        raise TrialEvidenceMissingError(
            f"{subject} recorded {what} with sha256 {short_digest(digest)}, but that file now "
            f"hashes to {short_digest(actual_digest)} at {str(path)!r}: its bytes have changed."
        )


def _trainer_input_fields(record: object, *, subject: str) -> tuple[str, str, int]:
    """Decode the generated input a trial recorded: its file name, digest and size.

    :param object record: Raw ``TRAINER_INPUT_ATTR`` Optuna user attribute.
    :param str subject: Trial label for a refusal.
    :raises TrialEvidenceMissingError: The record is absent or malformed.
    :return tuple[str, str, int]: The file name in the trial directory, its digest and size.
    """
    try:
        record = versioned_object(
            record,
            record=f"its {TRAINER_INPUT_ATTR!r} record",
            version=TRAINER_INPUT_SCHEMA_VERSION,
        )
    except ValueError as exc:
        raise TrialEvidenceMissingError(
            f"{subject} cannot verify its historical trainer input: {exc}."
        ) from exc
    input_format = record.get("format")
    filename = record.get("filename")
    spec = TRAINER_INPUTS.get(input_format) if isinstance(input_format, str) else None
    if spec is None or filename != spec.filename:
        raise TrialEvidenceMissingError(
            f"{subject} has a malformed or unsupported {TRAINER_INPUT_ATTR!r} record "
            f"{dict(record)!r}, so its historical trainer input cannot be located safely."
        )
    recorded_size = record.get("size_bytes")
    recorded_digest = record.get("sha256")
    if type(recorded_size) is not int or recorded_size < 0 or not is_sha256_hex(recorded_digest):
        raise TrialEvidenceMissingError(
            f"{subject} has an invalid size or content identity in its "
            f"{TRAINER_INPUT_ATTR!r} record."
        )
    return spec.filename, recorded_digest, recorded_size


def _verify_trainer_input_evidence(
    trial_dir: Path,
    attempt_dir: Path,
    record: object,
    *,
    subject: str,
) -> None:
    """Verify the generated input a trial recorded, independently of the current config.

    A later launch in a reused directory rewrites the file, so the attempt's retained copy,
    kept before that launch, is the one verified then.

    :param Path trial_dir: The trial directory.
    :param Path attempt_dir: The producing attempt's directory.
    :param object record: Raw ``TRAINER_INPUT_ATTR`` Optuna user attribute.
    :param str subject: Trial label for a refusal.
    :raises TrialEvidenceMissingError: The record is absent or malformed, or the file is
        missing, outside the trial, or changed.
    """
    filename, digest, size = _trainer_input_fields(record, subject=subject)
    _verify_recorded_file(
        trial_dir,
        attempt_dir,
        filename,
        subject=subject,
        what=f"trainer input {filename!r}",
        size=size,
        digest=digest,
        verify_digest=True,
    )


class _EvidenceVerification:
    """Phase evidence bindings shared by all trial-directory checks."""

    def __init__(self, experiment: Experiment, phase: Phase) -> None:
        """Compile the exposed phase's evidence requirements.

        :param Experiment experiment: Configured primary extractor and remote target.
        :param Phase phase: Exposed phase supplying its constraint and gate requirements.
        """
        self.constraint_names = [constraint.name for constraint in experiment.constraints]
        self.extractor = experiment.metric.extractor
        self.wandb_query = compile_wandb_query(experiment, phase.gates)
        self.mlflow_query = compile_mlflow_query(experiment, phase.gates)

    def verify_trial(
        self,
        trial: optuna.trial.FrozenTrial,
        trial_dir: Path,
        generation_id: str,
        attempt_id: str,
        metric: float,
        *,
        subject: str,
        verify_digest: bool,
    ) -> None:
        """Verify a ledger measurement against the attempt's retained evidence.

        :param optuna.trial.FrozenTrial trial: Trial holding the input, provenance and constraints.
        :param Path trial_dir: Trial directory the producing attempt ran in.
        :param str generation_id: Generation that owns the attempt.
        :param str attempt_id: Attempt whose evidence is required.
        :param float metric: Recorded objective.
        :param str subject: Trial description for a refusal.
        :param bool verify_digest: Whether to hash the primary objective file.
        :raises TrialEvidenceMissingError: Evidence for the measurement is absent or changed.
        """
        _verify_trial_evidence_dir(
            trial_dir,
            subject=subject,
            generation_id=generation_id,
            attempt_id=attempt_id,
            provenance=_trial_objective_provenance(trial),
            trainer_input=trial.user_attrs.get(TRAINER_INPUT_ATTR),
            verify_objective_digest=verify_digest,
            verification=self,
            metric_value=metric,
            constraints={
                name: trial.user_attrs.get(constraint_attr(name)) for name in self.constraint_names
            },
        )


def _verify_trial_evidence_dir(
    trial_dir: Path,
    *,
    subject: str,
    generation_id: str,
    attempt_id: str,
    provenance: Mapping[str, object],
    trainer_input: object,
    verify_objective_digest: bool,
    verification: _EvidenceVerification,
    metric_value: float,
    constraints: Mapping[str, object],
) -> None:
    """Require a trial's directories, recorded artifacts and evidence to match its record.

    A lifecycle record's state is not checked: completed trials may still read ``launching``.

    :param Path trial_dir: Translated trial directory the attempt ran in.
    :param str subject: Caller-built label naming the study, phase, and trial.
    :param str generation_id: Producing generation that owns the attempt.
    :param str attempt_id: Attempt identity the lifecycle record must belong to.
    :param Mapping[str, object] provenance: Objective provenance already validated by
        ``_validate_objective_provenance``.
    :param object trainer_input: Versioned historical generated-input record.
    :param bool verify_objective_digest: Re-hash the objective source and constraint files as well.
    :param _EvidenceVerification verification: Phase evidence bindings.
    :param float metric_value: Selected scalar recorded by the study or winner.
    :param Mapping[str, object] constraints: Saved constraint measurements.
    :raises TrialEvidenceMissingError: The directory, an audit artifact, the
        generated trainer input, or recorded objective source is missing,
        foreign, or altered.
    """
    attempt_dir = _attempt_dir(trial_dir.parent, attempt_id)
    for directory in (trial_dir, attempt_dir):
        if not directory.is_dir():
            raise TrialEvidenceMissingError(
                f"{subject} has no evidence directory at {str(directory)!r}.",
                remediation=f"Restore {directory}.",
            )
    try:
        lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_id)
    except ValueError as exc:
        raise TrialEvidenceMissingError(
            f"{subject} has an attempt lifecycle record that is malformed or belongs to "
            f"another attempt ({exc})."
        ) from exc
    if lifecycle is None:
        raise TrialEvidenceMissingError(f"{subject} has no attempt lifecycle record.")
    # The resolved overrides are the trial's input; the command is the attempt's own record.
    for directory, filename in (
        (trial_dir, "overrides_resolved.json"),
        (attempt_dir, "command.txt"),
    ):
        if not (directory / filename).is_file():
            raise TrialEvidenceMissingError(
                f"{subject} is missing its {filename!r} audit artifact under {str(directory)!r}."
            )
    _verify_trainer_input_evidence(trial_dir, attempt_dir, trainer_input, subject=subject)
    _verify_objective_source_evidence(
        trial_dir,
        attempt_dir,
        provenance,
        subject=subject,
        verify_digest=verify_objective_digest,
    )
    recorded_extractor = provenance["extractor"]
    source = provenance["source"]
    capture = provenance.get("remote_capture")
    # The caller's provenance validation and the trainer-input verification above refused every
    # other shape of these records.
    assert isinstance(trainer_input, Mapping)
    assert isinstance(recorded_extractor, Mapping) and isinstance(source, Mapping)
    assert capture is None or isinstance(capture, Mapping)
    if recorded_extractor["kind"] != verification.extractor.type or recorded_extractor[
        "config_sha256"
    ] != extractor_config_fingerprint(verification.extractor):
        raise TrialEvidenceMissingError(
            f"{subject} objective evidence no longer matches its configured extractor.",
            action=OperatorAction.FRESH_NAMESPACE,
            remediation=NEW_STUDY_STEP,
        )
    # A capture's identity is the attempt's own run, also when an earlier run supplied it.
    if capture is not None and capture.get("kind") == "wandb" and capture["run_id"] != attempt_id:
        raise TrialEvidenceMissingError(f"{subject} W&B capture belongs to another attempt.")
    if verification.wandb_query is not None:
        try:
            destination = read_evidence_baseline(attempt_dir).wandb_destination
        except ValueError as exc:
            raise TrialEvidenceMissingError(
                f"{subject} has no usable W&B launch binding: {exc}"
            ) from exc
        # A row taken from a parent whose gates include the phase's read the parent's other
        # gates too (`measured_inheritance`), so the capture holds at least the phase's.
        gate_keys = None if capture is None else capture.get("gate_keys")
        if (
            capture is None
            or capture.get("kind") != "wandb"
            or destination is None
            or any(capture.get(field) != value for field, value in destination._asdict().items())
            or set(capture["values"]) != set(verification.wandb_query.numeric_keys)
            or capture.get("constraint_keys") != dict(verification.wandb_query.constraint_keys)
            or capture.get("merged_keys") != list(verification.wandb_query.merged_keys)
            or not isinstance(gate_keys, Mapping)
            or any(
                gate_keys.get(identity) != list(keys)
                for identity, keys in verification.wandb_query.gate_keys
            )
            or any(
                capture["values"].get(key) != constraints.get(name)
                for name, key in verification.wandb_query.constraint_keys
            )
            or not set(verification.wandb_query.presence_keys).issubset(capture["present_keys"])
        ):
            raise TrialEvidenceMissingError(
                f"{subject} W&B capture disagrees with its shared constraint/gate evidence."
            )
    elif verification.mlflow_query is not None:
        from phasesweep.evidence.mlflow import observation_id, parse_query, query_covers
        from phasesweep.evidence.models import MlflowExtractor
        from phasesweep.tracking.records import validate_binding
        from phasesweep.tracking.session import (
            BINDING_FILE,
            attempt_tracking_dir,
            read_attempt_binding,
            read_binding,
        )

        tracking_dir = attempt_tracking_dir(trial_dir.parent.parent, generation_id, attempt_id)
        try:
            if (tracking_dir / BINDING_FILE).is_file():
                binding = read_attempt_binding(
                    tracking_dir,
                    generation_id=generation_id,
                    attempt_id=attempt_id,
                    overrides_sha256=trainer_input["sha256"],
                )
            else:
                # A trainer-owned rerun that bound no run is scored from one of its trial's
                # earlier runs, which must still be the one that attempt bound. That run's
                # input digest covers ``{trial_dir}`` where the tree then was, so it is the
                # binding's own record, not this attempt's digest, that it must match.
                if not isinstance(capture, Mapping):
                    raise ValueError("it bound no run and has no MLflow capture")
                binding = validate_binding(capture["binding"])
                standing_in = attempt_tracking_dir(
                    trial_dir.parent.parent, binding["generation_id"], binding["attempt_id"]
                )
                if read_binding(standing_in) != binding:
                    raise ValueError("the earlier run it was scored from is not its trial's")
            # The bound run, not the configured address or run_mode, is the evidence's source;
            # the launch-time target check holds the address to the tree's runs. A row taken
            # from a parent whose gates include the phase's read the parent's other gates too.
            if (
                capture is None
                or capture.get("kind") != "mlflow"
                or capture["binding"] != binding
                or not query_covers(parse_query(capture["query"]), verification.mlflow_query)
            ):
                raise ValueError("binding or shared query differs")
            # The merged history's earlier runs must still be the ones their attempts bound.
            for prior in capture["earlier_bindings"]:
                prior_dir = attempt_tracking_dir(
                    trial_dir.parent.parent, prior["generation_id"], prior["attempt_id"]
                )
                if read_binding(prior_dir) != prior:
                    raise ValueError(f"earlier attempt {prior['attempt_id']}'s binding differs")
            for name, specification in verification.mlflow_query["constraints"].items():
                point = capture["observations"][
                    observation_id(MlflowExtractor.model_validate(specification))
                ]
                if point["value"] != constraints.get(name):
                    raise ValueError("constraint selection differs")
            spec = MlflowExtractor.model_validate(verification.mlflow_query["objective"])
            identity = observation_id(spec)
            if (
                capture["observations"][identity]["value"] != metric_value
                or source.get("selection") != identity
                or source.get("metric_key") != spec.metric_key
            ):
                raise ValueError("objective selection differs")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TrialEvidenceMissingError(
                f"{subject} MLflow evidence disagrees with its bound attempt: {as_sentence(exc)}"
            ) from exc
    if isinstance(verification.extractor, WandbExtractor) and (
        capture is None
        or source.get("metric_key") != verification.extractor.metric_key
        or source["evaluation"]["progress"]["axis"] != verification.extractor.evaluation_axis
        or capture["values"].get(verification.extractor.metric_key) != metric_value
    ):
        raise TrialEvidenceMissingError(
            f"{subject} W&B evidence disagrees with its configured source or selected scalar."
        )
    if isinstance(verification.extractor, JsonExtractor) and (
        source.get("path") != verification.extractor.path
        or source.get("key") != verification.extractor.key
    ):
        raise TrialEvidenceMissingError(
            f"{subject} JSON evidence disagrees with its configured path/key."
        )


def pruned_trials_note(numbers: Sequence[int]) -> str:
    """Say which finished trials have no directory and that they keep their ranking.

    :param Sequence[int] numbers: Trial numbers whose directory is gone, ascending; not empty.
    :return str: One line for the phase's note, such as ``1 finished trial has no directory
        (trial 0); it ranks by its recorded value``.
    """
    if len(numbers) == 1:
        return f"1 finished trial has no directory (trial {numbers[0]}); it ranks by its recorded value"
    listed = ", ".join(str(number) for number in numbers)
    return (
        f"{plural(len(numbers), 'finished trial')} have no directory (trials {listed}); "
        "they rank by their recorded values"
    )


def _selection_evidence(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    *,
    siblings: Sequence[optuna.Study] | None = None,
) -> tuple[int, ...]:
    """Verify the evidence of every trial that could win a phase's selection.

    A candidate whose directory is gone keeps its recorded value and rank; only the trial
    the ranking selects must still have its directory.

    :param Experiment experiment: Parsed experiment naming the artifact tree.
    :param Phase phase: The phase the study belongs to.
    :param optuna.Study study: The phase study a run would select from.
    :param Sequence[optuna.Study] | None siblings: The phase's other studies, given for a projection held in memory apart from them, so a trial it carried under a new number resolves to the attempt that opened its directory; defaults to the studies stored beside ``study`` (:func:`~phasesweep.engine.ledger.phase_studies_for`).
    :raises TrialEvidenceMissingError: A selection-eligible trial records an unusable trial
        directory name; its directory exists but its attempt records, audit artifacts,
        generated trainer input, or recorded objective source are no longer in this tree; or
        the trial the ranking selects (any member of its group, with ``repeats``) has no
        directory.
    :raises PhaseSweepError: A trial directory's path could not be inspected.
    :return tuple[int, ...]: The candidates whose directory is gone, ascending.
    """
    from phasesweep.engine.ledger import phase_studies_for

    root = _experiment_dir(experiment)
    verification = _EvidenceVerification(experiment, phase)
    trials = {trial.number: trial for trial in study.get_trials(deepcopy=False)}
    pruned: dict[int, Path] = {}
    attempts: dict[str, ProducingAttempt] | None = None
    for trial in trials.values():
        identity = _selection_candidate_identity(trial)
        if identity is None:
            continue
        generation_id, attempt_id = identity
        assert trial.value is not None
        subject = (
            f"Study {study.study_name!r} phase {phase.name!r} trial {trial.number} "
            "is eligible to win selection but"
        )
        try:
            recorded_dir = _required_trial_dir(trial)
        except ValueError:
            raise TrialEvidenceMissingError(
                f"{subject} records an invalid {TRIAL_DIR_ATTR!r} user attribute "
                f"{trial.user_attrs.get(TRIAL_DIR_ATTR)!r}, so its evidence cannot be "
                "located."
            ) from None
        recorded = recorded_dir.name
        # The directory must name its own opener, even after a fresh-directory rerun. The phase
        # that trained a taken row checked that before its winner lent it.
        taken = taken_from(trial) is not None
        expected_name = recorded if taken else _expected_trial_dir_name(trials, trial)
        if expected_name != recorded:
            if attempts is None:
                studies = phase_studies_for(study) if siblings is None else (*siblings, study)
                attempts = producing_attempts(studies, root=root)
            expected_name = _expected_trial_dir_name(trials, trial, attempts=attempts)
        if expected_name != recorded:
            raise TrialEvidenceMissingError(
                f"{subject} records evidence directory {recorded!r}, which does "
                f"not name the attempt that opened it (expected {expected_name!r})."
            )
        # A taken row's directory is under the parent phase that trained it.
        trial_dir = _phase_dir(experiment, recorded_dir.parent.name) / expected_name
        if _unavailable_trial_directory(trial_dir) is not None:
            pruned[trial.number] = trial_dir
            continue
        verification.verify_trial(
            trial,
            trial_dir,
            generation_id,
            attempt_id,
            float(trial.value),
            subject=subject,
            verify_digest=False,
        )
    if not pruned:
        return ()
    from phasesweep.engine.selection import rank_study

    # Only the trial the ranking selects needs its directory.
    for member, _ in rank_study(study, experiment, phase).members:
        gone = pruned.get(member.number)
        if gone is not None:
            raise TrialEvidenceMissingError(
                f"Study {study.study_name!r} phase {phase.name!r} would select trial "
                f"{member.number}, whose directory {str(gone)!r} is gone; only a "
                "winner needs its directory.",
                remediation=(
                    f"Restore {gone} if it was moved. `prune` deletes for good: if an edited "
                    "bound, constraint, metric or gate made this trial the selection, undo that "
                    f"edit. Otherwise rename phase {phase.name!r} to retrain its trials "
                    "in a new study (later phases keep theirs if it selects the same values)."
                ),
            )
    return tuple(sorted(pruned))


def _validate_selection_evidence(
    experiment: Experiment,
    studies: Mapping[str, optuna.Study],
    *,
    note_pruned: bool,
    siblings: Mapping[str, Sequence[optuna.Study]] | None = None,
) -> None:
    """Require on-disk evidence for the trials that could win, optionally noting pruned ones.

    A run and its dry run check a phase's study before any phase starts and again inside the
    phase, so only the phase's own check notes what has no directory, once per command.

    :param Experiment experiment: Parsed experiment naming the artifact tree.
    :param Mapping[str, optuna.Study] studies: Phase studies a run would select from, keyed by
        phase name.
    :param bool note_pruned: Log each phase's :func:`pruned_trials_note`; set only by the
        phase's own check.
    :param Mapping[str, Sequence[optuna.Study]] | None siblings: Each projected phase's other studies, keyed by phase name (:func:`_selection_evidence`), defaults to none.
    :raises TrialEvidenceMissingError: A candidate's evidence is present but no longer the
        recorded evidence, or the trial a phase would select has no directory.
    :raises PhaseSweepError: A trial directory's path could not be inspected.
    """
    for phase_name, study in studies.items():
        pruned = _selection_evidence(
            experiment,
            experiment.phase(phase_name),
            study,
            siblings=None if siblings is None else siblings.get(phase_name),
        )
        if pruned and note_pruned:
            report.info("%s  %s", phase_name, pruned_trials_note(pruned))


def _verify_winner_evidence(
    experiment: Experiment,
    phase: Phase,
    winner: Winner,
) -> None:
    """Digest-verify a selected or carried winner against each member's own evidence.

    :param Experiment experiment: Parsed experiment naming the artifact tree.
    :param Phase phase: Phase whose winner is selected or carried into the publication.
    :param Winner winner: Fresh selection or authenticated carried winner.
    :raises TrialEvidenceMissingError: The evidence directory, audit artifacts,
        generated trainer input, or objective source of the winner or of any
        member of its group are missing, foreign, or altered.
    """
    if (source := winner.source) is not None:
        phase_name = source.phase
        subject = f"Skipped phase {phase.name!r} winner source phase {phase_name!r} trial"
    else:
        phase_name = phase.name
        label = "winner trial" if winner.repeats is None else "winner group member trial"
        subject = f"Phase {phase_name!r} {label}"
    verification = _EvidenceVerification(experiment, phase)
    for member in evidence_members(winner):
        member_subject = (
            f"{subject} {member.trial_number} "
            f"(generation {member.generation_id!r}, attempt {member.attempt_id!r})"
        )
        _validate_objective_provenance(member.objective_provenance, subject=member_subject)
        _verify_trial_evidence_dir(
            _experiment_dir(experiment) / member.trial_dir,
            subject=member_subject,
            generation_id=member.generation_id,
            attempt_id=member.attempt_id,
            provenance=member.objective_provenance,
            trainer_input=member.trainer_input,
            verify_objective_digest=True,
            verification=verification,
            metric_value=member.metric,
            constraints=member.constraints,
        )
