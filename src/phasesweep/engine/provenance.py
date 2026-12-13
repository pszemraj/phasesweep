"""Generation configuration snapshots and reproducibility provenance."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypeAlias

import yaml

import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.paths as path_ops
from phasesweep._metadata import __version__
from phasesweep.config.common import VisibleParamsPolicy
from phasesweep.config.io import load_experiment_snapshot
from phasesweep.config.models import Experiment
from phasesweep.engine.code_state import CodeState, checked_code_state
from phasesweep.engine.errors import WinnerIntegrityError
from phasesweep.engine.state import GENERATION_CONFIG_SNAPSHOT_FILENAME
from phasesweep.formats import (
    EXPERIMENT_FINGERPRINT_SCHEMA_VERSION,
    FINGERPRINT_SCHEMA_VERSION,
    GENERATION_SUMMARY_SCHEMA_VERSION,
    REPRODUCIBILITY_SCHEMA_VERSION,
    STUDY_SCHEMA_VERSION,
)
from phasesweep.runtime.files import atomic_write_text, file_sha256, private_atomic_write_text
from phasesweep.runtime.json import (
    canonical_json_sha256,
    json_object,
    json_required,
    json_text,
    strict_json_loads,
    versioned_object,
)

RevisionRead: TypeAlias = CodeState | Literal["unknown", "unreadable"]
"""What a read of one generation's recorded trainer code state found."""


def _parse_code_revision(record: Mapping[str, object]) -> CodeState | None:
    """Validate the mandatory ``code_revision`` member of a reproducibility record.

    :param Mapping[str, object] record: The decoded ``reproducibility.json``.
    :raises ValueError: The member is absent, or neither ``null`` nor a valid code state.
    :return CodeState | None: The recorded state, or ``None`` when none was readable.
    """
    if "code_revision" not in record:
        raise ValueError("the member is missing")
    raw = record["code_revision"]
    return None if raw is None else checked_code_state(raw)


def _load_generation_experiment(artifact_root: Path, generation_id: str) -> Experiment:
    """Load a generation's configuration snapshot, checked against its reproducibility record.

    :param Path artifact_root: Experiment artifact directory.
    :param str generation_id: Generation to load.
    :raises WinnerIntegrityError: The snapshot or record is absent, unreadable or mismatched.
    :return Experiment: The producing configuration.
    """
    return _load_generation_provenance(artifact_root, generation_id)[0]


def _load_generation_provenance(
    artifact_root: Path, generation_id: str
) -> tuple[Experiment, VisibleParamsPolicy | None]:
    """Load a generation's anchored config and its parameter visibility at launch.

    :param Path artifact_root: Experiment artifact directory.
    :param str generation_id: Generation to load.
    :raises WinnerIntegrityError: The snapshot or provenance is absent, unreadable or invalid.
    :return tuple[Experiment, VisibleParamsPolicy | None]: Producing config and launch policy,
        ``None`` when the invocation had no MCP parameter policy.
    """
    path = path_ops._generation_config_snapshot_path(artifact_root, generation_id)
    record_path = path_ops._generation_reproducibility_path(artifact_root, generation_id)
    try:
        record = versioned_object(
            strict_json_loads(record_path.read_text(encoding="utf-8")),
            record="the record",
            version=REPRODUCIBILITY_SCHEMA_VERSION,
        )
        snapshot = json_object(record.get("config_snapshot"))
        if snapshot["path"] != GENERATION_CONFIG_SNAPSHOT_FILENAME:
            raise ValueError("reproducibility record does not anchor the configuration snapshot")
        visible_params: VisibleParamsPolicy | None
        match record["visible_params_at_launch"]:
            case None:
                visible_params = None
            case "none":
                visible_params = "none"
            case "all":
                visible_params = "all"
            case list() as names:
                visible_params = [
                    json_required(name, str, label="visible_params_at_launch") for name in names
                ]
            case _:
                raise ValueError(
                    "visible_params_at_launch must be null, none, all or a list of names"
                )
        # The snapshot names the workdir its run used, and the trainer directory relative to the
        # directory holding it; the tree may have moved since, so both resolve where it is now.
        experiment = load_experiment_snapshot(
            path,
            json_required(snapshot["sha256"], str, label="sha256"),
            source=str(path),
            config_dir=artifact_root.parent.parent,
        )
        experiment = experiment.model_copy(update={"workdir": str(artifact_root.parent)})
        return experiment, visible_params
    except (KeyError, OSError, ValueError) as exc:
        raise WinnerIntegrityError(
            f"Cannot read configuration snapshot for generation {generation_id!r} at {path}: {exc}"
        ) from exc


def _load_generation_code_revision(artifact_root: Path, generation_id: str) -> RevisionRead:
    """Read the trainer code revision a generation recorded in its reproducibility record.

    :param Path artifact_root: Experiment artifact directory.
    :param str generation_id: Generation to read.
    :return RevisionRead: The revision, ``unknown`` when none was readable when the generation
        ran, or ``unreadable`` when the record is absent, unreadable or malformed.
    """
    record_path = path_ops._generation_reproducibility_path(artifact_root, generation_id)
    try:
        revision = _parse_code_revision(
            versioned_object(
                strict_json_loads(record_path.read_text(encoding="utf-8")),
                record="the record",
                version=REPRODUCIBILITY_SCHEMA_VERSION,
            )
        )
    except (OSError, ValueError):
        return "unreadable"
    return "unknown" if revision is None else revision


def _write_generation_provenance(
    experiment: Experiment,
    generation_id: str,
    *,
    caller_owned_id: bool,
    code_revision: CodeState | None,
    visible_params_at_launch: VisibleParamsPolicy | None = None,
) -> None:
    """Write a claimed generation's config snapshot and reproducibility record.

    The snapshot is owner-only (0600) because its configured environment may hold secrets.

    :param Experiment experiment: Experiment whose configuration is frozen.
    :param str generation_id: Freshly claimed generation to write into.
    :param bool caller_owned_id: Whether the caller supplied ``generation_id``.
    :param CodeState | None code_revision: Trainer code state when the generation was claimed,
        or ``None`` outside a git work tree or when git failed.
    :param VisibleParamsPolicy | None visible_params_at_launch: MCP launch policy, or ``None``
        for an invocation without an MCP parameter policy.
    :raises OSError: Either file could not be written.
    :raises yaml.YAMLError: The config could not be serialized.
    """
    artifact_root = path_ops._experiment_dir(experiment)
    snapshot_path = path_ops._generation_config_snapshot_path(artifact_root, generation_id)
    snapshot = experiment.model_dump(mode="json")
    # The study identity's name for the trainer directory, which the directory holding the
    # workdir anchors when it is relative (``fingerprints._trainer_directory_identity``).
    snapshot["execution"]["cwd"] = fingerprint_ops._execution_identity(experiment)["cwd"]
    private_atomic_write_text(
        snapshot_path,
        yaml.safe_dump(snapshot, sort_keys=False),
        private_dir=False,
    )
    reproducibility_path = path_ops._generation_reproducibility_path(artifact_root, generation_id)
    payload = {
        "schema_version": REPRODUCIBILITY_SCHEMA_VERSION,
        "experiment": experiment.experiment,
        "generation_id": generation_id,
        "generation_id_source": "caller" if caller_owned_id else "engine",
        "visible_params_at_launch": visible_params_at_launch,
        "phasesweep_version": __version__,
        "schema_versions": {
            "reproducibility": REPRODUCIBILITY_SCHEMA_VERSION,
            "generation_summary": GENERATION_SUMMARY_SCHEMA_VERSION,
            "study_storage": STUDY_SCHEMA_VERSION,
            "experiment_fingerprint": EXPERIMENT_FINGERPRINT_SCHEMA_VERSION,
            "phase_fingerprint": FINGERPRINT_SCHEMA_VERSION,
        },
        "config_fingerprint": fingerprint_ops._experiment_semantic_fingerprint(experiment),
        "phase_config_fingerprints": [
            {
                "name": phase["name"],
                "sha256": canonical_json_sha256(
                    {"fingerprint_schema_version": EXPERIMENT_FINGERPRINT_SCHEMA_VERSION, **phase}
                ),
            }
            for phase in fingerprint_ops._semantic_phase_plan(experiment.phases)
        ],
        "provenance": dict(sorted(experiment.provenance.items())),
        "code_revision": code_revision,
        "config_snapshot": {
            "path": GENERATION_CONFIG_SNAPSHOT_FILENAME,
            "sha256": file_sha256(snapshot_path),
        },
    }
    atomic_write_text(reproducibility_path, json_text(payload, indent=2))
