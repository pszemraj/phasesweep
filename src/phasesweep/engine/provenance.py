"""Generation configuration snapshots and reproducibility provenance."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

import yaml

import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.paths as path_ops
from phasesweep._metadata import __version__
from phasesweep.config.common import VisibleParamsPolicy, is_sha256_hex
from phasesweep.config.io import load_experiment_snapshot
from phasesweep.config.models import Experiment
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

_GIT_COMMAND_TIMEOUT_SECONDS = 10
# SHA-1 repositories name commits with 40 hex digits and SHA-256 repositories with 64.
_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# ``git rev-parse --local-env-vars``: a git hook exports these for its own repository.
_GIT_REPOSITORY_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
        "GIT_OBJECT_DIRECTORY",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_GRAFT_FILE",
        "GIT_INDEX_FILE",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_REPLACE_REF_BASE",
        "GIT_PREFIX",
        "GIT_SHALLOW_FILE",
        "GIT_COMMON_DIR",
    }
)


class CodeRevision(TypedDict):
    """Git revision of the trainer's working directory, as recorded per generation."""

    commit: str
    tree: str
    dirty: bool


RevisionRead: TypeAlias = CodeRevision | Literal["unknown", "unreadable"]
"""What a read of one generation's recorded trainer revision found."""


def _git_stdout(cwd: Path, *args: str) -> str | None:
    """Run one read-only git command in ``cwd`` and return its standard output.

    Standard input is closed because the caller may be a stdio server whose input is a protocol.

    :param Path cwd: Directory to run git in.
    :param str args: Git subcommand and its arguments.
    :return str | None: Standard output, or ``None`` when git fails, times out or exits nonzero.
    """
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env={
                **{k: v for k, v in os.environ.items() if k not in _GIT_REPOSITORY_ENV},
                "GIT_OPTIONAL_LOCKS": "0",
            },
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_GIT_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def _code_revision(cwd: Path, config_file: Path | None = None) -> CodeRevision | None:
    """Read HEAD in ``cwd``, a digest of its file listing, and whether tracked files differ.

    :param Path cwd: Effective trainer working directory.
    :param Path | None config_file: Sweep config left out of ``tree`` and ``dirty``, or ``None``.
    :return CodeRevision | None: The revision, or ``None`` outside a work tree or when git fails.
    """
    head = _git_stdout(cwd, "rev-parse", "HEAD")
    if head is None:
        return None
    commit = head.strip()
    if _GIT_COMMIT_PATTERN.fullmatch(commit) is None:
        return None
    excluded = _work_tree_path(cwd, config_file)
    # --full-tree lists the whole repository, not only the part below cwd.
    listing = _git_stdout(cwd, "ls-tree", "-r", "--full-tree", "-z", "HEAD")
    if listing is None:
        return None
    files = [
        entry for entry in listing.split("\0") if entry and entry.partition("\t")[2] != excluded
    ]
    # An exclude pathspec needs an include beside it; literal keeps glob characters in the
    # config's name from excluding other files.
    pathspec = () if excluded is None else ("--", ":(top)", f":(top,literal,exclude){excluded}")
    changes = _git_stdout(cwd, "status", "--porcelain", "--untracked-files=no", *pathspec)
    if changes is None:
        return None
    tree = hashlib.sha256("\0".join(files).encode()).hexdigest()
    return {"commit": commit, "tree": tree, "dirty": bool(changes)}


def _work_tree_path(cwd: Path, config_file: Path | None) -> str | None:
    """Return the sweep config's path relative to the top of ``cwd``'s git work tree.

    :param Path cwd: Effective trainer working directory, inside a work tree.
    :param Path | None config_file: The sweep config, or ``None``.
    :return str | None: The POSIX path, or ``None`` when there is none or it is outside the tree.
    """
    if config_file is None:
        return None
    top = _git_stdout(cwd, "rev-parse", "--show-toplevel")
    if top is None:
        return None
    try:
        return config_file.resolve().relative_to(Path(top.removesuffix("\n")).resolve()).as_posix()
    except ValueError:
        return None


def _parse_code_revision(record: Mapping[str, object]) -> CodeRevision | None:
    """Validate the mandatory ``code_revision`` member of a reproducibility record.

    :param Mapping[str, object] record: The decoded ``reproducibility.json``.
    :raises ValueError: The member is absent, or neither ``null`` nor a valid revision.
    :return CodeRevision | None: The recorded revision, or ``None`` when none was readable.
    """
    if "code_revision" not in record:
        raise ValueError("the member is missing")
    raw = record["code_revision"]
    if raw is None:
        return None
    revision = json_object(raw)
    if set(revision) != {"commit", "tree", "dirty"}:
        raise ValueError("it must be null or hold exactly commit, tree and dirty")
    return _checked_code_revision(revision["commit"], revision["tree"], revision["dirty"])


def _checked_code_revision(commit: object, tree: object, dirty: object) -> CodeRevision:
    """Validate the fields of a recorded trainer revision.

    :param object commit: The recorded commit.
    :param object tree: The recorded tree digest.
    :param object dirty: The recorded dirty flag.
    :raises ValueError: A field has the wrong form.
    :return CodeRevision: The revision.
    """
    if not isinstance(commit, str) or _GIT_COMMIT_PATTERN.fullmatch(commit) is None:
        raise ValueError("commit must be a full lowercase hex git commit id")
    if not is_sha256_hex(tree):
        raise ValueError("tree must be a lowercase hex SHA-256 digest")
    if not isinstance(dirty, bool):
        raise ValueError("dirty must be a boolean")
    return {"commit": commit, "tree": tree, "dirty": dirty}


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
        experiment = load_experiment_snapshot(
            path,
            json_required(snapshot["sha256"], str, label="sha256"),
            source=str(path),
            config_dir=path.resolve().parent,
        )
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
    config_file: Path | None,
    visible_params_at_launch: VisibleParamsPolicy | None = None,
) -> None:
    """Write a claimed generation's config snapshot and reproducibility record.

    The snapshot is owner-only (0600) because its configured environment may hold secrets.

    :param Experiment experiment: Experiment whose configuration is frozen.
    :param str generation_id: Freshly claimed generation to write into.
    :param bool caller_owned_id: Whether the caller supplied ``generation_id``.
    :param Path | None config_file: Sweep config the run was launched from, or ``None``.
    :param VisibleParamsPolicy | None visible_params_at_launch: MCP launch policy, or ``None``
        for an invocation without an MCP parameter policy.
    :raises OSError: Either file could not be written.
    :raises yaml.YAMLError: The config could not be serialized.
    """
    artifact_root = path_ops._experiment_dir(experiment)
    snapshot_path = path_ops._generation_config_snapshot_path(artifact_root, generation_id)
    snapshot = experiment.model_dump(mode="json")
    trainer_cwd = fingerprint_ops._execution_identity(experiment)["cwd"]
    snapshot["execution"]["cwd"] = trainer_cwd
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
        "code_revision": _code_revision(Path(trainer_cwd), config_file),
        "config_snapshot": {
            "path": GENERATION_CONFIG_SNAPSHOT_FILENAME,
            "sha256": file_sha256(snapshot_path),
        },
    }
    atomic_write_text(reproducibility_path, json_text(payload, indent=2))
