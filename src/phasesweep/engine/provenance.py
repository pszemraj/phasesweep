"""Generation configuration snapshots and reproducibility provenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import yaml

import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.paths as path_ops
from phasesweep._metadata import __version__
from phasesweep.config.common import is_sha256_hex
from phasesweep.config.io import load_experiment_snapshot
from phasesweep.config.models import Experiment
from phasesweep.engine.errors import WinnerIntegrityError
from phasesweep.engine.state import GENERATION_CONFIG_SNAPSHOT_FILENAME
from phasesweep.errors import format_mismatch
from phasesweep.formats import (
    EXPERIMENT_FINGERPRINT_SCHEMA_VERSION,
    FINGERPRINT_SCHEMA_VERSION,
    GENERATION_SUMMARY_SCHEMA_VERSION,
    REPRODUCIBILITY_SCHEMA_VERSION,
    STUDY_SCHEMA_VERSION,
)
from phasesweep.runtime.files import atomic_text_writer, file_sha256, private_atomic_write_text
from phasesweep.runtime.json import JsonObject, json_object, json_text, strict_json_loads

_GIT_COMMAND_TIMEOUT_SECONDS = 10
# SHA-1 repositories name commits with 40 hex digits and SHA-256 repositories with 64.
_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# Repository-local variables (``git rev-parse --local-env-vars``). A git hook exports
# them for its own repository, so an inherited one would make the read describe that
# repository instead of the trainer's cwd.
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
    """Git revision of the trainer's working directory, as recorded per generation.

    ``tree`` and ``dirty`` leave out the sweep config the run was launched from: its
    semantics are bound by the fingerprints, and growing ``n_trials`` or a grid in place
    changes no trainer code. ``commit`` is HEAD as it was, for a reader to check out.
    """

    commit: str
    tree: str
    dirty: bool


def _git_stdout(cwd: Path, *args: str) -> str | None:
    """Run one read-only git command and return its standard output.

    Inherited repository-local variables are dropped so ``cwd`` alone selects the
    repository. ``GIT_OPTIONAL_LOCKS=0`` keeps ``git status`` from refreshing the index,
    so a read never takes the index lock away from the operator's own git commands. Standard
    input is closed because the caller may be a stdio server whose input is a protocol
    channel.

    :param Path cwd: Directory to run git in.
    :param str args: Git subcommand and its arguments.
    :return str | None: Standard output on exit status 0; ``None`` when git is not
        installed, cannot start, times out, or exits nonzero (including ``cwd`` being
        missing or outside a work tree).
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
    """Read the git commit checked out in ``cwd``, its files, and whether tracked files differ.

    The sweep config is left out of ``tree`` and ``dirty`` when it lies in the work tree:
    a commit or an edit that changes only the config changes no trainer code. The phase
    ``trainer_config`` is not this file and stays in. The record is provenance only: it
    enters no fingerprint, environment cohort, or resume check.

    :param Path cwd: Effective trainer working directory.
    :param Path | None config_file: The sweep config the run was launched from, or ``None``
        for an experiment built in memory, which leaves nothing out.
    :return CodeRevision | None: ``commit`` is HEAD's full hex id, ``tree`` the SHA-256 of
        HEAD's recursive file listing without the config, and ``dirty`` is true when another
        tracked file differs from HEAD (untracked files are ignored); ``None`` when ``cwd``
        is not inside a git work tree with a commit, or git failed.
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
    :param Path | None config_file: The sweep config, or ``None`` when there is none.
    :return str | None: The POSIX path git names the file by, or ``None`` when there is no
        config or it lies outside the work tree.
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


def _parse_reproducibility_record(text: str) -> JsonObject:
    """Decode a generation's ``reproducibility.json`` in the format this PhaseSweep writes.

    Every reader parses through here, so none accepts a record another reader calls
    unreadable. It takes text because publication validation parses the bytes it hashed.

    :param str text: The record's contents.
    :raises ValueError: The text is not strict JSON (a duplicate key, NaN or an infinity), is
        not an object, or holds another format's record.
    :return JsonObject: The record; each reader checks the members it uses.
    """
    record = json_object(strict_json_loads(text))
    version = record.get("schema_version")
    if version != REPRODUCIBILITY_SCHEMA_VERSION:
        raise ValueError(f"the record {format_mismatch(version, REPRODUCIBILITY_SCHEMA_VERSION)}")
    return record


def _parse_code_revision(record: Mapping[str, object]) -> CodeRevision | None:
    """Validate the ``code_revision`` member of a published reproducibility record.

    The member is mandatory: ``null`` is a recorded "unreadable", never a stand-in for
    absence.

    :param Mapping[str, object] record: The decoded ``reproducibility.json``.
    :raises ValueError: The member is absent, or is neither ``null`` nor an object holding
        exactly a full lowercase hex ``commit``, a SHA-256 hex ``tree`` and a boolean ``dirty``.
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
    return _checked_code_revision(
        json_text(revision, "commit"), revision["tree"], revision["dirty"]
    )


def _checked_code_revision(commit: object, tree: object, dirty: object) -> CodeRevision:
    """Validate the fields of a recorded trainer revision, wherever a record repeats them.

    :param object commit: The recorded commit.
    :param object tree: The recorded tree digest.
    :param object dirty: The recorded dirty flag.
    :raises ValueError: ``commit`` is not a full lowercase hex git commit id, ``tree`` is not a
        lowercase hex SHA-256 digest, or ``dirty`` is not a boolean.
    :return CodeRevision: The revision.
    """
    if not isinstance(commit, str) or _GIT_COMMIT_PATTERN.fullmatch(commit) is None:
        raise ValueError("commit must be a full lowercase hex git commit id")
    if not is_sha256_hex(tree):
        raise ValueError("tree must be a lowercase hex SHA-256 digest")
    if not isinstance(dirty, bool):
        raise ValueError("dirty must be a boolean")
    return {"commit": commit, "tree": tree, "dirty": dirty}


def _phase_config_fingerprint(phase_payload: JsonObject) -> str:
    """Hash a phase's configured semantics independently of inherited winners.

    This identifies phase-level config drift before execution. Winner fingerprints
    also bind inherited effective overrides.

    :param JsonObject phase_payload: The phase's configured semantic payload.
    :return str: SHA-256 hex digest (64 characters) of the canonicalised payload.
    """
    payload = {
        "fingerprint_schema_version": EXPERIMENT_FINGERPRINT_SCHEMA_VERSION,
        **phase_payload,
    }
    return fingerprint_ops._semantic_payload_digest(payload)


def _load_generation_experiment(artifact_root: Path, generation_id: str) -> Experiment:
    """Verify the producing configuration against its frozen reproducibility anchor.

    :param Path artifact_root: Experiment artifact directory containing the generation.
    :param str generation_id: Generation whose frozen launch configuration is required.
    :raises WinnerIntegrityError: Snapshot evidence is absent, unreadable, invalid, or mismatched.
    :return Experiment: Validated producing configuration.
    """
    path = path_ops._generation_config_snapshot_path(artifact_root, generation_id)
    record_path = path_ops._generation_reproducibility_path(artifact_root, generation_id)
    try:
        record = _parse_reproducibility_record(record_path.read_text(encoding="utf-8"))
        snapshot = json_object(record.get("config_snapshot"))
        if json_text(snapshot, "path") != GENERATION_CONFIG_SNAPSHOT_FILENAME:
            raise ValueError("reproducibility record does not anchor the configuration snapshot")
        return load_experiment_snapshot(
            path,
            json_text(snapshot, "sha256"),
            source=str(path),
            config_dir=path.resolve().parent,
        )
    except (KeyError, OSError, ValueError) as exc:
        raise WinnerIntegrityError(
            f"Cannot read configuration snapshot for generation {generation_id!r} at {path}: {exc}"
        ) from exc


def _load_generation_code_revision(artifact_root: Path, generation_id: str) -> CodeRevision | None:
    """Read the trainer code revision one generation recorded in its reproducibility record.

    The record is taken as its directory names it. Only a record copied by hand from another
    generation could differ, and the revision feeds one ``show-winners`` line; publication
    validation checks the identity of the records a publication depends on.

    :param Path artifact_root: Experiment artifact directory containing the generation.
    :param str generation_id: Generation whose recorded revision is required.
    :raises WinnerIntegrityError: The record is absent, unreadable, or holds a malformed revision.
    :return CodeRevision | None: The recorded revision, or ``None`` when none was readable then.
    """
    record_path = path_ops._generation_reproducibility_path(artifact_root, generation_id)
    try:
        record = _parse_reproducibility_record(record_path.read_text(encoding="utf-8"))
        return _parse_code_revision(record)
    except (OSError, ValueError) as exc:
        raise WinnerIntegrityError(
            f"Cannot read the code revision of generation {generation_id!r} at {record_path}: {exc}"
        ) from exc


def _write_generation_provenance(
    experiment: Experiment,
    generation_id: str,
    *,
    caller_owned_id: bool,
    config_file: Path | None,
) -> None:
    """Freeze configuration and provenance immediately after generation claim.

    ``config.snapshot.yaml`` materializes defaults, normalizes key order, and freezes
    an omitted execution cwd as the resolved invocation directory. Its configured
    environment may contain secrets, so it is owner-only (0600).

    ``reproducibility.json`` uses ordinary umask permissions and contains versions,
    semantic fingerprints, public configured provenance, the snapshot's SHA-256,
    ``generation_id_source`` (``caller`` or ``engine``), and ``code_revision`` from
    :func:`_code_revision`. It exposes no environment or snapshot values. The source
    field preserves external launch provenance if launcher state is lost; it does
    not grant authority to a reader.

    Both files are required and hash-covered by the generation manifest.

    :param Experiment experiment: Experiment whose configuration is frozen.
    :param str generation_id: Freshly claimed generation namespace to write into.
    :param bool caller_owned_id: Whether ``generation_id`` was supplied by the
        caller rather than minted by the engine.
    :param Path | None config_file: The sweep config the run was launched from, which
        ``code_revision`` leaves out, or ``None`` for an experiment built in memory.
    :raises OSError: Either file could not be written; the claim must fail
        rather than run a generation whose configuration is unrecorded.
    :raises phasesweep.runtime.files.UnsafePrivatePathError: Something already
        occupies the snapshot path and is not a private, unshared regular file.
    :raises yaml.YAMLError: The canonicalized config could not be serialized.
    """
    artifact_root = path_ops._experiment_dir(experiment)
    snapshot_path = path_ops._generation_config_snapshot_path(artifact_root, generation_id)
    snapshot = experiment.model_dump(mode="json")
    trainer_cwd = fingerprint_ops._execution_identity(experiment)["cwd"]
    snapshot["execution"]["cwd"] = trainer_cwd
    private_atomic_write_text(
        snapshot_path,
        yaml.safe_dump(snapshot, sort_keys=False),
        require_private_dir=False,
    )
    reproducibility_path = path_ops._generation_reproducibility_path(artifact_root, generation_id)
    payload = {
        "schema_version": REPRODUCIBILITY_SCHEMA_VERSION,
        "experiment": experiment.experiment,
        "generation_id": generation_id,
        "generation_id_source": "caller" if caller_owned_id else "engine",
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
            {"name": phase["name"], "sha256": _phase_config_fingerprint(phase)}
            for phase in fingerprint_ops._semantic_phase_plan(experiment.phases)
        ],
        "provenance": dict(sorted(experiment.provenance.items())),
        "code_revision": _code_revision(Path(trainer_cwd), config_file),
        "config_snapshot": {
            "path": GENERATION_CONFIG_SNAPSHOT_FILENAME,
            "sha256": file_sha256(snapshot_path),
        },
    }
    with atomic_text_writer(reproducibility_path) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
