"""Record the stamps of the files a trial's readers read, and a rerun's launch time, before the trainer starts."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, assert_never

from phasesweep.evidence.models import (
    ArtifactSizeGate,
    Gate,
    JsonEnvelopeExtractor,
    JsonEqualsGate,
    JsonExtractor,
    JsonScalarBoundGate,
    LogRegexExtractor,
    MlflowExtractor,
    MlflowRequiredGate,
    ObjectiveExtractor,
    RequiredFileGate,
    Sha256Gate,
    WandbDestination,
    WandbExtractor,
    WandbSummaryRequiredGate,
    is_captured_stream,
)
from phasesweep.formats import EVIDENCE_BASELINE_SCHEMA_VERSION
from phasesweep.runtime.files import atomic_write_text
from phasesweep.runtime.json import (
    json_object,
    json_required,
    strict_json_loads,
    versioned_object,
)

if TYPE_CHECKING:
    from os import stat_result

    from phasesweep.config.models import Experiment, Phase
    from phasesweep.runtime.json import JsonObject, JsonValue

EVIDENCE_BASELINE_FILE = "evidence_baseline.json"


class FileStamp(NamedTuple):
    """Where a value file resolved before launch, with its freshness metadata."""

    path: str
    size: int
    mtime_ns: int
    ctime_ns: int
    nlink: int

    def unchanged(self, info: stat_result) -> bool:
        """Check whether a file still carries the stamp it had before launch.

        :param stat_result info: Current metadata of the file at :attr:`path`.
        :return bool: Whether the metadata shows no fresh value file.
        """
        same_size_and_mtime = (info.st_size, info.st_mtime_ns) == (self.size, self.mtime_ns)
        # A link-count change can advance ctime by itself, including when the trainer
        # removes the result path and puts the old file back via a hard link.
        return same_size_and_mtime and (
            info.st_ctime_ns == self.ctime_ns or info.st_nlink != self.nlink
        )


class DirectoryStamp(NamedTuple):
    """Where a directory a size gate measures resolved before launch, with its tree's digest."""

    path: str
    tree_sha256: str


class DirectoryWalk(NamedTuple):
    """What a directory size gate measures, and the digest that identifies the tree it measured."""

    size: int
    sha256: str


def walk_directory(directory: Path, file_links: set[Path] | None = None) -> DirectoryWalk:
    """Sum the sizes of the files under a directory and digest every entry's stamps.

    Directory links are not followed; a link to a file counts its target. No file is opened.

    :param Path directory: Directory to measure.
    :param set[Path] | None file_links: Collect file symlinks that contribute to the measured size.
    :raises OSError: A directory could not be listed or an entry inspected; the error names it.
    :return DirectoryWalk: The total file size and the tree digest.
    """
    records: list[tuple[str, str, int, int, int]] = []
    size = 0
    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            raise OSError(f"{current}: {exc}") from exc
        for entry in entries:
            path = Path(entry.path)
            relative = path.relative_to(directory).as_posix()
            try:
                link = str(path.readlink()) if entry.is_symlink() else ""
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                    records.append((relative, link, -1, 0, 0))
                elif entry.is_file():
                    if link and file_links is not None:
                        file_links.add(path)
                    info = path.stat()
                    size += info.st_size
                    records.append(
                        (relative, link, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                    )
                else:
                    records.append((relative, link, -1, 0, 0))
            except OSError as exc:
                raise OSError(f"{path}: {exc}") from exc
    digest = hashlib.sha256()
    for record in sorted(records):
        digest.update(repr(record).encode("utf-8", "surrogateescape") + b"\n")
    return DirectoryWalk(size, digest.hexdigest())


class EvidenceBaseline(NamedTuple):
    """The stamps of a trial directory's read paths, and the time, before one attempt starts."""

    reused: bool
    # A path string records a resolved target with no regular file (or, for a size gate's
    # directory, no directory) before launch. None records a target whose prior state could not
    # be inspected.
    files: Mapping[str, FileStamp | DirectoryStamp | str | None]
    # Unix time just before a rerun's trainer started, which orders the launches sharing a
    # directory; None in a directory of the attempt's own.
    launched_at: float | None = None
    # Where the attempt's own W&B run lives; None for an attempt with no managed W&B run.
    wandb_destination: WandbDestination | None = None


#: How a configured reader uses a trial path: ``value`` parses the file, ``digest`` hashes it,
#: ``artifact`` checks file presence or size, and ``tree`` sums the file sizes of a directory.
ReadKind = Literal["value", "digest", "artifact", "tree"]


class ReadPath(NamedTuple):
    """A trial-relative path a configured reader or gate reads, and how it reads it."""

    relative: str
    kind: ReadKind


def _read_path(reader: ObjectiveExtractor | Gate) -> ReadPath | None:
    """Return the trial-relative path an extractor or gate reads, if it reads one.

    :param ObjectiveExtractor | Gate reader: A configured extractor or phase gate.
    :return ReadPath | None: The path, or ``None`` for a reader of a tracker.
    """
    if isinstance(
        reader, JsonExtractor | JsonEnvelopeExtractor | JsonEqualsGate | JsonScalarBoundGate
    ):
        return ReadPath(reader.path, "value")
    if isinstance(reader, LogRegexExtractor):
        return ReadPath(reader.file, "value")
    if isinstance(reader, ArtifactSizeGate):
        kinds: dict[str, ReadKind] = {"json": "value", "file": "artifact", "directory": "tree"}
        return ReadPath(reader.path, kinds[reader.source])
    if isinstance(reader, RequiredFileGate):
        return ReadPath(reader.path, "artifact")
    if isinstance(reader, Sha256Gate):
        return ReadPath(reader.path, "digest")
    if isinstance(
        reader, WandbExtractor | MlflowExtractor | WandbSummaryRequiredGate | MlflowRequiredGate
    ):
        return None
    assert_never(reader)


def artifact_path(gate: Gate) -> str | None:
    """Return the trainer path whose gate verdict can stand when the file or tree is gone.

    Prune retains captured streams in the attempt directory, so a later gate can test them.

    :param Gate gate: A configured phase gate.
    :return str | None: The gate's trial-relative path, or ``None`` for streams and trackers.
    """
    path = _read_path(gate)
    if path is None or is_captured_stream(path.relative):
        return None
    return path.relative


def trial_read_paths(readers: Iterable[ObjectiveExtractor | Gate]) -> set[ReadPath]:
    """Collect the paths read from the trial directory, excluding captured attempt logs.

    :param Iterable[ObjectiveExtractor | Gate] readers: The extractors or gates to inspect.
    :return set[ReadPath]: Trial paths with the way each is read.
    """
    paths = (_read_path(reader) for reader in readers)
    return {path for path in paths if path is not None and not is_captured_stream(path.relative)}


def read_paths(
    experiment: Experiment, phase: Phase | None, *, objective_envelope: bool = True
) -> set[ReadPath]:
    """Collect every trial-directory path the configured readers and the phase's gates read.

    Captured streams are left out, since they live in the attempt directory.

    :param Experiment experiment: Metric, constraints and observations.
    :param Phase | None phase: Phase supplying gates, or None when checking gate verdicts separately.
    :param bool objective_envelope: Include a ``json_envelope`` metric's path, defaults to True.
        A re-read takes the objective's envelope from where the producing config's
        ``report_objective`` wrote it, whatever path this config names; a constraint or
        observation envelope is read at its own path.
    :return set[ReadPath]: The distinct paths with how each is read; a path two readers read
        differently appears once per kind.
    """
    metric = experiment.metric.extractor
    readers: list[ObjectiveExtractor | Gate] = [
        *(
            ()
            if isinstance(metric, JsonEnvelopeExtractor) and not objective_envelope
            else (metric,)
        ),
        *(constraint.extractor for constraint in experiment.constraints),
        *(observation.extractor for observation in experiment.observe),
        *(phase.gates if phase is not None else ()),
    ]
    return trial_read_paths(readers)


def write_evidence_baseline(
    experiment: Experiment,
    phase: Phase,
    trial_dir: Path,
    attempt_dir: Path,
    *,
    reused: bool = False,
    wandb_destination: WandbDestination | None = None,
) -> EvidenceBaseline:
    """Record where each read path resolves and the stamp of any file or measured tree there.

    A fresh directory records no paths; a reused one also records the launch time.

    :param Experiment experiment: Metric, constraints and observations.
    :param Phase phase: Gates of the phase the attempt runs in.
    :param Path trial_dir: The trial directory the trainer writes into.
    :param Path attempt_dir: The attempt's directory, which receives the record.
    :param bool reused: The trial directory already held an interrupted attempt, defaults to False.
    :param WandbDestination | None wandb_destination: Managed tracker location set for the trainer.
    :raises OSError: The record could not be written, so no trainer may start.
    :return EvidenceBaseline: The baseline, for the attempt's own extraction.
    """
    files: dict[str, FileStamp | DirectoryStamp | str | None] = {}
    root = trial_dir.resolve()
    paths = read_paths(experiment, phase) if reused else set()
    trees = {path.relative for path in paths if path.kind == "tree"}
    link_targets = {path.relative for path in paths if path.kind in ("artifact", "tree")}
    for relative in sorted({path.relative for path in paths}):
        try:
            path = (root / relative).resolve()
            if path.is_relative_to(root):
                resolved = path.relative_to(root).as_posix()
            elif relative in link_targets:
                resolved = path.as_posix()
            else:
                continue
            files[relative] = resolved
            info = path.stat()
            if stat.S_ISREG(info.st_mode):
                files[relative] = FileStamp(
                    resolved, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink
                )
            elif stat.S_ISDIR(info.st_mode) and relative in trees:
                # A tree that cannot be walked to the end has an unknown prior state.
                files[relative] = None
                files[relative] = DirectoryStamp(resolved, walk_directory(path).sha256)
        except (OSError, RuntimeError) as exc:
            # Python 3.11 and 3.12 raise RuntimeError when resolving a link loop. A missing
            # target or a loop names no prior file; the read after the trainer exits names
            # any link that is still unusable.
            if isinstance(exc, OSError) and exc.errno not in {
                errno.ENOENT,
                errno.ENOTDIR,
                errno.ELOOP,
            }:
                files[relative] = None
    launched_at = time.time() if reused else None
    payload = {
        "schema_version": EVIDENCE_BASELINE_SCHEMA_VERSION,
        "reused": reused,
        "files": {
            relative: before._asdict() if isinstance(before, FileStamp | DirectoryStamp) else before
            for relative, before in files.items()
        },
        "launched_at": launched_at,
        "wandb_destination": None if wandb_destination is None else wandb_destination._asdict(),
    }
    atomic_write_text(attempt_dir / EVIDENCE_BASELINE_FILE, json.dumps(payload) + "\n")
    return EvidenceBaseline(reused, files, launched_at, wandb_destination)


def read_evidence_baseline(attempt_dir: Path) -> EvidenceBaseline:
    """Load an attempt's baseline for recovery's extraction.

    :param Path attempt_dir: The attempt's directory.
    :raises ValueError: The record is missing, unreadable, malformed or in another format.
    :return EvidenceBaseline: The baseline.
    """
    path = attempt_dir / EVIDENCE_BASELINE_FILE
    try:
        payload = versioned_object(
            strict_json_loads(path.read_text(encoding="utf-8")),
            record="the record",
            version=EVIDENCE_BASELINE_SCHEMA_VERSION,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Evidence baseline {path} cannot be read: {exc}") from exc
    try:
        return _parse_baseline(payload)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path} is damaged.") from exc


def _parse_baseline(payload: JsonObject) -> EvidenceBaseline:
    """Check and type a baseline record of the current format.

    :param JsonObject payload: The record.
    :raises KeyError: A field is missing.
    :raises ValueError: A field is malformed.
    :return EvidenceBaseline: The baseline.
    """
    reused, launched_at = payload["reused"], payload.get("launched_at")
    raw_destination = payload["wandb_destination"]
    if (
        type(reused) is not bool
        or (launched_at is None) == reused
        or not (launched_at is None or (type(launched_at) is float and launched_at > 0))
    ):
        raise ValueError
    baseline = {
        relative: _parse_stamp(fields) for relative, fields in json_object(payload["files"]).items()
    }
    destination = None
    if raw_destination is not None:
        fields = json_object(raw_destination)
        destination = WandbDestination(
            json_required(fields["base_url"], str, label="base_url"),
            json_required(fields["entity"], str, label="entity"),
            json_required(fields["project"], str, label="project"),
        )
    return EvidenceBaseline(reused, baseline, launched_at, destination)


def _parse_stamp(fields: JsonValue) -> FileStamp | DirectoryStamp | str | None:
    """Check and type what a baseline recorded for one configured path.

    :param JsonValue fields: The record: a stamp's fields, a link's target or null.
    :raises ValueError: It is none of these.
    :return FileStamp | DirectoryStamp | str | None: The typed record.
    """
    if fields is None or isinstance(fields, str):
        return fields
    stamp = json_object(fields)
    if set(stamp) == set(DirectoryStamp._fields):
        resolved, tree = stamp["path"], stamp["tree_sha256"]
        if isinstance(resolved, str) and isinstance(tree, str):
            return DirectoryStamp(resolved, tree)
    if set(stamp) == set(FileStamp._fields):
        resolved, size, mtime_ns = stamp["path"], stamp["size"], stamp["mtime_ns"]
        ctime_ns, nlink = stamp["ctime_ns"], stamp["nlink"]
        if (
            isinstance(resolved, str)
            and type(size) is int
            and size >= 0
            and type(mtime_ns) is int
            and type(ctime_ns) is int
            and type(nlink) is int
            and nlink >= 1
        ):
            return FileStamp(resolved, size, mtime_ns, ctime_ns, nlink)
    raise ValueError
