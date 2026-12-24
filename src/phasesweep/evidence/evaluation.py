"""Evidence extraction and post-trial gate evaluation."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import stat
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from phasesweep.config.common import TRACKER_READ_CONTROLS, is_sha256_hex
from phasesweep.errors import UnsafeProcessCleanupError
from phasesweep.evidence.baseline import (
    EVIDENCE_BASELINE_FILE,
    DirectoryStamp,
    EvidenceBaseline,
    FileStamp,
    read_evidence_baseline,
    walk_directory,
)
from phasesweep.evidence.history import same_code_attempts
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
    WandbExtractor,
    WandbQuery,
    WandbSummaryRequiredGate,
    is_captured_stream,
)
from phasesweep.evidence.wandb import (
    WANDB_SDK_MISSING,
    WandbMissingKeysError,
    WandbNothingToScoreError,
    WandbPollTimeout,
    WandbRunAddress,
    WandbRunMissingError,
    WandbRunTerminalError,
    WandbSetupError,
    locate_wandb_position,
    poll_wandb_summary,
)
from phasesweep.formats import (
    EVIDENCE_PROVENANCE_SCHEMA_VERSION,
    LOG_REGEX_EVALUATION_REVISION,
    OBJECTIVE_ENVELOPE_SCHEMA_VERSION,
    RETAINED_EVIDENCE_SCHEMA_VERSION,
)
from phasesweep.runtime.files import broken_symlink_detail, file_sha256
from phasesweep.runtime.json import (
    NonFiniteJsonConstantError,
    canonical_json_sha256,
    json_float,
    json_object,
    json_path,
    number_or_none,
    strict_json_loads,
    versioned_object,
)
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.terminal import PhaseWarning
from phasesweep.runtime.time import utc_now_iso

if TYPE_CHECKING:
    from phasesweep.runtime.json import JsonObject, JsonValue
    from phasesweep.tracking.records import (
        MlflowCapture,
        MlflowQuery,
        MlflowTarget,
        RunBinding,
        RunIdentity,
    )

log = logging.getLogger(__name__)

# Why an extractor or a gate that found its deadline passed gave no result.
_READ_CUT_SHORT = (
    "stopped at the phase or run deadline before its result was read; the trainer finished"
)


def extractor_config_fingerprint(cfg: ObjectiveExtractor) -> str:
    """Hash the extractor configuration, without its tracker read controls.

    :param ObjectiveExtractor cfg: Concrete extractor config to fingerprint.
    :return str: Hex SHA-256 of the canonical configuration, with the log-regex evaluation
        revision for a log-regex extractor.
    """
    payload = cfg.model_dump(mode="json", exclude=set(TRACKER_READ_CONTROLS))
    if isinstance(cfg, LogRegexExtractor):
        payload["evaluation_revision"] = LOG_REGEX_EVALUATION_REVISION
    return canonical_json_sha256(payload)


def _file_digest(raw: bytes) -> JsonObject:
    """Return the digest fields shared by every file-based evidence source.

    :param bytes raw: Exact evidence bytes as read for extraction.
    :return JsonObject: ``sha256`` and ``size_bytes`` of those bytes.
    """
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}


class TrialPathError(OSError):
    """The configured evidence path cannot supply a file from its owning directory."""


class StaleEvidenceError(OSError):
    """The evidence cannot be attributed to the current attempt."""


def trial_file(
    trial_dir: Path,
    attempt_dir: Path,
    relative: str | Path,
    *,
    check: Literal["contained", "links", "none"] = "contained",
    directory: bool = False,
) -> Path:
    """Locate a configured path: a captured stream in the attempt directory, any other in the trial's.

    :param Path trial_dir: The trial directory the trainer writes into.
    :param Path attempt_dir: The attempt's directory, holding its captured streams.
    :param str | Path relative: Configured path, relative to its owning directory.
    :param str check: ``contained`` refuses an unusable link or a path resolving outside its
        directory, ``links`` only an unusable link, and ``none`` nothing.
    :param bool directory: The path must reach a directory rather than a regular file.
    :raises TrialPathError: The path fails ``check``; the message names the link or target.
    :return Path: The owning directory joined with ``relative``.
    """
    owner = attempt_dir if is_captured_stream(relative) else trial_dir
    path = owner / relative
    if check == "none":
        return path
    detail = broken_symlink_detail(
        owner, relative, require_directory=directory, require_file=not directory
    )
    if detail is not None:
        raise TrialPathError(f"Could not read `{relative}` because {detail}.")
    if check == "links":
        return path
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError):
            raise TrialPathError(f"Could not resolve {path}: {exc}") from exc
        resolved = path.resolve()
    if not resolved.is_relative_to(owner.resolve()):
        if is_captured_stream(relative):
            raise TrialPathError(
                f"Captured stream `{relative}` resolves to {resolved}, outside its attempt "
                f"directory {owner}."
            )
        raise TrialPathError(
            f"`{relative}` in trial directory {owner} is a link to {resolved}, outside the trial."
        )
    return path


EARLIER_FILE_SUFFIX = ".earlier"


def retained_evidence_dir(attempt_dir: Path, relative: str) -> Path:
    """Locate this attempt's saved measurement bytes for a configured file path.

    :param Path attempt_dir: Producing attempt's audit directory.
    :param str relative: Configured path, relative to the trial directory.
    :return Path: Directory of files named by digest, with a suffix for an earlier writer.
    """
    path_key = hashlib.sha256(Path(relative).as_posix().encode()).hexdigest()
    return attempt_dir / f"retained-evidence-v{RETAINED_EVIDENCE_SCHEMA_VERSION}" / path_key


def retained_evidence_files(attempt_dir: Path, relative: str) -> dict[str, Path]:
    """Find this attempt's valid retained copies of a configured file, by original digest.

    :param Path attempt_dir: Producing attempt's audit directory.
    :param str relative: Configured path, relative to the trial directory.
    :raises TrialPathError: A copy is an unusable link or resolves outside the attempt directory.
    :return dict[str, Path]: Contained retained copies by digest, empty when none is retained.
    """
    directory = retained_evidence_dir(attempt_dir, relative)
    try:
        candidates = {
            digest: entry
            for entry in directory.iterdir()
            if is_sha256_hex(digest := entry.name.removesuffix(EARLIER_FILE_SUFFIX))
        }
    except FileNotFoundError:
        return {}
    for path in candidates.values():
        trial_file(attempt_dir, attempt_dir, path.relative_to(attempt_dir))
        if not path.is_file():
            raise TrialPathError(f"Retained evidence at {path} is not a regular file.")
    return candidates


def resolve_evidence_file(
    trial_dir: Path,
    attempt_dir: Path,
    relative: str,
    *,
    digest: str | None = None,
    check: Literal["contained", "links"] = "contained",
) -> tuple[Path, bool]:
    """Locate the file supplying a measurement, preferring the attempt's retained copy.

    :param Path trial_dir: Directory containing trainer outputs.
    :param Path attempt_dir: Directory containing retained files and captured streams.
    :param str relative: Configured path of the measured file.
    :param str | None digest: Recorded digest when verifying a frozen measurement; only the
        copy with that digest is used.
    :param str check: The link check for the original path when no retained copy is used.
    :raises TrialPathError: The retained copy or configured path cannot be used.
    :return tuple[Path, bool]: The path to read and whether it is a retained copy.
    """
    held = retained_evidence_files(attempt_dir, relative)
    if digest is not None and digest in held:
        return held[digest], True
    if digest is not None or not held:
        return trial_file(trial_dir, attempt_dir, relative, check=check), False
    name, retained = next(iter(held.items()))
    if len(held) != 1 or file_sha256(retained) != name:
        raise TrialPathError(
            f"The copy PhaseSweep kept of `{relative}` in {attempt_dir} is damaged."
        )
    return retained, True


def _require_before_next_launch(
    later: EvidenceBaseline | str | None,
    trial_dir: Path,
    relative: str,
    target: Path,
    *,
    tree_sha256: str | None = None,
) -> None:
    """Refuse a shared file or tree that the next launch in the directory did not stamp as it is now.

    Stamps decide rather than times, since a one-second filesystem clock can date a change
    made just after that launch before it. A re-read applies it to the attempt it reads, and
    retention before a launch or a prune applies it to the attempt it copies for.

    :param EvidenceBaseline | str | None later: The baseline of the first later launch in the
        attempt's directory (``TrialContext.next_launch``), why it cannot be read, or ``None``
        when no launch followed.
    :param Path trial_dir: The trial directory the attempt trained in.
    :param str relative: Configured trial-relative path.
    :param Path target: Location already resolved by the evidence reader.
    :param str | None tree_sha256: Digest of the tree a directory size gate measured, from
        :func:`walk_directory`, defaults to None for a file.
    :raises StaleEvidenceError: The path can no longer be attributed to this attempt.
    :raises OSError: The file could not be inspected.
    """
    if later is None or is_captured_stream(relative):
        return
    # Without a stamp nothing records how this attempt left the path: the later launch's record is
    # unusable, its settings did not read the path, or it could not inspect it.
    recorded = None if isinstance(later, str) else later.files.get(relative)
    same = False
    if isinstance(recorded, FileStamp | DirectoryStamp):
        trial_root = trial_dir.resolve()
        resolved = target.resolve()
        current = (
            resolved.relative_to(trial_root).as_posix()
            if resolved.is_relative_to(trial_root)
            else resolved.as_posix()
        )
        same = recorded.path == current and (
            recorded.unchanged(target.stat())
            if isinstance(recorded, FileStamp)
            else recorded.tree_sha256 == tree_sha256
        )
    if not same:
        raise StaleEvidenceError(
            f"`{relative}` may come from a later attempt in the same directory."
        )


def written_before_launch(
    trial_dir: Path,
    attempt_dir: Path,
    baseline: EvidenceBaseline | None,
    relative: str,
    target: Path,
) -> bool:
    """Say whether a value file an attempt reads was written by an earlier attempt of its trial.

    A stamped file is compared with its stamp; any other target with the baseline file's
    write time, which assumes the trial and attempt directories share a clock.

    :param Path trial_dir: Directory containing the trainer's files.
    :param Path attempt_dir: Directory containing the launch baseline.
    :param EvidenceBaseline | None baseline: The attempt's stamps before launch.
    :param str relative: Configured trial-relative path.
    :param Path target: Current location of evidence after containment checks.
    :raises OSError: The current file or the baseline record could not be inspected.
    :return bool: Whether the file predates this attempt in a directory an earlier one used.
    """
    if is_captured_stream(relative):
        return False
    if baseline is None or not baseline.reused:
        return False
    info = target.stat()
    current = target.resolve().relative_to(trial_dir.resolve()).as_posix()
    recorded = baseline.files.values()
    prior = next((s for s in recorded if isinstance(s, FileStamp) and s.path == current), None)
    if prior is not None:
        return prior.unchanged(info)
    if current == baseline.files.get(relative) or current in recorded:
        return False
    launch_stamp = (attempt_dir / EVIDENCE_BASELINE_FILE).stat().st_mtime_ns
    return not (info.st_mtime_ns > launch_stamp or info.st_ctime_ns >= launch_stamp)


def _captured_logs(ctx: TrialContext, relative: str) -> list[Path]:
    """Locate a captured stream of each attempt that trained in the trial's directory, oldest first.

    Together they are the trial's log, since a resumed trainer prints only what it trained itself.

    :param TrialContext ctx: Attempt being read, whose own stream comes last.
    :param str relative: ``stdout.log`` or ``stderr.log``.
    :raises TrialPathError: A stream has an unusable link or resolves outside its attempt.
    :raises FileNotFoundError: No attempt has the stream.
    :return list[Path]: The streams; an attempt stopped before its trainer started has none.
    """
    earlier = [ctx.attempt_dir.with_name(attempt_id) for _, attempt_id in ctx.earlier_attempts]
    paths = [
        trial_file(ctx.trial_dir, directory, relative) for directory in (*earlier, ctx.attempt_dir)
    ]
    logs = [path for path in paths if path.is_file()]
    if not logs:
        raise FileNotFoundError(paths[-1])
    return logs


def _credit_stream(ctx: TrialContext, relative: str, target: Path) -> JsonObject:
    """Name the earlier attempt whose captured stream supplied a value, and note it in ``ctx.earlier_files``.

    :param TrialContext ctx: Attempt being read.
    :param str relative: Configured path of the value file.
    :param Path target: The file that supplied the value.
    :return JsonObject: ``attempt_id`` for the evidence record; empty when the file is the
        attempt's own stream or no captured stream.
    """
    if not is_captured_stream(relative) or target.parent == ctx.attempt_dir:
        return {}
    ctx.earlier_files.append(relative)
    return {"attempt_id": target.parent.name}


def _evidence_file(ctx: TrialContext, relative: str, *, stale_check: bool = True) -> Path:
    """Locate a value file and note in ``ctx.earlier_files`` when an earlier attempt wrote it.

    :param TrialContext ctx: Attempt being read, with its baseline and the next launch's.
    :param str relative: Configured trial-relative path.
    :param bool stale_check: Refuse a file a later launch in the directory may have changed.
    :raises TrialPathError: The path has an unusable link or resolves outside its directory.
    :raises StaleEvidenceError: The file changed after a later launch in its directory.
    :raises FileNotFoundError: The path is not a regular file.
    :raises OSError: The file could not be inspected.
    :return Path: The retained copy or the file itself; for a captured stream, that of the
        newest attempt that printed anything.
    """
    if is_captured_stream(relative):
        logs = _captured_logs(ctx, relative)
        return next((log for log in reversed(logs) if log.stat().st_size), logs[0])
    target, retained = resolve_evidence_file(ctx.trial_dir, ctx.attempt_dir, relative)
    if not target.is_file():
        raise FileNotFoundError(target)
    if retained:
        earlier = target.suffix == EARLIER_FILE_SUFFIX
    else:
        if stale_check:
            _require_before_next_launch(ctx.next_launch, ctx.trial_dir, relative, target)
        earlier = written_before_launch(
            ctx.trial_dir, ctx.attempt_dir, ctx.baseline, relative, target
        )
    if earlier:
        ctx.earlier_files.append(relative)
    return target


def load_json_value(
    ctx: TrialContext,
    relative_path: str,
    key: str,
    *,
    digest: JsonObject | None = None,
) -> JsonValue:
    """Load a dotted JSON value and record whether an earlier attempt wrote the file.

    :param TrialContext ctx: Attempt being read, with its baseline and the next launch's.
    :param str relative_path: Configured trial-relative JSON file path.
    :param str key: Dot-separated key path to read from the JSON object.
    :param JsonObject | None digest: Optional sink for the digest and size of the bytes parsed,
        and for the earlier attempt whose captured stream they are.
    :raises TrialPathError: If the path contains a broken link or resolves outside its directory.
    :raises StaleEvidenceError: If the file changed after a later launch in its directory.
    :raises FileNotFoundError: If ``relative_path`` does not resolve to a regular file.
    :raises JsonKeyMissingError: If a segment of the dotted ``key`` path is missing, with the
        failing segment as the argument and what the file holds there.
    :raises OSError: If the resolved file exists but cannot be read.
    :raises UnicodeDecodeError: If the file bytes are not valid UTF-8.
    :raises ValueError: If the contents are not strict JSON (malformed document,
        duplicate object keys, or a rejected JSON constant).
    :return JsonValue: The value at the requested key.
    """
    target = _evidence_file(ctx, relative_path)
    credit = _credit_stream(ctx, relative_path, target)
    raw = target.read_bytes()
    if digest is not None:
        digest.update({**credit, **_file_digest(raw)})
    cur = strict_json_loads(raw.decode("utf-8"))
    walked: list[str] = []
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
            walked.append(part)
            continue
        raise JsonKeyMissingError(part, _level_text(".".join(walked), cur))
    return cur


#: How many of an object's keys a missing-key diagnostic lists before it counts the rest.
_KEYS_SHOWN = 5


class JsonKeyMissingError(KeyError):
    """A segment of a dotted key is missing from a JSON file."""

    def __init__(self, segment: str, found: str) -> None:
        """Record where the lookup failed for the missing-key diagnostic.

        :param str segment: The segment the lookup failed at, also ``args[0]``.
        :param str found: Description of what the file holds where the lookup failed.
        """
        super().__init__(segment)
        self.segment = segment
        self.found = found

    def __str__(self) -> str:
        """Say which key is missing and what the file holds there."""
        return f"no key {self.segment!r}; {self.found}"


def _level_text(path: str, level: object) -> str:
    """Say what a JSON file holds at the level a key lookup failed.

    :param str path: Dotted path of ``level`` within the file; empty for the file's top level.
    :param object level: The value the lookup could not descend into or find its segment in.
    :return str: ``the file has 'a', 'b' and 3 more``, ``'m' has no keys`` or ``'m' is a list``.
    """
    where = repr(path) if path else "the file"
    if not isinstance(level, dict):
        return f"{where} is {_json_noun(level)}"
    if not level:
        return f"{where} has no keys"
    keys = [repr(name) for name in level]
    more = len(keys) - _KEYS_SHOWN
    return f"{where} has {', '.join(keys[:_KEYS_SHOWN])}" + (
        f" and {more} more" if more > 0 else ""
    )


def _json_noun(value: object) -> str:
    """Name the kind of a parsed JSON value that is not an object.

    :param object value: A null, boolean, number, string or list.
    :return str: ``null``, ``a boolean``, ``a number``, ``a string`` or ``a list``.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, int | float):
        return "a number"
    if isinstance(value, str):
        return "a string"
    return "a list"


class ExtractorError(RuntimeError):
    """An extraction failure that marks the trial failed."""


class DeadlineExceededError(ExtractorError):
    """Raised when the phase/run deadline directly prevents extraction."""


class EvidenceUnreadableError(ExtractorError):
    """The tracker gave no answer about the trial's evidence; the trial waits for a later read."""


class NothingToScoreError(ExtractorError):
    """An attempt in a reused directory left nothing to score there; its rerun needs a fresh one."""


def _read_failure(ctx: TrialContext, relative: str, exc: BaseException) -> type[ExtractorError]:
    """Choose the extractor error for a value file that gave no value.

    In a reused directory a missing file, or an unparsed one an earlier attempt wrote, leaves
    nothing to score; anything else fails the trial.

    :param TrialContext ctx: The attempt being read.
    :param str relative: Configured trial-relative path of the file.
    :param BaseException exc: Why the read gave no value.
    :return type[ExtractorError]: :class:`NothingToScoreError` or :class:`ExtractorError`.
    """
    if not ctx.reused:
        return ExtractorError
    if isinstance(exc, FileNotFoundError):
        return NothingToScoreError
    unparsed = isinstance(exc, ValueError) and not isinstance(exc, NonFiniteJsonConstantError)
    return NothingToScoreError if unparsed and relative in ctx.earlier_files else ExtractorError


def _non_finite_text(constant: str) -> str:
    """Say what a file holding NaN or Infinity means, for a trial's failure reason.

    :param str constant: The refused token.
    :return str: A clause that follows the file's subject.
    """
    return f"holds {constant}"


def _missing_file_text(ctx: TrialContext, noun: str, path: Path) -> str:
    """Name a missing value file, and the trial's directory when that is gone too.

    :param TrialContext ctx: The attempt being read.
    :param str noun: What the file is, such as ``Log file``.
    :param Path path: Where it was looked for.
    :return str: The sentence, without a final period.
    """
    gone = "" if ctx.trial_dir.is_dir() else "; the trial's directory no longer exists"
    return f"{noun} not found: {path}{gone}"


@contextmanager
def _trial_json_read_errors(
    ctx: TrialContext, relative: str, target: Path, *, noun: str
) -> Iterator[None]:
    """Translate file-read and JSON-decoding failures into extractor diagnostics.

    :param TrialContext ctx: The attempt being read.
    :param str relative: Configured trial-relative path of the file.
    :param Path target: Trial-relative file being read.
    :param str noun: ``JSON`` or ``JSON envelope`` diagnostic label.
    :raises ExtractorError: The file is missing, unreadable, malformed, or outside the
        attempt; a :class:`NothingToScoreError` when :func:`_read_failure` says so.
    :return Iterator[None]: Context covering the read and parse of the same bytes.
    """
    try:
        yield
    except (TrialPathError, StaleEvidenceError) as exc:
        raise ExtractorError(str(exc)) from exc
    except FileNotFoundError as exc:
        raise _read_failure(ctx, relative, exc)(
            _missing_file_text(ctx, "JSON file" if noun == "JSON" else noun, target)
        ) from exc
    except UnicodeError as exc:
        raise _read_failure(ctx, relative, exc)(
            f"{noun} at {target} is not valid UTF-8: {exc}"
        ) from exc
    except NonFiniteJsonConstantError as exc:
        raise ExtractorError(f"{noun} at {target} {_non_finite_text(exc.constant)}.") from exc
    except ValueError as exc:
        raise _read_failure(ctx, relative, exc)(f"Invalid {noun} at {target}: {exc}") from exc
    except OSError as exc:
        raise ExtractorError(f"Could not read {noun} at {target}: {exc}") from exc


@dataclass
class TrialContext:
    """Everything an extractor might need to find a trial's result."""

    phase: str
    trial_id: int
    generation_id: str
    attempt_id: str
    overrides_sha256: str
    # The trainer's directory, and beside it the attempt's own records and process slot.
    trial_dir: Path
    attempt_dir: Path
    # The composed trainer environment the sweep's one remote backend's workers run under.
    environment: Mapping[str, str] | None = field(default=None, repr=False, compare=False)
    wandb_query: WandbQuery | None = None
    mlflow_settings: MlflowTarget | None = None
    mlflow_query: MlflowQuery | None = None
    wandb_capture: tuple[JsonObject, WandbRunAddress] | ExtractorError | None = field(
        default=None, compare=False
    )
    mlflow_capture: tuple[MlflowCapture, str] | None = field(default=None, compare=False)
    # Value paths and file stamps recorded before the attempt ran.
    baseline: EvidenceBaseline | None = field(default=None, compare=False)
    # Configured value paths read so far from a file an earlier attempt of the trial wrote, and
    # ``wandb:<run id>`` once an earlier attempt's W&B run scored the capture.
    earlier_files: list[str] = field(default_factory=list, compare=False)
    # The baseline of the first later launch in a directory another attempt reused, whose stamps
    # say which shared files are still as this attempt left them, or why there is none to read.
    next_launch: EvidenceBaseline | str | None = field(default=None, compare=False)
    managed_envelope_path: str | None = None
    # (generation ID, attempt ID) of the earlier attempts that trained in trial_dir, oldest
    # first, whose captured streams and tracker histories are the start of this trial's.
    earlier_attempts: tuple[tuple[str, str], ...] = ()
    # The code identity of each attempt there, this one included, by attempt ID
    # (``engine.code_state.trial_code_identity``).
    code: Mapping[str, str] = field(default_factory=dict, compare=False)
    # Reading a terminal attempt uses a separately registered worker process.
    worker_process: tuple[str, Path] | None = None
    # Artifact gates of an attempt whose trial directory is gone or was reused by a later launch,
    # with the verdict its measurement reached while the artifact was its own
    # (``engine.attempts.artifact_gate_verdicts``).
    measured_gates: tuple[tuple[Gate, GateResult], ...] = field(default=(), compare=False)

    @property
    def process_slot(self) -> tuple[str, Path]:
        """Return the process identity and directory a tracker worker may claim.

        :return tuple[str, Path]: The registered reader slot, or the active attempt's slot.
        """
        return self.worker_process or (self.attempt_id, self.attempt_dir)

    def remote_capture(self) -> JsonObject | None:
        """Return the accepted tracker evidence in its persisted shape.

        :return JsonObject | None: Captured remote evidence, if this attempt read any.
        """
        if isinstance(self.wandb_capture, tuple):
            return dict(self.wandb_capture[0])
        if self.mlflow_capture is not None:
            return json_object(self.mlflow_capture[0])
        return None

    @property
    def reused(self) -> bool:
        """Say whether the attempt ran in a directory an earlier attempt of its trial used.

        :return bool: Whether its baseline records a reused directory.
        """
        return self.baseline is not None and self.baseline.reused


def _extract_json(
    ctx: TrialContext,
    cfg: JsonExtractor,
    provenance: JsonObject | None = None,
) -> float:
    """Read a trial-relative JSON file and extract its numeric value.

    :param TrialContext ctx: Trial identity; the file is read from its ``trial_dir``, or its
        ``attempt_dir`` for a captured stream.
    :param JsonExtractor cfg: Relative file path and dotted numeric key.
    :param JsonObject | None provenance: Optional source-evidence sink.
    :raises ExtractorError: The file or key is missing, the file resolves outside the attempt,
        JSON is invalid, or the value is nonnumeric.
    :return float: Configured numeric value.
    """
    digest: JsonObject = {}
    target = trial_file(ctx.trial_dir, ctx.attempt_dir, cfg.path, check="none")
    try:
        with _trial_json_read_errors(ctx, cfg.path, target, noun="JSON"):
            cur = load_json_value(ctx, cfg.path, cfg.key, digest=digest)
    except JsonKeyMissingError as exc:
        raise ExtractorError(
            f"Key {cfg.key!r} not found in {target} (failed at {exc.segment!r}; {exc.found})."
        ) from exc

    try:
        value = json_float(cur, label=cfg.key)
    except ValueError as exc:
        raise ExtractorError(str(exc)) from exc
    if provenance is not None:
        provenance["source"] = {"kind": "file", "path": cfg.path, "key": cfg.key, **digest}
    return value


def _it_reports(value: object) -> str:
    """Show what an envelope holds where it differs from the config, so a mismatch names both sides.

    :param object value: The envelope's own value for the mismatched field.
    :return str: ``; it reports 'x'`` for a string or an integer, and an empty string for a
        missing or malformed value, which is not quoted back as ``None``.
    """
    if isinstance(value, str) or type(value) is int:
        return f"; it reports {value!r}"
    return ""


def _extract_json_envelope(
    ctx: TrialContext,
    cfg: JsonEnvelopeExtractor,
    provenance: JsonObject | None = None,
) -> float:
    """Validate and extract the result envelope of this attempt or an earlier one of its trial.

    :param TrialContext ctx: Current trial identity and resolved-overrides digest.
    :param JsonEnvelopeExtractor cfg: Expected objective and evaluation policy.
    :param JsonObject | None provenance: Optional sink for the envelope's digest and
        validated evaluation metadata.
    :raises ExtractorError: The envelope is missing, outside the attempt, malformed, or not
        this trial's.
    :return float: The objective value.
    """
    path = ctx.managed_envelope_path or cfg.path
    target = trial_file(ctx.trial_dir, ctx.attempt_dir, path, check="none")
    with _trial_json_read_errors(ctx, path, target, noun="JSON envelope"):
        # The envelope names the attempt that wrote it, so a later launch's rewrite is refused
        # by its identity rather than by the directory's stamps.
        raw = _evidence_file(ctx, path, stale_check=False).read_bytes()
        data = strict_json_loads(raw.decode("utf-8"))

    try:
        data = versioned_object(
            data,
            record=f"JSON envelope at {target}",
            version=OBJECTIVE_ENVELOPE_SCHEMA_VERSION,
        )
    except ValueError as exc:
        raise ExtractorError(f"{exc}.") from exc
    if data.get("status") != "complete":
        raise ExtractorError(f"JSON envelope at {target} must report status='complete'.")
    # An earlier attempt of the trial that trained in its directory wrote the trial's result.
    # Its overrides digest is not compared: it covers the trainer input with ``{trial_dir}``
    # expanded, which differs once the tree has moved.
    writer = (data.get("generation_id"), data.get("attempt_id"))
    earlier = writer in ctx.earlier_attempts
    if not earlier and (
        writer != (ctx.generation_id, ctx.attempt_id)
        or data.get("overrides_sha256") != ctx.overrides_sha256
    ):
        raise ExtractorError(f"JSON envelope at {target} was not written by this attempt.")

    objective = data.get("objective")
    if not isinstance(objective, dict):
        raise ExtractorError(f"JSON envelope at {target} has no objective object.")
    reported_name = objective.get("name")
    if reported_name != cfg.objective_name:
        raise ExtractorError(
            f"JSON envelope at {target} does not report objective {cfg.objective_name!r}"
            f"{_it_reports(reported_name)}."
        )
    reported_split = objective.get("split")
    if reported_split != cfg.split:
        raise ExtractorError(
            f"JSON envelope at {target} does not report split {cfg.split!r}"
            f"{_it_reports(reported_split)}."
        )

    evaluation = data.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ExtractorError(f"JSON envelope at {target} has no evaluation object.")
    reported_policy = evaluation.get("policy")
    if reported_policy != cfg.policy:
        raise ExtractorError(
            f"JSON envelope at {target} does not report policy {cfg.policy!r}"
            f"{_it_reports(reported_policy)}."
        )
    checkpoint = evaluation.get("checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ExtractorError(f"JSON envelope at {target} has no checkpoint identity.")
    if cfg.checkpoint is not None and checkpoint != cfg.checkpoint:
        raise ExtractorError(
            f"JSON envelope at {target} does not report checkpoint {cfg.checkpoint!r}"
            f"{_it_reports(checkpoint)}."
        )
    step = evaluation.get("step")
    if type(step) is not int or step < 0:
        raise ExtractorError(f"JSON envelope at {target} has no non-negative evaluation step.")
    if cfg.expected_step is not None and step != cfg.expected_step:
        raise ExtractorError(
            f"JSON envelope at {target} does not report step {cfg.expected_step}"
            f"{_it_reports(step)}."
        )
    if cfg.evaluation_axis == "step":
        position: int | float | None = step
    else:
        reported = evaluation.get("progress")
        position = number_or_none(
            reported.get(cfg.evaluation_axis) if isinstance(reported, dict) else None,
            nonnegative=True,
        )
        if position is None:
            raise ExtractorError(
                f"JSON envelope at {target} reports no finite non-negative "
                f"{cfg.evaluation_axis!r} position in evaluation.progress."
            )

    try:
        value = json_float(objective.get("value"), label="objective.value")
    except ValueError as exc:
        raise ExtractorError(str(exc)) from exc
    if provenance is not None:
        provenance["source"] = {
            "kind": "file",
            "path": path,
            **_file_digest(raw),
            # Evaluation metadata as validated from the envelope body — the
            # checkpoint, step, and progress position are the envelope's own
            # reported values; progress is what evaluation_point compares.
            "evaluation": {
                "objective_name": cfg.objective_name,
                "split": cfg.split,
                "policy": cfg.policy,
                "checkpoint": checkpoint,
                "step": step,
                "progress": {"axis": cfg.evaluation_axis, "value": position},
            },
        }
    if earlier and path not in ctx.earlier_files:
        ctx.earlier_files.append(path)
    return value


class _LogScan(NamedTuple):
    """What one log file gives a pattern."""

    path: Path
    #: The selected match, ``None`` without a numeric one, and its 1-based line.
    value: float | None
    line: int
    matches: int
    #: The first capture that is no number, described for a message.
    unparseable: str | None
    digest: JsonObject


def _replaces(select: str, value: float, kept: float) -> bool:
    """Say whether a later match takes the place of the one a selector has kept so far.

    A non-finite match kept from one attempt's log gives way to any match of a later attempt,
    which trained on past the divergence.

    :param str select: ``first``, ``last``, ``min`` or ``max``.
    :param float value: The later match.
    :param float kept: The match kept so far.
    :return bool: Whether the selector now stands on ``value``.
    """
    if select == "last" or not math.isfinite(kept):
        return True
    if select == "first":
        return False
    return not math.isfinite(value) or (value < kept if select == "min" else value > kept)


def _scan_log(path: Path, pattern: re.Pattern[str], select: str, *, finished: bool) -> _LogScan:
    """Select a numeric match from one log file, digesting the whole file.

    :param Path path: The log.
    :param re.Pattern[str] pattern: Pattern with a ``value`` group.
    :param str select: ``first``, ``last``, ``min`` or ``max``.
    :param bool finished: The trainer that wrote the log ended by itself. The last line of a
        stopped one may hold half a number, so it is matched only with its line end.
    :raises OSError: The file could not be read.
    :return _LogScan: The selected match; under ``min`` and ``max`` the first non-finite one,
        which ends the scan, if there is any.
    """
    # Preserve original bytes for hashing and universal-newline boundaries for matching.
    # A line is matched as text with replacement characters for invalid bytes, so a stray byte
    # in a progress bar cannot void the run; the digest covers the bytes as written.
    hasher = hashlib.sha256()
    size_bytes = 0
    result: float | None = None
    result_line = 0
    count = 0
    unparseable: str | None = None
    with path.open("r", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        for line_no, raw_text in enumerate(fh, 1):
            raw_line = raw_text.encode("utf-8", errors="surrogateescape")
            hasher.update(raw_line)
            size_bytes += len(raw_line)
            if not finished and not raw_text.endswith(("\n", "\r")):
                continue
            if select == "first" and result is not None:
                # Value already selected; keep reading only to finish the
                # whole-file digest.
                continue
            line = raw_line.decode("utf-8", errors="replace")
            if line.endswith("\r\n"):
                line = line[:-2] + "\n"
            elif line.endswith("\r"):
                line = line[:-1] + "\n"
            for match in pattern.finditer(line):
                captured = match.group("value")
                try:
                    v = float(captured)
                except (TypeError, ValueError):
                    if unparseable is None:
                        unparseable = f"First unparseable capture {captured!r} on line {line_no}."
                    continue
                count += 1
                if result is None or _replaces(select, v, result):
                    result, result_line = v, line_no
                if select == "first":
                    break
                if select != "last" and not math.isfinite(v):
                    # Float ordering puts nan and inf anywhere, so a diverged run would be
                    # scored on whichever side of them it landed.
                    return _LogScan(path, v, line_no, count, unparseable, {})
    digest: JsonObject = {"sha256": hasher.hexdigest(), "size_bytes": size_bytes}
    return _LogScan(path, result, result_line, count, unparseable, digest)


def _extract_log_regex(
    ctx: TrialContext,
    cfg: LogRegexExtractor,
    provenance: JsonObject | None = None,
) -> float:
    """Select a numeric regex match from a log; a captured stream is read over all the trial's attempts.

    :param TrialContext ctx: The attempt being read.
    :param LogRegexExtractor cfg: Log path, named value group, and first/last/min/max selector.
    :param JsonObject | None provenance: Optional sink for the file holding the match: its digest,
        the selected 1-based line, its numeric match count and any earlier attempt that wrote it.
    :raises ExtractorError: The log is missing, outside the attempt, unreadable, stale, has
        no numeric match, or has a non-finite match under ``min`` or ``max``; in a reused
        directory a :class:`NothingToScoreError` for a missing log or one without a match.
    :return float: Selected match value.
    """
    captured = is_captured_stream(cfg.file)
    try:
        logs = _captured_logs(ctx, cfg.file) if captured else [_evidence_file(ctx, cfg.file)]
    except (TrialPathError, StaleEvidenceError) as exc:
        raise ExtractorError(str(exc)) from exc
    except FileNotFoundError as exc:
        raise _read_failure(ctx, cfg.file, exc)(
            _missing_file_text(
                ctx, "Log file", trial_file(ctx.trial_dir, ctx.attempt_dir, cfg.file, check="none")
            )
        ) from exc
    except OSError as exc:
        raise ExtractorError(f"Could not read log file {cfg.file!r}: {exc}") from exc

    pattern = re.compile(cfg.pattern)
    scans: list[tuple[str | None, _LogScan]] = []
    skipped: _LogScan | None = None
    for path in logs:
        # A trainer may write a whole result file without a line end, so only a stream can be cut.
        finished = not captured or path.parent == ctx.attempt_dir
        try:
            scan = _scan_log(path, pattern, cfg.select, finished=finished)
        except OSError as exc:
            raise ExtractorError(f"Could not read log file at {path}: {exc}") from exc
        if scan.unparseable is not None and skipped is None:
            skipped = scan
        if scan.value is not None:
            scans.append((ctx.code.get(path.parent.name), scan))
    value: float | None = None
    # A score an edited trainer printed before the edit is no value of the code that ran last.
    for scan in same_code_attempts(scans):
        if scan.value is not None and (value is None or _replaces(cfg.select, scan.value, value)):
            value, source = scan.value, scan
    if skipped is not None:
        if value is None:
            raise ExtractorError(
                f"Pattern {cfg.pattern!r} matched in {skipped.path}, but no 'value' capture was "
                f"numeric. {skipped.unparseable}"
            )
        log.warning(
            PhaseWarning(
                ctx.phase,
                f"Pattern {cfg.pattern!r} skipped nonnumeric 'value' captures in {skipped.path}. "
                f"{skipped.unparseable}",
                trial=ctx.trial_id,
            )
        )
    if value is None:
        # A resumed trainer that skips finished work logs no value.
        raise (NothingToScoreError if ctx.reused else ExtractorError)(
            f"No matches for {cfg.pattern!r} in {logs[-1]}"
        )
    if cfg.select in ("min", "max") and not math.isfinite(value):
        raise ExtractorError(
            f"Log file {source.path} has a non-finite match on line {source.line}, "
            f"so select: {cfg.select} cannot score this trial."
        )
    credit = _credit_stream(ctx, cfg.file, source.path)
    if provenance is not None:
        provenance["source"] = {
            "kind": "file",
            "path": cfg.file,
            **credit,
            **source.digest,
            "matched_line": source.line,
            "match_count": source.matches,
        }
    return value


def _earlier_wandb_runs(ctx: TrialContext) -> list[WandbRunAddress]:
    """Name the W&B runs of the earlier attempts that trained in the trial's directory.

    Each attempt logs to a run named by its attempt ID, at the destination its launch
    recorded. An earlier attempt that recorded no managed destination logged no run to read.

    :param TrialContext ctx: Attempt naming its earlier attempts, oldest first.
    :raises ExtractorError: An earlier attempt's launch record is unreadable.
    :return list[WandbRunAddress]: The earlier runs, oldest first.
    """
    runs: list[WandbRunAddress] = []
    for _, attempt_id in ctx.earlier_attempts:
        directory = ctx.attempt_dir.with_name(attempt_id)
        if not (directory / EVIDENCE_BASELINE_FILE).is_file():
            continue
        try:
            recorded = read_evidence_baseline(directory).wandb_destination
        except ValueError as exc:
            raise ExtractorError(
                f"The W&B run of earlier attempt {attempt_id} cannot be located: {exc}"
            ) from exc
        if recorded is not None:
            runs.append(
                {
                    "base_url": recorded.base_url,
                    "entity": recorded.entity,
                    "project": recorded.project,
                    "run_id": attempt_id,
                }
            )
    return runs


def _capture_wandb(
    ctx: TrialContext, *, deadline: float | None
) -> tuple[JsonObject, WandbRunAddress]:
    """Share one W&B capture or capture failure between the attempt's consumers.

    :param TrialContext ctx: Trial identity, the phase's W&B query and the shared capture.
    :param float | None deadline: Absolute monotonic deadline, also bounded by the source timeout.
    :raises DeadlineExceededError: The execution deadline prevents capture, or cut short the
        poll that a deadline verdict needs.
    :raises EvidenceUnreadableError: W&B gave no answer: authentication or setup failed, the
        SDK is missing, the reader worker failed, or the last poll failed in transport or found
        a finished summary still being ingested.
    :raises ExtractorError: The run is missing, ended unsuccessfully or never finished, no
        run's summary holds a required key, or evidence is invalid; a
        :class:`NothingToScoreError` when at the deadline a rerun's run and its trial's earlier
        runs leave no result to score.
    :raises UnsafeProcessCleanupError: Worker cleanup is uncertain.
    :return tuple[JsonObject, WandbRunAddress]: Accepted capture and the run that scored it.
    """
    previous = ctx.wandb_capture
    if isinstance(previous, ExtractorError):
        raise previous
    if previous is not None:
        return previous
    query = ctx.wandb_query
    if query is None:
        raise ExtractorError("W&B capture requires the phase's W&B query.")
    source = query.source
    run_id = ctx.attempt_id
    poll_deadline = time.monotonic() + source.timeout_seconds
    capped = deadline is not None and deadline <= poll_deadline
    if deadline is not None:
        poll_deadline = min(poll_deadline, deadline)
    stop = (
        "the phase or run deadline passed"
        if capped
        else f"timeout_seconds ({source.timeout_seconds:g} s) ran out"
    )
    try:
        destination = source.destination if ctx.baseline is None else ctx.baseline.wandb_destination
        if destination is None:
            raise ExtractorError("The trial was launched without a W&B target.")
        own: WandbRunAddress = {
            "base_url": destination.base_url,
            "entity": destination.entity,
            "project": destination.project,
            "run_id": run_id,
        }
        target = f"{destination.base_url}/{destination.entity}/{destination.project}/{run_id}"
        try:
            worker_id, worker_dir = ctx.process_slot
            earlier = _earlier_wandb_runs(ctx)
            capture = poll_wandb_summary(
                **own,
                attempt_id=worker_id,
                attempt_dir=worker_dir,
                poll_seconds=source.poll_seconds,
                timeout_seconds=source.timeout_seconds,
                required_keys=query.numeric_keys,
                merged_keys=query.merged_keys,
                presence_keys=query.presence_keys,
                objective_key=query.objective_key,
                earlier=earlier,
                code=ctx.code,
                evaluation_axis=(
                    source.evaluation_axis if isinstance(source, WandbExtractor) else "_step"
                ),
                environment=ctx.environment,
                deadline=poll_deadline,
            )
            # The worker's marks are not part of the stored capture. A capture decided at the
            # poll's deadline, when an execution deadline was the binding limit, was cut short.
            deadline_verdict = capture.pop("deadline_verdict", None) is True
            if capped and deadline_verdict:
                raise DeadlineExceededError(f"W&B had not served run {target} when {stop}.")
        except (WandbPollTimeout, WandbRunMissingError) as exc:
            unanswered = isinstance(exc, WandbPollTimeout) and not exc.reached
            # The worker stops a reserve before its deadline, so the clock need not have passed
            # it for a binding execution deadline to have cut the poll short.
            error: type[ExtractorError] = (
                DeadlineExceededError
                if capped
                else EvidenceUnreadableError
                if unanswered
                else ExtractorError
            )
            if isinstance(exc, WandbRunMissingError):
                message = f"No W&B run {run_id!r} in {destination.entity}/{destination.project}."
            elif exc.reached:
                message = f"W&B run {target} was still unfinished when {stop}."
            else:
                cause = f": {exc.last_error}" if exc.last_error else ""
                message = f"W&B had not served run {target} when {stop}{cause}."
            raise error(message) from exc
        except WandbSetupError as exc:
            raise EvidenceUnreadableError(
                f"W&B authentication/setup failed for {target}: {exc.cause}."
            ) from exc
        except WandbRunTerminalError as exc:
            raise ExtractorError(
                f"W&B run {target} ended in {exc.state!r}; only finished runs can provide evidence."
            ) from exc
        # A verdict reached only at the deadline, so an execution deadline that was the binding
        # limit cut the wait short instead.
        except WandbNothingToScoreError as exc:
            raise (DeadlineExceededError if capped else NothingToScoreError)(
                f"W&B run {target} {exc.cause}."
            ) from exc
        except WandbMissingKeysError as exc:
            raise (DeadlineExceededError if capped else ExtractorError)(
                f"W&B run {target} finished without required summary key(s) {exc.missing!r} "
                f"after {exc.waited_seconds:.0f} s; available summary keys: {exc.available!r}."
            ) from exc
        except ImportError as exc:
            raise EvidenceUnreadableError(WANDB_SDK_MISSING) from exc
        except ValueError as exc:
            raise ExtractorError(f"W&B run {target}: {exc}") from exc
        except (ExtractorError, UnsafeProcessCleanupError, WorkerPreparationError):
            raise
        except (OSError, RuntimeError) as exc:
            raise EvidenceUnreadableError(str(exc)) from exc
    except DeadlineExceededError:
        raise
    except ExtractorError as exc:
        ctx.wandb_capture = exc
        raise
    source_run = capture.pop("earlier_attempt", None)
    scoring_run = own
    if isinstance(source_run, str):
        ctx.earlier_files.append(f"wandb:{source_run}")
        address: WandbRunAddress = {**own, "run_id": source_run}
        scoring_run = next((run for run in earlier if run["run_id"] == source_run), address)
    evidence: JsonObject = {
        "kind": "wandb",
        **destination._asdict(),
        "run_id": run_id,
        "constraint_keys": dict(query.constraint_keys),
        "merged_keys": list(query.merged_keys),
        "gate_keys": {identity: list(keys) for identity, keys in query.gate_keys},
        **capture,
    }
    ctx.wandb_capture = evidence, scoring_run
    return evidence, scoring_run


def _extract_wandb(
    ctx: TrialContext,
    cfg: WandbExtractor,
    provenance: JsonObject | None = None,
    *,
    deadline: float | None = None,
) -> float:
    """Read one numeric key from the shared finished W&B capture.

    :param TrialContext ctx: Attempt whose shared capture supplies the value.
    :param WandbExtractor cfg: Remote target and exact summary key.
    :param JsonObject | None provenance: Optional objective-evidence sink.
    :param float | None deadline: Absolute monotonic deadline for capture.
    :raises ExtractorError: Capture fails or the selected key is not finite numeric evidence.
    :return float: Selected metric value.
    """
    capture, scoring_run = _capture_wandb(ctx, deadline=deadline)
    try:
        value = json_float(json_path(capture, "values", cfg.metric_key), label=cfg.metric_key)
    except (ValueError, KeyError) as exc:
        raise ExtractorError(f"W&B key {cfg.metric_key!r} has no valid numeric evidence.") from exc
    if provenance is not None:
        provenance["source"] = {
            "kind": "wandb",
            "metric_key": cfg.metric_key,
            "run_id": scoring_run["run_id"],
            "evaluation": {"progress": {"axis": cfg.evaluation_axis, "value": None}},
        }
        provenance["remote_capture"] = dict(capture)
    return value


def locate_objective_position(
    ctx: TrialContext,
    cfg: ObjectiveExtractor,
    provenance: JsonObject,
    value: float,
    *,
    deadline: float | None = None,
) -> None:
    """Add an accepted W&B objective's evaluation position, left unset when history gives none.

    A read that fails to start or to decode its response leaves the position unset like one
    that finds no row, so it never voids the accepted measurement.

    :param TrialContext ctx: Accepted attempt.
    :param ObjectiveExtractor cfg: Objective extractor.
    :param JsonObject provenance: Objective evidence updated in place.
    :param float value: Objective accepted from the scoring run's summary.
    :param float | None deadline: Remaining absolute monotonic execution deadline.
    :raises UnsafeProcessCleanupError: Worker cleanup is uncertain.
    """
    if not isinstance(cfg, WandbExtractor):
        return
    progress = json_path(provenance, "source", "evaluation", "progress")
    accepted = ctx.wandb_capture
    assert isinstance(accepted, tuple) and isinstance(progress, dict)
    _, location = accepted
    worker_id, worker_dir = ctx.process_slot
    try:
        progress["value"] = locate_wandb_position(
            **location,
            attempt_id=worker_id,
            attempt_dir=worker_dir,
            poll_seconds=cfg.poll_seconds,
            timeout_seconds=cfg.timeout_seconds,
            metric_key=cfg.metric_key,
            axis=cfg.evaluation_axis,
            value=value,
            environment=ctx.environment,
            deadline=deadline,
        )
    except (OSError, ValueError, WorkerPreparationError):
        # Selection's evaluation-point check says which ranked trials have no position.
        progress["value"] = None


def _earlier_mlflow_bindings(ctx: TrialContext, binding: RunIdentity) -> list[RunBinding]:
    """Collect the bound runs of the earlier attempts that trained in the trial's directory.

    An earlier attempt that never bound a run logged nothing to merge. Its trainer-input digest
    is not compared: it covers ``{trial_dir}`` expanded, which a moved tree changes.

    :param TrialContext ctx: Attempt naming its earlier attempts, oldest first.
    :param RunIdentity binding: This attempt's verified binding, or its launch identity when
        its trainer bound no run.
    :raises ValueError: An earlier binding is unreadable or names another target or trial.
    :return list[RunBinding]: The earlier bindings, oldest first.
    """
    from phasesweep.tracking.session import BINDING_FILE, attempt_tracking_dir, read_binding

    earlier: list[RunBinding] = []
    for generation_id, attempt_id in ctx.earlier_attempts:
        directory = attempt_tracking_dir(ctx.trial_dir.parent.parent, generation_id, attempt_id)
        if not (directory / BINDING_FILE).is_file():
            continue
        prior = read_binding(directory)
        if (
            prior["attempt_id"] != attempt_id
            or prior["experiment_id"] != binding["experiment_id"]
            or prior["experiment"] != binding["experiment"]
            or prior["phase"] != binding["phase"]
        ):
            raise ValueError(
                f"The MLflow run of earlier attempt {attempt_id} was recorded for another "
                "MLflow experiment."
            )
        earlier.append(prior)
    return earlier


def _capture_mlflow(ctx: TrialContext, *, deadline: float | None) -> tuple[MlflowCapture, str]:
    """Read the trial's native MLflow histories once, after verifying the bound run.

    :param TrialContext ctx: Attempt and configured capture contract.
    :param float | None deadline: Existing execution deadline.
    :return tuple[MlflowCapture, str]: Shared frozen evidence and the objective's run ID.
    :raises DeadlineExceededError: The execution deadline stopped the capture.
    :raises EvidenceUnreadableError: MLflow gave no answer.
    :raises NothingToScoreError: A retry in a reused directory left no objective to select.
    :raises ExtractorError: Binding or remote evidence cannot be accepted.
    """
    from phasesweep.evidence.mlflow import validate_capture
    from phasesweep.tracking.mlflow import ObjectiveMissingError, request_operation
    from phasesweep.tracking.records import validate_identity
    from phasesweep.tracking.session import (
        BINDING_FILE,
        EXPECTED_BINDING_FILE,
        attempt_tracking_dir,
        gave_no_answer,
        read_attempt_binding,
        read_record,
    )

    if ctx.mlflow_capture is not None:
        return ctx.mlflow_capture
    if ctx.mlflow_settings is None or ctx.mlflow_query is None:
        raise ExtractorError("MLflow capture requires a configured target and query.")
    tracking_dir = attempt_tracking_dir(
        ctx.trial_dir.parent.parent, ctx.generation_id, ctx.attempt_id
    )
    # Managed runs are bound before launch, so only a trainer-owned run can be missing. A
    # rerun in a reused directory that never opened a run found its training finished, so
    # its trial's earlier runs are read without one.
    unbound = not (tracking_dir / BINDING_FILE).is_file()
    never_bound = (
        "The trainer never bound its MLflow run; call "
        "phasesweep.tracking.bind_mlflow_run(run_id) inside its active run."
    )
    binding: RunBinding | None = None
    try:
        if unbound and not ctx.reused:
            raise ValueError(never_bound)
        if unbound:
            identity = validate_identity(read_record(tracking_dir / EXPECTED_BINDING_FILE))
        else:
            binding = identity = read_attempt_binding(
                tracking_dir,
                generation_id=ctx.generation_id,
                attempt_id=ctx.attempt_id,
                overrides_sha256=ctx.overrides_sha256,
            )
        earlier = _earlier_mlflow_bindings(ctx, identity)
        if binding is None and not earlier:
            raise ObjectiveMissingError(never_bound)
        stop = time.monotonic() + ctx.mlflow_settings["timeout_seconds"]
        worker_id, worker_dir = ctx.process_slot
        retrieved = request_operation(
            {
                "action": "capture",
                "settings": ctx.mlflow_settings,
                "binding": binding,
                "earlier": earlier,
                "code": dict(ctx.code),
                "query": ctx.mlflow_query,
                "timeout_at": stop,
            },
            operation_id=worker_id,
            directory=worker_dir,
            environment=ctx.environment or {},
            deadline=min(stop, deadline) if deadline is not None else stop,
        )
        source_run = retrieved.pop("objective_run_id", None)
        if not isinstance(source_run, str):
            raise ValueError("MLflow capture names no run for its objective.")
        capture = validate_capture(retrieved)
    except ObjectiveMissingError as exc:
        # A retry with no usable objective gets a fresh directory on its next launch.
        if ctx.reused:
            raise NothingToScoreError(str(exc)) from exc
        raise ExtractorError(str(exc)) from exc
    except (OSError, ValueError, RuntimeError) as exc:  # every gave_no_answer error included
        if isinstance(exc, (UnsafeProcessCleanupError, WorkerPreparationError)):
            raise
        if not gave_no_answer(exc):
            raise ExtractorError(str(exc)) from exc
        if isinstance(exc, TimeoutError) and deadline is not None and time.monotonic() >= deadline:
            raise DeadlineExceededError(str(exc)) from exc
        raise EvidenceUnreadableError(str(exc)) from exc
    # The objective's selected point in an earlier attempt's run discloses the trial's result
    # the way an earlier attempt's value file does; delivery still goes to the bound run.
    if binding is None or source_run != binding["run_id"]:
        ctx.earlier_files.append(f"mlflow:{source_run}")
    ctx.mlflow_capture = capture, source_run
    return capture, source_run


def _extract_mlflow(
    ctx: TrialContext,
    cfg: MlflowExtractor,
    provenance: JsonObject | None,
    *,
    deadline: float | None = None,
) -> float:
    """Return a selected native metric and retain its native position.

    :param TrialContext ctx: Bound attempt.
    :param MlflowExtractor cfg: Metric selector.
    :param JsonObject | None provenance: Objective evidence sink.
    :param float | None deadline: Existing execution deadline.
    :return float: Selected metric value.
    """
    from phasesweep.evidence.mlflow import observation_id

    capture, source_run = _capture_mlflow(ctx, deadline=deadline)
    identity = observation_id(cfg)
    point = capture["observations"][identity]
    if provenance is not None:
        provenance["source"] = {
            "kind": "mlflow",
            "metric_key": cfg.metric_key,
            "selection": identity,
            "run_id": source_run,
            "evaluation": {
                "progress": {"axis": "step", "value": point["step"]},
                "timestamp": point["timestamp"],
            },
        }
        provenance["remote_capture"] = json_object(capture)
    return float(point["value"])


def run_extractor(
    ctx: TrialContext,
    cfg: ObjectiveExtractor,
    *,
    deadline: float | None = None,
    provenance: JsonObject | None = None,
) -> float:
    """Extract a trial value and optionally record its source evidence.

    :param TrialContext ctx: Trial identity, outputs, and shared remote captures.
    :param ObjectiveExtractor cfg: Configured extractor.
    :param float | None deadline: Absolute monotonic phase/run deadline; once past, nothing
        is read.
    :param JsonObject | None provenance: Optional sink for the provenance record.
    :raises ExtractorError: Extraction failed.
    :return float: Extracted numeric value, possibly non-finite.
    """
    if provenance is not None:
        provenance.clear()
        provenance.update(
            {
                "schema_version": EVIDENCE_PROVENANCE_SCHEMA_VERSION,
                "extractor": {
                    "kind": cfg.type,
                    "config_sha256": extractor_config_fingerprint(cfg),
                },
            }
        )
    if deadline is not None and not (deadline > time.monotonic()):
        raise DeadlineExceededError(_READ_CUT_SHORT)
    if isinstance(cfg, JsonExtractor):
        value = _extract_json(ctx, cfg, provenance)
    elif isinstance(cfg, JsonEnvelopeExtractor):
        value = _extract_json_envelope(ctx, cfg, provenance)
    elif isinstance(cfg, LogRegexExtractor):
        value = _extract_log_regex(ctx, cfg, provenance)
    elif isinstance(cfg, WandbExtractor):
        value = _extract_wandb(ctx, cfg, provenance, deadline=deadline)
    else:
        value = _extract_mlflow(ctx, cfg, provenance, deadline=deadline)
    if provenance is not None:
        provenance["recorded_at"] = utc_now_iso(timespec="seconds")
    return value


@dataclass(frozen=True)
class GateResult:
    """Result of one evidence gate evaluation."""

    gate_type: str
    passed: bool
    detail: str
    deadline_exhausted: bool = False
    # The tracker gave no answer about the evidence this gate reads; never persisted.
    evidence_unreadable: bool = False
    # The gate's file is missing or unparsed in a reused directory (:class:`NothingToScoreError`).
    nothing_to_score: bool = False


def _bounds_result(
    gate_type: str, label: str, value: float, low: float | None, high: float | None
) -> GateResult:
    """Pass a measured value that lies within optional bounds.

    :param str gate_type: The gate's configured type.
    :param str label: What was measured, for the detail.
    :param float value: The measurement.
    :param float | None low: Inclusive lower bound.
    :param float | None high: Inclusive upper bound.
    :return GateResult: The result.
    """
    if low is not None and value < low:
        return GateResult(gate_type, False, f"{label} {value} < min {low}")
    if high is not None and value > high:
        return GateResult(gate_type, False, f"{label} {value} > max {high}")
    return GateResult(gate_type, True, f"{label} {value} within bounds")


def _file_gate(
    ctx: TrialContext, gate: RequiredFileGate | Sha256Gate | ArtifactSizeGate
) -> GateResult:
    """Check the presence, digest or size of a file or directory the trainer left.

    A file gate uses retained evidence when available. On the original path, presence and size
    gates follow links out of the trial while a digest gate requires containment.

    :param TrialContext ctx: The attempt being read.
    :param RequiredFileGate | Sha256Gate | ArtifactSizeGate gate: A gate that reads no value.
    :return GateResult: The result.
    """
    directory = isinstance(gate, ArtifactSizeGate) and gate.source == "directory"
    kind = "directory" if directory else "file"
    try:
        if directory:
            path = trial_file(
                ctx.trial_dir, ctx.attempt_dir, gate.path, check="links", directory=True
            )
            retained = False
        else:
            path, retained = resolve_evidence_file(
                ctx.trial_dir,
                ctx.attempt_dir,
                gate.path,
                check="contained" if isinstance(gate, Sha256Gate) else "links",
            )
        info = path.stat()
        if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
            return GateResult(gate.type, False, f"{gate.path} is not a {kind}")
        walk = walk_directory(path) if directory else None
        size = info.st_size if walk is None else walk.size
        # What an attempt that crashed or was stopped printed is output the trial has, and no
        # fault of the attempt that is read.
        total = (
            sum(log.stat().st_size for log in _captured_logs(ctx, gate.path))
            if is_captured_stream(gate.path)
            else size
        )
        if not retained:
            _require_before_next_launch(
                ctx.next_launch,
                ctx.trial_dir,
                gate.path,
                path,
                tree_sha256=None if walk is None else walk.sha256,
            )
        digest = file_sha256(path) if isinstance(gate, Sha256Gate) else None
    except (TrialPathError, StaleEvidenceError) as exc:
        return GateResult(gate.type, False, str(exc))
    except FileNotFoundError:
        return GateResult(gate.type, False, f"{gate.path} is missing", nothing_to_score=ctx.reused)
    except OSError as exc:
        return GateResult(gate.type, False, f"could not read {gate.path}: {exc}")
    if isinstance(gate, RequiredFileGate):
        return GateResult(gate.type, True, f"{gate.path} exists")
    if isinstance(gate, Sha256Gate):
        if digest == gate.sha256:
            return GateResult(gate.type, True, f"{gate.path} sha256 matched")
        return GateResult(gate.type, False, f"{gate.path} sha256 {digest} != {gate.sha256}")
    label = f"{gate.path} {kind} size"
    enough = _bounds_result(gate.type, label, total, gate.min_bytes, None)
    small = _bounds_result(gate.type, label, size, None, gate.max_bytes)
    return small if enough.passed else enough


def _json_gate(
    ctx: TrialContext, gate: JsonEqualsGate | JsonScalarBoundGate | ArtifactSizeGate
) -> GateResult:
    """Check a value read from a JSON file: equality, numeric bounds or a byte count's bounds.

    :param TrialContext ctx: The attempt being read.
    :param JsonEqualsGate | JsonScalarBoundGate | ArtifactSizeGate gate: A gate on a JSON key.
    :return GateResult: The result.
    """
    key = gate.key
    assert key is not None  # ArtifactSizeGate requires a key with source=json
    try:
        value = load_json_value(ctx, gate.path, key)
    except Exception as exc:
        detail = (
            f"the file {_non_finite_text(exc.constant)}"
            if isinstance(exc, NonFiniteJsonConstantError)
            else str(exc)
        )
        return GateResult(
            gate.type,
            False,
            f"{gate.path}:{key} unavailable: {detail}",
            nothing_to_score=_read_failure(ctx, gate.path, exc) is NothingToScoreError,
        )
    if isinstance(gate, JsonEqualsGate):
        if type(value) is type(gate.value) and value == gate.value:
            return GateResult(gate.type, True, f"{key} == {gate.value!r}")
        return GateResult(
            gate.type,
            False,
            f"{key} was {value!r} ({type(value).__name__}), "
            f"expected {gate.value!r} ({type(gate.value).__name__})",
        )
    if isinstance(gate, ArtifactSizeGate):
        if type(value) is not int or value < 0:
            return GateResult(gate.type, False, f"{key} was not a non-negative integer: {value!r}")
        return _bounds_result(
            gate.type, f"{gate.path}:{key}", value, gate.min_bytes, gate.max_bytes
        )
    try:
        number = json_float(value, label=key)
    except ValueError as exc:
        return GateResult(gate.type, False, f"{gate.path}:{key} unavailable: {exc}")
    if not math.isfinite(number):
        return GateResult(gate.type, False, f"{key} was non-finite: {number!r}")
    return _bounds_result(gate.type, key, number, gate.min, gate.max)


def _tracker_gate(
    ctx: TrialContext, gate: WandbSummaryRequiredGate | MlflowRequiredGate, deadline: float | None
) -> GateResult:
    """Check that the attempt's tracker capture holds what the gate requires.

    :param TrialContext ctx: The attempt being read.
    :param WandbSummaryRequiredGate | MlflowRequiredGate gate: A gate on the tracker run.
    :param float | None deadline: Absolute ``time.monotonic()`` deadline for the capture.
    :return GateResult: The result; a failed capture fails the gate, marked by its cause.
    """
    try:
        if isinstance(gate, MlflowRequiredGate):
            # The capture refuses a run that lacks a required metric, param or tag.
            _capture_mlflow(ctx, deadline=deadline)
            return GateResult(gate.type, True, "MLflow metrics, parameters, and tags are present")
        capture, _ = _capture_wandb(ctx, deadline=deadline)
        present = capture["present_keys"]
    except ExtractorError as exc:
        return GateResult(
            gate.type,
            False,
            str(exc),
            deadline_exhausted=isinstance(exc, DeadlineExceededError),
            evidence_unreadable=isinstance(exc, EvidenceUnreadableError),
            nothing_to_score=isinstance(exc, NothingToScoreError),
        )
    if not isinstance(present, list):
        raise TypeError("W&B capture lists no present keys")
    missing = sorted(set(gate.keys) - set(present))
    return GateResult(
        gate.type,
        not missing,
        f"W&B summary missing keys: {missing}" if missing else "W&B summary keys present",
    )


def evaluate_gates(
    ctx: TrialContext,
    gates: list[Gate],
    *,
    deadline: float | None = None,
) -> list[GateResult]:
    """Evaluate gates in order against a finished attempt.

    A gate in :attr:`TrialContext.measured_gates` keeps the verdict the attempt was measured
    with, since the artifact it tests is gone with the trial directory or may be a later
    attempt's.

    :param TrialContext ctx: The attempt being read.
    :param list[Gate] gates: Gate configs.
    :param float | None deadline: Absolute ``time.monotonic()`` deadline; once past, each
        remaining gate fails without running.
    :return list[GateResult]: One result for each gate.
    """
    results: list[GateResult] = []
    for gate in gates:
        # The verdicts are already paired with this reading's exact gate objects.
        measured = next((result for judged, result in ctx.measured_gates if judged is gate), None)
        if deadline is not None and not (deadline > time.monotonic()):
            results.append(GateResult(gate.type, False, _READ_CUT_SHORT, deadline_exhausted=True))
        elif measured is not None:
            results.append(measured)
        elif isinstance(gate, RequiredFileGate | Sha256Gate) or (
            isinstance(gate, ArtifactSizeGate) and gate.source != "json"
        ):
            results.append(_file_gate(ctx, gate))
        elif isinstance(gate, WandbSummaryRequiredGate | MlflowRequiredGate):
            results.append(_tracker_gate(ctx, gate, deadline))
        else:
            results.append(_json_gate(ctx, gate))
    return results
