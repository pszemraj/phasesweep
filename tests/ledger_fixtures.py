"""Discover, materialize, and police the golden ledger fixtures.

The fixtures under ``tests/fixtures/ledgers`` are real on-disk PhaseSweep
output, so a test that reads one has to answer two questions before it can
assert anything: where does the copy live, and what did it look like before the
read? :func:`materialize` answers both, and :func:`forbid_file_backed_storage`
turns the "read paths never construct file-backed storage" invariant into an
error at the moment it is violated rather than a diff noticed afterwards.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, ParamSpec, Protocol

import pytest
import yaml

from phasesweep import load_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import (
    _artifact_root_binding_payload,
)
from phasesweep.engine.paths import (
    _artifact_root_binding_path,
    _artifact_root_identity,
    _generation_summary_path,
    _generation_winner_path,
    _last_successful_generation_path,
)
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.state import ARTIFACT_ROOT_ATTR
from phasesweep.runtime.json import JsonObject, json_object, json_text_list
from tests.fixtures.make_ledger_fixtures import (
    FIXTURE_ENVIRONMENT,
    LEDGER_FILENAME,
    experiment_payload,
    storage_url,
)

LEDGER_FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "ledgers"
_P = ParamSpec("_P")


class _Refusal(Protocol):
    """A stand-in constructor that records its call and always raises."""

    def __call__(self, *args: object, **kwargs: object) -> NoReturn: ...


#: Read modes a fixture can be exercised under. ``tree`` keeps the fixture's own
#: artifact root, so the artifact-root binding participates; ``ledger-only``
#: points the same ledger at a workdir that has never existed, which is what a
#: fresh checkout reading an inherited ledger actually looks like.
LEDGER_MODES = ("tree", "ledger-only")


def append_journal_tail(path: Path, tail: bytes) -> tuple[bytes, bytes]:
    """Append caller-supplied bytes and return the complete and damaged journal contents."""
    complete = path.read_bytes()
    damaged = complete + tail
    path.write_bytes(damaged)
    return complete, damaged


#: One snapshot entry: ``st_mode`` file-type and permission bits, then the
#: contents -- file bytes, a symlink's target, or ``None`` for anything else.
TreeEntry = tuple[int, bytes | str | None]


def tree_snapshot(root: Path) -> dict[str, TreeEntry]:
    """Snapshot every entry below ``root``: its type, permission bits, and contents.

    A read path writes when it creates a directory, even an empty one, or
    changes a mode, not only when it changes file bytes, so all three are
    recorded, along with ``root`` itself as ``"."``. Timestamps are left out:
    reads legitimately move atimes, and mtimes would make the snapshot noisy.

    :param Path root: Directory to snapshot.
    :return dict[str, TreeEntry]: POSIX relative path to its entry.
    """
    snapshot: dict[str, TreeEntry] = {}
    for path in [root, *sorted(root.rglob("*"))]:
        info = path.lstat()
        content: bytes | str | None = None
        if stat.S_ISREG(info.st_mode):
            content = path.read_bytes()
        elif stat.S_ISLNK(info.st_mode):
            content = os.readlink(path)
        mode = stat.S_IFMT(info.st_mode) | stat.S_IMODE(info.st_mode)
        snapshot[path.relative_to(root).as_posix()] = (mode, content)
    return snapshot


def tree_changes(before: dict[str, TreeEntry], after: dict[str, TreeEntry]) -> dict[str, str]:
    """Describe how one tree snapshot differs from another.

    :param dict[str, TreeEntry] before: Earlier :func:`tree_snapshot` snapshot.
    :param dict[str, TreeEntry] after: Later snapshot of the same root.
    :return dict[str, str]: Relative path to ``"added"``, ``"removed"``,
        ``"rewritten"``, or a mode change, for every entry that differs.
    """
    diff = {path: "added" for path in after.keys() - before.keys()}
    diff.update({path: "removed" for path in before.keys() - after.keys()})
    for path in before.keys() & after.keys():
        (old_mode, old_content), (new_mode, new_content) = before[path], after[path]
        changed = ["rewritten"] if old_content != new_content else []
        if old_mode != new_mode:
            changed.append(f"mode {old_mode:o} -> {new_mode:o}")
        if changed:
            diff[path] = ", ".join(changed)
    return diff


@contextlib.contextmanager
def readonly_tree(root: Path) -> Iterator[None]:
    """Fail when anything below ``root`` changes before the block exits.

    A tree several tests share is read-only by construction: the first test
    that writes to it fails here, naming what it changed, instead of leaving a
    later reader to fail on state it never set up.

    :param Path root: Shared directory the block must leave as it found it.
    :return Iterator[None]: Context in which ``root`` is only read.
    """
    before = tree_snapshot(root)
    yield
    changes = tree_changes(before, tree_snapshot(root))
    if changes:
        pytest.fail(f"a test changed the shared read-only tree {root}: {changes}")


@dataclass(frozen=True)
class LedgerFixture:
    """One committed golden ledger fixture and its manifest."""

    name: str
    path: Path
    manifest: JsonObject

    @property
    def modes(self) -> tuple[str, ...]:
        """Return the read modes this fixture declares.

        :return tuple[str, ...]: Declared modes, possibly empty.
        """
        modes = json_text_list(self.manifest["modes"])
        assert modes is not None, f"{self.name} manifest modes are not a list of strings"
        return tuple(modes)

    def expected(self, mode: str) -> str:
        """Return the verdict this fixture owes a read path in one mode.

        :param str mode: ``"tree"`` or ``"ledger-only"``.
        :return str: ``"ok"``, ``"schema-mismatch"``, or ``"root-conflict"``.
        """
        expect = self.manifest["expect"]
        assert isinstance(expect, dict), f"{self.name} manifest expect is not an object"
        return str(expect[mode])


@dataclass(frozen=True)
class Materialized:
    """A fixture copied into a temporary tree, ready to be read."""

    root: Path
    experiment: Experiment
    config_path: Path
    ledger_path: Path
    before: dict[str, TreeEntry]

    def unchanged(self) -> bool:
        """Return whether the materialized tree is exactly as materialization left it.

        :return bool: ``True`` when no entry below ``root`` was added, removed,
            rewritten, or re-moded since materialization.
        """
        return tree_snapshot(self.root) == self.before

    def changes(self) -> dict[str, str]:
        """Describe how the materialized tree differs from its snapshot.

        :return dict[str, str]: Relative path to what changed, per
            :func:`tree_changes`.
        """
        return tree_changes(self.before, tree_snapshot(self.root))


def discover_ledger_fixtures() -> list[LedgerFixture]:
    """Load every committed golden ledger fixture, in name order.

    :return list[LedgerFixture]: Fixtures with their parsed manifests.
    :raises FileNotFoundError: A fixture directory carries no manifest.
    """
    fixtures: list[LedgerFixture] = []
    for path in sorted(LEDGER_FIXTURE_ROOT.iterdir()):
        if not path.is_dir():
            continue
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{path} has no manifest.json; regenerate the fixtures")
        fixtures.append(
            LedgerFixture(
                name=path.name,
                path=path,
                manifest=json_object(json.loads(manifest_path.read_text(encoding="utf-8"))),
            )
        )
    return fixtures


def fixture_by_name(name: str) -> LedgerFixture:
    """Return one committed fixture by name.

    :param str name: Fixture directory name.
    :return LedgerFixture: The matching fixture.
    :raises KeyError: No committed fixture carries that name.
    """
    for fixture in discover_ledger_fixtures():
        if fixture.name == name:
            return fixture
    raise KeyError(f"no golden ledger fixture named {name!r}")


def copy_fixture(name: str, dest: Path) -> Path:
    """Copy one committed fixture tree to a writable location.

    The MCP run store is a private namespace whose permissions git cannot
    carry, so it is restored here rather than left at the checkout's umask.

    :param str name: Fixture directory name.
    :param Path dest: Destination directory, which must not already exist.
    :return Path: The copied fixture root.
    """
    shutil.copytree(fixture_by_name(name).path, dest)
    mcp_state = dest / "mcp_state"
    if mcp_state.is_dir():
        mcp_state.chmod(0o700)
        for child in mcp_state.rglob("*"):
            if child.is_dir():
                child.chmod(0o700)
    return dest


def pin_fixture_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give this process the base environment the fixture's trials were generated under.

    A test that resumes a fixture study and allocates new trials passes the environment
    cohort check only from that environment, since each recorded trial holds its tracked
    values.

    :param pytest.MonkeyPatch monkeypatch: The test's monkeypatch, which undoes the pin.
    """
    for name, value in FIXTURE_ENVIRONMENT.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def write_fixture_config(config_path: Path, *, ledger_dir: Path, workdir: Path) -> Experiment:
    """Write and load the fixture experiment config for a materialized copy.

    The config comes from the same builder the generator used, with only the
    two paths substituted. Neither path is part of the experiment's semantic
    fingerprint, and the builder pins the trainer cwd, so a fixture the current
    generator produced reports ``published_config_matches_current`` from any
    checkout path.

    :param Path config_path: Where to write the YAML.
    :param Path ledger_dir: Directory holding the copied ledger file.
    :param Path workdir: Artifact-root parent this read should use.
    :return Experiment: Parsed experiment config.
    """
    payload = experiment_payload(
        storage_url=storage_url(ledger_dir),
        workdir=workdir,
    )
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return load_experiment(config_path)


def _rebind(experiment: Experiment, schema_version: int | None) -> None:
    """Rewrite a copied artifact-root binding for its new absolute location.

    The binding records the absolute artifact root and a digest of the storage
    identity, so a copied tree's binding names the generation-time paths and
    would fail ownership validation for reasons that have nothing to do with
    the format boundary under test. Rewriting it restores the fixture's
    *intended* difference -- its ``schema_version`` -- and nothing else.

    :param Experiment experiment: Experiment owning the copied artifact root.
    :param int | None schema_version: Schema version the fixture records.
    """
    path = _artifact_root_binding_path(experiment)
    if not path.is_file():
        return
    payload = _artifact_root_binding_payload(experiment)
    payload["schema_version"] = schema_version
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _rebind_studies(experiment: Experiment, ledger: Path) -> None:
    """Point a copied journal's study root bindings at the copied artifact root.

    The reverse half of :func:`_rebind`. Each study records the absolute root
    it publishes into, so a copied study still names the generation-time tree,
    and a reader that checks per-study ownership would refuse the copy for a
    reason unrelated to the format boundary under test. Only that recorded
    value is rewritten; each journal op is re-encoded exactly as Optuna writes
    it, so everything else stays byte-identical.

    :param Experiment experiment: Experiment owning the copied artifact root.
    :param Path ledger: Copied ``study.journal``.
    """
    root = _artifact_root_identity(experiment)
    lines = ledger.read_text(encoding="utf-8").splitlines(keepends=True)
    rebound: list[str] = []
    for line in lines:
        if ARTIFACT_ROOT_ATTR in line:
            op = json.loads(line)
            attrs = op.get("user_attr")
            if "trial_id" not in op and isinstance(attrs, dict) and ARTIFACT_ROOT_ATTR in attrs:
                attrs[ARTIFACT_ROOT_ATTR] = root
                ending = line[len(line.rstrip("\n")) :]
                line = json.dumps(op, separators=(",", ":")) + ending
        rebound.append(line)
    ledger.write_text("".join(rebound), encoding="utf-8")


def materialize(name: str, tmp_path: Path, *, mode: str) -> Materialized:
    """Copy one fixture into ``tmp_path`` and build the config that reads it.

    ``tree`` mode copies the whole fixture, so the read sees the ledger *and*
    the artifact root that claimed it. ``ledger-only`` copies just the ledger
    and points the experiment at a workdir that does not exist, which is the
    case a binding cannot answer and the ledger format scan must.

    The config file and any MCP state a caller needs live beside ``root``, not
    inside it, so ``root`` holds fixture bytes and nothing else.

    :param str name: Fixture directory name.
    :param Path tmp_path: Per-test temporary directory.
    :param str mode: ``"tree"`` or ``"ledger-only"``.
    :return Materialized: Copied tree, its experiment, and its byte snapshot.
    :raises ValueError: ``mode`` is not a supported read mode.
    """
    if mode not in LEDGER_MODES:
        raise ValueError(f"unsupported ledger fixture mode: {mode!r}")
    fixture = fixture_by_name(name)
    root = tmp_path / "fixture"
    if mode == "tree":
        copy_fixture(name, root)
        workdir = root / "artifact_root"
    else:
        root.mkdir()
        shutil.copytree(fixture.path / "ledger", root / "ledger")
        # Never created: a read path that materializes it has written.
        workdir = root / "unvisited_workdir"
    experiment = write_fixture_config(
        tmp_path / "experiment.yaml",
        ledger_dir=root / "ledger",
        workdir=workdir,
    )
    if mode == "tree":
        binding_version = fixture.manifest["binding_schema_version"]
        assert binding_version is None or isinstance(binding_version, int)
        _rebind(experiment, binding_version)
        _rebind_studies(experiment, root / "ledger" / LEDGER_FILENAME)
    return Materialized(
        root=root,
        experiment=experiment,
        config_path=tmp_path / "experiment.yaml",
        ledger_path=root / "ledger" / LEDGER_FILENAME,
        before=tree_snapshot(root),
    )


def published_generation_id(
    experiment: Experiment, *, raise_on_manifest_error: bool = False
) -> str | None:
    """Return the last-success generation id when its publication validates.

    :param Experiment experiment: Experiment whose pointer is resolved.
    :param bool raise_on_manifest_error: Re-raise a manifest failure instead of
        returning ``None``.
    :return str | None: The validated generation id, or ``None`` when nothing
        usable is published.
    """
    pointer = _resolve_publication_pointer(
        experiment, raise_on_manifest_error=raise_on_manifest_error
    )
    return pointer.generation_id if pointer.state == "ok" else None


def golden_publication(tmp_path: Path) -> tuple[Experiment, str]:
    """Copy the golden one-generation publication for a test that needs a tree, not a sweep.

    :param Path tmp_path: Per-test temporary directory.
    :return tuple[Experiment, str]: The experiment reading the copy and its
        published generation id.
    """
    experiment = materialize("current-journal", tmp_path, mode="tree").experiment
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    return experiment, generation_id


def reanchor_summary_pointer(pointer_path: Path, summary_path: Path) -> None:
    """Point a publication pointer at ``summary_path``'s exact bytes."""
    pointer = yaml.safe_load(pointer_path.read_text())
    content = summary_path.read_bytes()
    pointer["summary_size_bytes"] = len(content)
    pointer["summary_sha256"] = hashlib.sha256(content).hexdigest()
    pointer_path.write_text(yaml.safe_dump(pointer, sort_keys=False))


def winner_payload(experiment: Experiment, generation_id: str, phase: str = "p") -> JsonObject:
    """Read one phase's raw winner payload from the selected generation.

    :param Experiment experiment: Experiment holding the publication.
    :param str generation_id: Generation whose winner is read.
    :param str phase: Phase owning the winner, defaults to ``p``.
    :return JsonObject: The winner YAML mapping, without publication validation.
    """
    loaded = yaml.safe_load(_generation_winner_path(experiment, generation_id, phase).read_text())
    assert isinstance(loaded, dict)
    return loaded


def published_survivorship(experiment: Experiment) -> JsonObject:
    """Read the survivorship check that phase ``p``'s published winner records.

    :param Experiment experiment: Experiment holding the publication.
    :return JsonObject: The check's verdict and counts.
    """
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    confound = winner_payload(experiment, generation_id)["confound"]
    assert isinstance(confound, dict)
    checks = confound["checks"]
    assert isinstance(checks, dict)
    survivorship = checks["survivorship"]
    assert isinstance(survivorship, dict)
    return survivorship


def reseal_winner(
    experiment: Experiment,
    generation_id: str,
    winner: JsonObject,
    *,
    phase: str = "p",
    mirror_summary: bool = False,
) -> None:
    """Rewrite a phase winner and re-anchor the manifest to its new bytes.

    The hashes then match, so only payload validation can refuse the winner.

    :param Experiment experiment: Experiment whose golden publication is rewritten.
    :param str generation_id: Published generation holding the winner.
    :param JsonObject winner: Replacement winner payload.
    :param str phase: Phase owning the winner, defaults to ``p``.
    :param bool mirror_summary: Also write the winner's ``winner_source`` into the
        summary's own per-phase copy, so the two copies agree and the summary
        cross-check cannot be the reason the winner is refused.
    """
    winner_path = _generation_winner_path(experiment, generation_id, phase)
    winner_path.write_text(yaml.safe_dump(dict(winner), sort_keys=False))
    summary_path = _generation_summary_path(experiment, generation_id)
    summary = yaml.safe_load(summary_path.read_text())
    artifact = next(
        item for item in summary["artifacts"] if item["kind"] == "winner" and item["phase"] == phase
    )
    artifact["sha256"] = hashlib.sha256(winner_path.read_bytes()).hexdigest()
    if mirror_summary:
        winner_source = winner["winner_source"]
        assert isinstance(winner_source, dict)
        phase_item = next(item for item in summary["phases"] if item["name"] == phase)
        phase_item["winner_source"] = dict(winner_source)
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    reanchor_summary_pointer(_last_successful_generation_path(experiment), summary_path)


def republish_as_incomplete(experiment: Experiment, phase: str = "p") -> None:
    """Reseal the last-success publication so ``phase``'s winner is a partial result that still validates."""
    generation = published_generation_id(experiment)
    assert generation is not None
    winner = winner_payload(experiment, generation, phase)
    completion = winner["completion"]
    assert isinstance(completion, dict)
    completion["incomplete"] = True
    summary_path = _generation_summary_path(experiment, generation)
    summary = yaml.safe_load(summary_path.read_text())
    (mirrored,) = [entry for entry in summary["phases"] if entry["name"] == phase]
    mirrored["completion"]["incomplete"] = True
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    reseal_winner(experiment, generation, winner, phase=phase)


def forbid_file_backed_storage(
    monkeypatch: pytest.MonkeyPatch, *, allow_memory_studies: bool = False
) -> list[str]:
    """Reject and record file-backed storage construction during read-path tests.

    Patch RDBStorage, JournalFileBackend, create_study, and read-write sqlite connections.
    Allow load_study and JournalStorage over an in-memory snapshot. The attempts list
    retains evidence even when a read path catches the injected exception.

    :param pytest.MonkeyPatch monkeypatch: Fixture installing the patches.
    :param bool allow_memory_studies: Allow create_study only when no storage is supplied.
    :return list[str]: Construction attempts, appended as they occur.
    """
    from optuna.storages._rdb.storage import RDBStorage
    from optuna.storages.journal._file import JournalFileBackend

    attempts: list[str] = []

    def refuse(label: str) -> _Refusal:
        """Build a replacement constructor that records and refuses every call.

        :param str label: Name reported in the recorded attempt.
        :return _Refusal: Callable to install in place of the real constructor.
        """

        def constructor(*args: object, **kwargs: object) -> NoReturn:
            """Record this construction attempt and refuse it.

            :raises AssertionError: Always; a read path must never get here.
            """
            detail = f"{label}({args[1:]!r}, {kwargs!r})" if args else f"{label}({kwargs!r})"
            attempts.append(detail)
            raise AssertionError(f"read path constructed file-backed storage: {detail}")

        return constructor

    monkeypatch.setattr(RDBStorage, "__init__", refuse("RDBStorage"))
    monkeypatch.setattr(JournalFileBackend, "__init__", refuse("JournalFileBackend"))

    import optuna

    refused_create_study = refuse("optuna.create_study")
    real_create_study = optuna.create_study

    def guarded_create_study(*args: object, **kwargs: object) -> optuna.Study:
        """Build only a storage-less study, when the caller allowed one.

        :raises AssertionError: The study would be stored, or memory studies are not allowed.
        """
        storage = args[0] if args else kwargs.get("storage")
        if allow_memory_studies and storage is None:
            return real_create_study(*args, **kwargs)
        return refused_create_study(*args, **kwargs)

    monkeypatch.setattr(optuna, "create_study", guarded_create_study)

    def read_only(
        real_connect: Callable[_P, sqlite3.Connection],
    ) -> Callable[_P, sqlite3.Connection]:
        """Wrap ``sqlite3.connect`` so only read-only URI connections reach it.

        :param Callable[_P, sqlite3.Connection] real_connect: The real ``sqlite3.connect``.
        :return Callable[_P, sqlite3.Connection]: The guarded replacement.
        """

        def guarded_connect(*args: _P.args, **kwargs: _P.kwargs) -> sqlite3.Connection:
            """Allow only read-only URI connections, recording and refusing the rest.

            :return sqlite3.Connection: The real read-only connection.
            :raises AssertionError: The connection was not an explicit ``mode=ro`` URI.
            """
            database = args[0] if args else kwargs.get("database")
            if not kwargs.get("uri") or "mode=ro" not in str(database):
                detail = f"sqlite3.connect({database!r}, uri={kwargs.get('uri')!r})"
                attempts.append(detail)
                raise AssertionError(f"read path opened SQLite read-write: {detail}")
            return real_connect(*args, **kwargs)

        return guarded_connect

    monkeypatch.setattr(sqlite3, "connect", read_only(sqlite3.connect))
    return attempts
