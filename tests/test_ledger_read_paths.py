"""Every read path, against the golden ledger, writes nothing and refuses honestly.

Two durability invariants meet here. A read path never creates a study and
never constructs file-backed storage, invariant 6 ("Read paths construct and
write nothing"); and it validates the artifact-root binding and then the
ledger format *before* any bind, claim, or open, leaving the bytes untouched
when it refuses, invariant 2 ("Validation writes nothing"). The golden
fixture archive under ``tests/fixtures/ledgers`` holds real PhaseSweep output
that tests extract for these checks, rather than bytes a test invented.

``mcp-recover-inspect`` is held to the weaker half on purpose: recovery
preflight legitimately needs live ``Study`` objects, so it is not under the
constructor ban. Its invariant is "validate before open, and leave the bytes
unchanged", which it satisfies by going through the ledger handle like every
other read path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.search import Sampler, grid_cardinality
from phasesweep.engine.errors import ArtifactRootConflictError, TrialTargetRefusedError
from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint, _phase_fingerprint
from phasesweep.engine.preview import validate_trial_targets
from phasesweep.engine.read import read_result, read_status, read_trial_tables
from phasesweep.engine.state import STUDY_SCHEMA_ATTR
from phasesweep.formats import ARTIFACT_ROOT_BINDING_SCHEMA_VERSION, STUDY_SCHEMA_VERSION
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.snapshots import capture_result_snapshot
from tests.conftest import invoke_cli_boundary
from tests.fixtures.make_ledger_fixtures import pack_fixture
from tests.ledger_fixtures import (
    LEDGER_MODES,
    Materialized,
    discover_ledger_fixtures,
    fixture_by_name,
    forbid_file_backed_storage,
    materialize,
    tree_changes,
    tree_snapshot,
)
from tests.mcp_helpers import stage_dead_run

if TYPE_CHECKING:
    from _pytest.mark.structures import ParameterSet

pytestmark = pytest.mark.contract

#: Every fixture this matrix requires. A missing entry means an incomplete
#: regeneration, not a smaller matrix, so it is asserted by name.
REQUIRED_FIXTURES = ("current-journal",)

#: Read paths that must not construct file-backed storage at all.
PURE_READ_PATHS = (
    "engine-read_status",
    "engine-read_result",
    "engine-read_trial_tables",
    "engine-validate_trial_targets",
    "cli-status",
    "cli-status-trials",
    "cli-show-winners",
    "mcp-snapshot",
    "engine-run_dry_run",
    "cli-run-dry-run",
)
#: Dry runs, which preview their example command on a throwaway study that has no
#: storage, so they may call ``optuna.create_study`` for that one study and no other.
DRY_RUN_READ_PATHS = ("engine-run_dry_run", "cli-run-dry-run")
#: Recovery preflight, which needs live studies and is only held to
#: bytes-unchanged plus its verdict.
RECOVERY_READ_PATH = "mcp-recover-inspect"
READ_PATHS = (*PURE_READ_PATHS, RECOVERY_READ_PATH)

#: Operator-facing phrase that identifies a study-owned-elsewhere refusal on a
#: text-only surface.
_STUDY_OWNED_ELSEWHERE_PHRASE = "publishes into artifact root"

#: The verdict a ``ledger-only`` cell owes on the paths that act for a launch: recovery,
#: which reaps through the studies it opens, and the dry run, which refuses what a launch
#: refuses. A ``ledger-only`` read points the ledger at a workdir that never existed, so
#: each study the ledger's own run bound belongs to another root. Every other read path
#: accepts the cell.
_LAUNCH_LEDGER_ONLY_VERDICTS = {"ok": "study-owned-elsewhere"}


def _classify_message(message: str) -> str:
    """Map an operator-facing diagnostic to its fixture verdict.

    :param str message: Rendered diagnostic from the CLI boundary or recovery.
    :return str: ``"study-owned-elsewhere"`` or ``"unclassified: <message>"``.
    """
    if _STUDY_OWNED_ELSEWHERE_PHRASE in message:
        return "study-owned-elsewhere"
    if "No study directory at" in message:
        return "study-absent"
    return f"unclassified: {message}"


def _cli_verdict(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> str:
    """Run one CLI command through the real process boundary and classify it.

    The boundary is what turns a refusal into an operator diagnostic and an
    exit status, which is exactly the verdict under test here.

    :param list[str] argv: Arguments following the program name.
    :param pytest.MonkeyPatch monkeypatch: Fixture used to set ``sys.argv``.
    :param pytest.CaptureFixture[str] capsys: Fixture capturing the diagnostic.
    :return str: ``"ok"`` on exit 0, otherwise the diagnostic's verdict.
    """
    code = invoke_cli_boundary(argv, monkeypatch)
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err, captured.err
    return "ok" if code == 0 else _classify_message(captured.err)


def _recover_inspect(materialized: Materialized, tmp_path: Path) -> tuple[str, dict[str, str]]:
    """Run MCP recovery preflight over a materialized fixture and classify it.

    The run store lives beside the fixture copy, so building it cannot show up
    as a change to the fixture's bytes; it is snapshotted on its own once
    built, because preflight must leave it untouched too. The handle names a
    long-dead PID with a mismatched start time and is marked cleanup-uncertain,
    which is the state that makes preflight load the phase studies.

    :param Materialized materialized: Copied fixture and its config.
    :param Path tmp_path: Per-test temporary directory.
    :return tuple[str, dict[str, str]]: ``"ok"`` when preflight reported,
        otherwise its verdict; and how preflight changed the MCP state
        directory, empty when it did not.
    """
    state_dir = tmp_path / "mcp-state"
    run_id = "golden-ledger-recover"
    stage_dead_run(
        RunStore(state_dir),
        run_id,
        materialized.config_path,
        materialized.experiment.experiment,
        cleanup_uncertain=True,
    )
    state_before = tree_snapshot(state_dir)
    messages: list[str] = []
    try:
        recover_run(state_dir, run_id, confirm=False, emit=messages.append)
    except RunRecoveryError as exc:
        verdict = _classify_message(str(exc))
    else:
        assert messages, "recovery preflight reported nothing"
        verdict = "ok"
    return verdict, tree_changes(state_before, tree_snapshot(state_dir))


def _mode_cells() -> list[ParameterSet]:
    """Build the fixture x mode half of the matrix.

    :return list[ParameterSet]: One parameter set per readable fixture/mode pair.
    """
    return [
        pytest.param(fixture.name, mode, id=f"{fixture.name}-{mode}")
        for fixture in discover_ledger_fixtures()
        for mode in fixture.modes
    ]


@pytest.mark.parametrize("read_path", READ_PATHS)
@pytest.mark.parametrize(("fixture_name", "mode"), _mode_cells())
def test_read_path_never_constructs_file_backed_storage_or_writes_bytes(
    fixture_name: str,
    mode: str,
    read_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A read over a golden ledger reaches the right verdict without writing."""
    fixture = fixture_by_name(fixture_name)
    expected = fixture.expected(mode)
    if mode == "ledger-only" and read_path in {
        "cli-status",
        "cli-status-trials",
        "cli-show-winners",
    }:
        expected = "study-absent"
    if mode == "ledger-only" and read_path in {RECOVERY_READ_PATH, *DRY_RUN_READ_PATHS}:
        expected = _LAUNCH_LEDGER_ONLY_VERDICTS.get(expected, expected)
    materialized = materialize(fixture_name, tmp_path, mode=mode)
    state_changes: dict[str, str] = {}

    if read_path == RECOVERY_READ_PATH:
        verdict, state_changes = _recover_inspect(materialized, tmp_path)
    else:
        attempts = forbid_file_backed_storage(
            monkeypatch, allow_memory_studies=read_path in DRY_RUN_READ_PATHS
        )
        verdict = "ok"
        if read_path == "engine-read_status":
            read_status(materialized.experiment)
        elif read_path == "engine-read_result":
            read_result(materialized.experiment)
        elif read_path == "engine-read_trial_tables":
            read_trial_tables(materialized.experiment)
        elif read_path == "engine-validate_trial_targets":
            experiment = materialized.experiment.model_copy(
                update={
                    "phases": [
                        phase.model_copy(
                            update={
                                "sampler": Sampler(type="grid"),
                                "n_trials": phase.n_trials + grid_cardinality(phase),
                            }
                        )
                        for phase in materialized.experiment.phases
                    ]
                }
            )
            with pytest.raises(TrialTargetRefusedError, match="n_trials"):
                validate_trial_targets(experiment)
        elif read_path == "mcp-snapshot":
            capture_result_snapshot(materialized.experiment)
        elif read_path == "cli-status":
            verdict = _cli_verdict(["status", str(materialized.config_path)], monkeypatch, capsys)
        elif read_path == "cli-status-trials":
            verdict = _cli_verdict(
                ["status", str(materialized.config_path), "--trials"], monkeypatch, capsys
            )
        elif read_path == "cli-show-winners":
            verdict = _cli_verdict(
                ["show-winners", str(materialized.config_path)], monkeypatch, capsys
            )
        elif read_path == "engine-run_dry_run":
            try:
                run_experiment(materialized.experiment, dry_run=True)
            except ArtifactRootConflictError as exc:
                verdict = _classify_message(str(exc))
        elif read_path == "cli-run-dry-run":
            verdict = _cli_verdict(
                ["run", str(materialized.config_path), "--dry-run"], monkeypatch, capsys
            )
        else:  # pragma: no cover - guarded by READ_PATHS
            raise AssertionError(f"unknown read path: {read_path}")
        assert attempts == [], f"{read_path} constructed file-backed storage: {attempts}"

    assert verdict == expected, f"{read_path} over {fixture_name} ({mode}) returned {verdict!r}"
    assert materialized.unchanged(), (
        f"{read_path} over {fixture_name} ({mode}) changed bytes: {materialized.changes()}"
    )
    assert state_changes == {}, f"{read_path} changed the MCP state directory: {state_changes}"


def test_dry_run_over_the_current_golden_ledger_replays_its_finished_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dry run replays the fixture's finished phase and hands out its real winner."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    attempts = forbid_file_backed_storage(monkeypatch, allow_memory_studies=True)

    winners = run_experiment(materialized.experiment, dry_run=True)

    assert attempts == []
    assert winners["p"].trial_number != -1
    assert materialized.unchanged(), materialized.changes()


def test_current_fixture_carries_this_release_format(tmp_path: Path) -> None:
    """The reference fixture still declares the schema versions this release writes."""
    fixture_name = "current-journal"
    fixture = fixture_by_name(fixture_name)
    materialized = materialize(fixture_name, tmp_path, mode="tree")
    ledger = materialized.ledger_path

    stamps = [
        record["user_attr"][STUDY_SCHEMA_ATTR]
        for record in (
            json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line
        )
        if record.get("op_code") == 2 and STUDY_SCHEMA_ATTR in record.get("user_attr", {})
    ]

    assert stamps == [STUDY_SCHEMA_VERSION], (
        f"{fixture_name} stamps {stamps}, not the current study schema "
        f"{STUDY_SCHEMA_VERSION}; regenerate tests/fixtures/ledgers/{fixture_name}.zip"
    )
    assert fixture.manifest["binding_schema_version"] == ARTIFACT_ROOT_BINDING_SCHEMA_VERSION, (
        f"{fixture_name} records binding schema "
        f"{fixture.manifest['binding_schema_version']}, not the current "
        f"{ARTIFACT_ROOT_BINDING_SCHEMA_VERSION}; regenerate tests/fixtures/ledgers/{fixture_name}.zip"
    )


@pytest.mark.parametrize(
    "fixture_name",
    [
        fixture.name
        for fixture in discover_ledger_fixtures()
        if fixture.manifest["backend"] is not None
    ],
)
def test_fixture_fingerprints_do_not_depend_on_the_working_directory(
    fixture_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fixture's stored fingerprints match its config from any checkout path.

    An unset ``execution.cwd`` fingerprints the invocation directory, so a
    fixture generated that way matches its own config only when read from the
    generating checkout. Every other clone -- CI's included -- then sees a
    changed phase config wherever a read or resume compares fingerprints.
    """
    materialized = materialize(fixture_name, tmp_path, mode="tree")
    monkeypatch.chdir(tmp_path)
    experiment = materialized.experiment
    (phase,) = experiment.phases
    generations = materialized.root / "artifact_root" / experiment.experiment / "generations"
    (generation,) = sorted(generations.iterdir())

    winner = yaml.safe_load((generation / "phases" / phase.name / "winner.yaml").read_text())
    summary = yaml.safe_load((generation / "summary.yaml").read_text())
    assert winner["phase_fingerprint"] == _phase_fingerprint(experiment, phase, {})
    assert summary["config_fingerprint"] == _experiment_semantic_fingerprint(experiment)


def test_fixture_archive_is_deterministic_and_contains_sorted_files(tmp_path: Path) -> None:
    """Packing identical fixture bytes yields identical archives with sorted file members only."""
    root = tmp_path / "tree"
    (root / "a").mkdir(parents=True)
    members = ("z.txt", "a/inner.txt", "a.txt")
    for name in members:
        (root / name).write_text(name, encoding="utf-8")
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"

    pack_fixture(root, first)
    pack_fixture(root, second)

    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert archive.namelist() == sorted(members)
        assert all(not member.is_dir() for member in archive.infolist())


def test_required_ledger_fixtures_are_present() -> None:
    """Every fixture the matrix depends on is present."""
    present = tuple(fixture.name for fixture in discover_ledger_fixtures())
    assert present == REQUIRED_FIXTURES


def test_every_ledger_fixture_is_documented() -> None:
    """Each fixture records its provenance and read modes and appears in the inventory README.

    A fixture with a ledger must declare a read mode, or the matrix silently
    drops it; one without a ledger has nothing to read.
    """
    readme = (Path(__file__).resolve().parent / "fixtures" / "ledgers" / "README.md").read_text(
        encoding="utf-8"
    )
    for fixture in discover_ledger_fixtures():
        produced_by = fixture.manifest.get("produced_by")
        assert isinstance(produced_by, dict) and produced_by.get("phasesweep_git"), (
            f"{fixture.name} has no produced_by provenance"
        )
        assert fixture.name in readme, f"{fixture.name} is missing from the fixture README"

        modes = fixture.modes
        assert len(set(modes)) == len(modes) and set(modes) <= set(LEDGER_MODES), (
            f"{fixture.name} declares modes {modes}; each must be one of {LEDGER_MODES}, once"
        )
        assert set(fixture.manifest["expect"]) == set(modes), (
            f"{fixture.name} expects verdicts for {sorted(fixture.manifest['expect'])}, "
            f"but declares modes {modes}"
        )
        if fixture.manifest["backend"] is None:
            assert modes == (), f"{fixture.name} has no ledger, yet declares modes {modes}"
        else:
            assert modes, f"{fixture.name} has a ledger but declares no read mode"
