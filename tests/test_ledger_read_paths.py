"""Every read command, against the golden ledger, writes nothing and refuses honestly.

The fixture archive under ``tests/fixtures/ledgers`` holds real PhaseSweep output rather than
bytes a test invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phasesweep.engine.state import STUDY_SCHEMA_ATTR
from phasesweep.formats import ARTIFACT_ROOT_BINDING_SCHEMA_VERSION, STUDY_SCHEMA_VERSION
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.snapshots import capture_result_snapshot
from tests.conftest import invoke_cli_boundary
from tests.ledger_fixtures import (
    fixture_by_name,
    forbid_file_backed_storage,
    materialize,
    tree_changes,
    tree_snapshot,
)
from tests.mcp_helpers import stage_dead_run, write_mcp_catalog

pytestmark = pytest.mark.contract

#: What the paths that act for a launch say of studies another artifact root's run bound.
_OWNED_ELSEWHERE = "ran in artifact root"


@pytest.mark.parametrize(
    ("command", "mode", "refusal"),
    [
        (("status",), "tree", None),
        (("status", "--trials"), "tree", None),
        (("show-winners",), "tree", None),
        (("run", "--dry-run"), "tree", None),
        (("run", "--dry-run"), "ledger-only", _OWNED_ELSEWHERE),
        (("mcp-snapshot",), "tree", None),
    ],
    ids=["status", "trials", "show-winners", "dry-run", "dry-run-ledger-only", "mcp-snapshot"],
)
def test_read_path_never_constructs_file_backed_storage_or_writes_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: tuple[str, ...],
    mode: str,
    refusal: str | None,
) -> None:
    """A read of a finished tree, or of its journal from another workdir, reaches its verdict without opening the journal for writing or changing a byte."""
    materialized = materialize("current-journal", tmp_path, mode=mode)
    # A dry run previews its example command on a throwaway study that has no storage.
    attempts = forbid_file_backed_storage(monkeypatch, allow_memory_studies="--dry-run" in command)

    if command == ("mcp-snapshot",):
        capture_result_snapshot(materialized.experiment)
    else:
        name, *flags = command
        code = invoke_cli_boundary([name, str(materialized.config_path), *flags], monkeypatch)
        stderr = capsys.readouterr().err
        assert code == (0 if refusal is None else 1), stderr
        assert refusal is None or refusal in stderr

    assert attempts == []
    assert materialized.unchanged(), materialized.changes()


@pytest.mark.parametrize("mode", ["tree", "ledger-only"])
def test_a_recovery_preview_writes_no_bytes(tmp_path: Path, mode: str) -> None:
    """``recover-run`` without ``--confirm`` opens the studies it reports on and changes neither the tree nor the MCP state, and refuses studies another root's run bound."""
    materialized = materialize("current-journal", tmp_path, mode=mode)
    experiment_id = materialized.experiment.experiment
    catalog = write_mcp_catalog(tmp_path, {experiment_id: materialized.config_path})
    state_dir = tmp_path / "state"
    stage_dead_run(
        RunStore(state_dir),
        "dead",
        materialized.config_path,
        experiment_id,
        cleanup_uncertain=True,
    )
    before = tree_snapshot(state_dir)
    messages: list[str] = []

    if mode == "tree":
        recover_run(state_dir, "dead", confirm=False, emit=messages.append, catalog=catalog)
        assert messages
    else:
        with pytest.raises(RunRecoveryError, match=_OWNED_ELSEWHERE):
            recover_run(state_dir, "dead", confirm=False, emit=messages.append, catalog=catalog)

    assert materialized.unchanged(), materialized.changes()
    assert tree_changes(before, tree_snapshot(state_dir)) == {}


def test_current_fixture_carries_this_release_format(tmp_path: Path) -> None:
    """The golden fixture declares the schema versions this release writes, or must be regenerated."""
    ledger = materialize("current-journal", tmp_path, mode="tree").ledger_path
    records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
    stamps = [
        record["user_attr"][STUDY_SCHEMA_ATTR]
        for record in records
        if record.get("op_code") == 2 and STUDY_SCHEMA_ATTR in record.get("user_attr", {})
    ]

    assert stamps == [STUDY_SCHEMA_VERSION]
    manifest = fixture_by_name("current-journal").manifest
    assert manifest["binding_schema_version"] == ARTIFACT_ROOT_BINDING_SCHEMA_VERSION
