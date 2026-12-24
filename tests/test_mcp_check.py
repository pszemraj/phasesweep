"""Catalog preflight: check_catalog and the ``mcp check`` CLI command."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from phasesweep.cli import cli as cli_main
from phasesweep.mcp.registry import Registry, check_catalog
from phasesweep.mcp.runs import FRESH_STATE_DIR_STEP
from tests.conftest import invoke_cli, patch_path_method_failure
from tests.mcp_helpers import mcp_experiment_config_text, write_mcp_config_catalog


def _in_memory_config(tmp_path: Path, name: str) -> str:
    return mcp_experiment_config_text(tmp_path, name=name, with_storage=False)


def test_mcp_check_reports_an_unusable_state_dir_beside_a_failing_entry(tmp_path: Path) -> None:
    """The state-directory probe needs no entry, so one check reports both failures."""
    catalog = write_mcp_config_catalog(
        tmp_path,
        {
            "good": mcp_experiment_config_text(tmp_path, name="good"),
            "mem": _in_memory_config(tmp_path, "mem"),
        },
    )
    (tmp_path / "state").write_text("not a directory\n")

    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    assert result.exit_code == 2
    assert "mem   FAIL  storage is null" in result.stdout
    assert "state_dir is not usable" in result.stderr


def test_check_catalog_flags_duplicate_and_missing_config(tmp_path: Path) -> None:
    """A repeated id and a missing config fail their own entries, and a server serves neither entry of the repeated id."""
    config = tmp_path / "one.yaml"
    config.write_text(mcp_experiment_config_text(tmp_path, name="one"))
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        f"""\
state_dir: {tmp_path}/state
experiments:
  - id: twin
    config: {config}
  - id: twin
    config: {config}
  - id: ghost
    config: {tmp_path}/missing.yaml
"""
    )
    report = check_catalog(catalog)
    assert not report.ok
    assert [entry.ok for entry in report.entries] == [True, False, False]
    assert "duplicate catalog id" in (report.entries[1].error or "")
    assert "config not found" in (report.entries[2].error or "")
    registry = Registry.load(catalog)
    assert len(registry) == 0
    assert {failure.experiment_id for failure in registry.failures} == {"twin", "ghost"}


@pytest.mark.parametrize(
    ("alias_kind", "expected_error"),
    [
        ("output", "same experiment output namespace"),
        ("storage", "same study namespace"),
    ],
)
def test_check_catalog_matches_server_cross_entry_identity_rejections(
    tmp_path: Path,
    alias_kind: str,
    expected_error: str,
) -> None:
    """The second of two entries over one tree or one study fails, since the busy guard keys on the id and would let both launch."""
    shared = mcp_experiment_config_text(tmp_path, name="shared")
    second = shared
    if alias_kind == "storage":
        second = second.replace(
            f"workdir: {tmp_path}/runs/shared",
            f"workdir: {tmp_path}/runs/other",
        )
    catalog = write_mcp_config_catalog(tmp_path, {"first": shared, "second": second})

    report = check_catalog(catalog)

    assert [entry.ok for entry in report.entries] == [True, False]
    assert expected_error in (report.entries[1].error or "")
    registry = Registry.load(catalog)
    assert registry.get("first").id == "first"
    assert [failure.experiment_id for failure in registry.failures] == ["second"]


def test_check_catalog_refuses_pre_cutover_state_cleanly(tmp_path: Path) -> None:
    """Run data without a format marker refuses the catalog with the fresh state_dir fix, not the writable-path one."""
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
    )
    runs_dir = tmp_path / "state" / "runs"
    runs_dir.parent.mkdir(mode=0o700)
    runs_dir.mkdir(mode=0o700)
    (runs_dir / "old-run.json").write_text("{}\n")

    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    assert result.exit_code == 2
    assert "it holds runs but no format marker" in result.output
    assert f"\nfix: {FRESH_STATE_DIR_STEP}" in result.output


def test_mcp_check_cli_exit_codes_and_table(tmp_path: Path) -> None:
    """A valid catalog lists each entry's actions and trainer directory and provisions the state directory; a failed entry exits 2 beside its valid sibling."""
    good = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
        allow={"launch": True, "cancel": True},
        filename="good.yaml",
    )
    output = invoke_cli(["mcp", "check", "--catalog", str(good)]).output
    assert "(launch, cancel)" in output
    assert f"trainer cwd {tmp_path.resolve()}" in output
    assert (tmp_path / "state" / "runs").is_dir()

    bad = write_mcp_config_catalog(
        tmp_path,
        {
            "tiny2": mcp_experiment_config_text(tmp_path, name="tiny2"),
            "mem": _in_memory_config(tmp_path, "mem"),
        },
        filename="bad.yaml",
    )
    fail_result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(bad)])
    assert fail_result.exit_code == 2
    assert "tiny2  ok" in fail_result.output
    assert "mem    FAIL" in fail_result.output


def test_catalog_reports_a_definite_trainer_directory_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry whose trainer directory this user may not enter is refused with its path."""
    denied = tmp_path / "denied" / "trainer"
    blocked = mcp_experiment_config_text(tmp_path, name="blocked")
    catalog = write_mcp_config_catalog(
        tmp_path,
        {
            "blocked": blocked + f"execution:\n  cwd: {denied}\n",
            "healthy": mcp_experiment_config_text(tmp_path, name="healthy"),
        },
        allow={"launch": True},
    )
    patch_path_method_failure(
        monkeypatch, denied, "stat", OSError(errno.EACCES, os.strerror(errno.EACCES), denied)
    )

    blocked_entry, healthy_entry = check_catalog(catalog).entries

    assert not blocked_entry.ok
    assert str(denied) in (blocked_entry.error or "")
    assert healthy_entry.ok
