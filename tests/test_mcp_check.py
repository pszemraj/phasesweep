"""Catalog preflight: check_catalog and the ``mcp check`` CLI command."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from phasesweep.cli import cli as cli_main
from phasesweep.mcp.errors import CatalogError
from phasesweep.mcp.registry import Registry, check_catalog
from phasesweep.mcp.runs import FRESH_STATE_DIR_STEP
from phasesweep.runtime.files import PlatformCapabilityError
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    patch_path_method_failure,
    terminal_stream,
)
from tests.mcp_helpers import mcp_experiment_config_text, write_mcp_config_catalog


def _in_memory_config(tmp_path: Path, name: str) -> str:
    return mcp_experiment_config_text(tmp_path, name=name, with_storage=False)


@pytest.mark.parametrize("columns", [80, 60])
@pytest.mark.parametrize("no_color", [None, "", "1"])
def test_mcp_check_wraps_lock_notice_only_on_a_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    columns: int,
    no_color: str | None,
) -> None:
    """Pipes keep the notice on one line and terminals wrap it without splitting the lock path."""
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)
    locks = tmp_path / ("operator-locks-" + "x" * 80)
    locks.mkdir(mode=0o700)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(locks))
    monkeypatch.setenv("COLUMNS", str(columns))
    catalog = write_mcp_config_catalog(
        tmp_path, {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")}
    )
    argv = ["mcp", "check", "--catalog", str(catalog)]
    notice = (
        "PHASESWEEP_LOCK_DIR: sweeps and GPU leases under another lock directory "
        "are not seen from here"
    )
    redirected = invoke_cli(argv)
    assert redirected.stderr == ""
    assert redirected.output.split("this server's lock dir:\n", 1)[1] == (
        f"  {locks}\n  {notice}\n"
    )
    with terminal_stream("stdout", columns) as terminal:
        assert invoke_cli_boundary(argv, monkeypatch) == 0
    suffix = terminal.text.split("this server's lock dir:\n", 1)[1].splitlines()
    assert suffix[0] == f"  {locks}"
    expected = {
        80: [
            "  PHASESWEEP_LOCK_DIR: sweeps and GPU leases under another lock directory are",
            "  not seen from here",
        ],
        60: [
            "  PHASESWEEP_LOCK_DIR: sweeps and GPU leases under another",
            "  lock directory are not seen from here",
        ],
    }
    assert suffix[1:] == expected[columns]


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

    report = check_catalog(catalog)

    assert [entry.ok for entry in report.entries] == [True, False]
    assert not report.ok
    assert (report.state_dir_error or "").startswith("state_dir is not usable: ")
    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])
    assert result.exit_code == 2
    assert "mem   FAIL  storage must be persistent" in result.stdout
    assert result.stderr.startswith("phasesweep mcp check: state_dir is not usable: ")
    assert "\nfix: set state_dir to a directory path this user can write" in result.stderr


def test_mcp_check_help_states_which_run_records_it_reports() -> None:
    """The help names the records the check reports, and that a run awaiting recover-run passes."""
    text = " ".join(invoke_cli(["mcp", "check", "--help"]).output.split())

    assert "report unreadable or orphaned run records" in text
    assert "still need `phasesweep mcp recover-run`" in text
    assert "block launches" not in text


def test_check_catalog_names_an_unparsable_config_once(tmp_path: Path) -> None:
    """An entry whose config is not YAML names the file once, then the parser's reason."""
    catalog = write_mcp_config_catalog(tmp_path, {"broken": "experiment: [unclosed\nphases: {\n"})

    (entry,) = check_catalog(catalog).entries

    config = str((tmp_path / "broken.yaml").resolve())
    assert (entry.error or "").startswith(f"'broken': invalid config {config}: while parsing")
    assert (entry.error or "").count(config) == 1


def test_check_catalog_flags_duplicate_and_missing_config(tmp_path: Path) -> None:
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
    duplicate = report.entries[1]
    ghost = report.entries[2]
    assert report.entries[0].ok
    assert "duplicate catalog id" in (duplicate.error or "")
    assert "config not found" in (ghost.error or "")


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
    """Two entries resolving to one engine experiment must fail catalog load.

    The MCP busy guard keys on the id string while the engine locks key on
    the output namespace and storage identity; two ids over one resource
    would race launches and split run history.
    """
    shared = mcp_experiment_config_text(tmp_path, name="shared")
    second = shared
    if alias_kind == "storage":
        second = second.replace(
            f"workdir: {tmp_path}/runs/shared",
            f"workdir: {tmp_path}/runs/other",
        )
    catalog = write_mcp_config_catalog(tmp_path, {"first": shared, "second": second})

    report = check_catalog(catalog)

    assert not report.ok
    assert report.entries[0].ok
    assert expected_error in (report.entries[1].error or "")
    registry = Registry.load(catalog)
    assert registry.get("first").id == "first"
    assert [failure.experiment_id for failure in registry.failures] == ["second"]


def test_a_refused_entry_does_not_hold_its_output_namespace(tmp_path: Path) -> None:
    """An entry refused for its study alias leaves its output namespace to the next valid entry."""
    first = mcp_experiment_config_text(tmp_path, name="shared")
    refused = first.replace(f"workdir: {tmp_path}/runs/shared", f"workdir: {tmp_path}/runs/other")
    later = refused.replace(f"{tmp_path}/shared.journal", f"{tmp_path}/later.journal")
    catalog = write_mcp_config_catalog(
        tmp_path, {"first": first, "refused": refused, "later": later}
    )

    report = check_catalog(catalog)

    assert [entry.ok for entry in report.entries] == [True, False, True]
    assert "same study namespace" in (report.entries[1].error or "")


def _platform_gate_refuses() -> None:
    raise PlatformCapabilityError("phasesweep supports Linux and macOS; this host reports 'test'.")


@pytest.mark.parametrize(
    ("patch_target", "value", "match"),
    [
        pytest.param(
            "phasesweep.mcp.registry.require_supported_runtime",
            _platform_gate_refuses,
            "supports Linux and macOS",
            id="platform_gate_refuses",
        ),
        pytest.param(
            "phasesweep.mcp.registry.read_proc_starttime",
            lambda _pid: None,
            "cannot read this process's.*start time",
            id="proc_identity_unavailable",
        ),
    ],
)
def test_mcp_catalog_rejected_without_process_identity_before_state_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patch_target: str,
    value: object,
    match: str,
) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
    )
    monkeypatch.setattr(patch_target, value)

    with pytest.raises(CatalogError, match=match):
        check_catalog(catalog)
    with pytest.raises(CatalogError, match=match):
        Registry.load(catalog)

    assert not (tmp_path / "state").exists()


def test_check_catalog_refuses_pre_cutover_state_cleanly(tmp_path: Path) -> None:
    """Unmarked run data refuses the catalog with the fresh state_dir fix, not the writable-path one."""
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
    )
    state_dir = tmp_path / "state"
    runs_dir = state_dir / "runs"
    state_dir.mkdir(mode=0o700)
    state_dir.chmod(0o700)
    runs_dir.mkdir(mode=0o700)
    runs_dir.chmod(0o700)
    (runs_dir / "old-run.json").write_text("{}\n")

    report = check_catalog(catalog)
    assert not report.ok
    assert "durable run data has no format marker" in (report.state_dir_error or "")
    assert report.state_dir_suggestion == FRESH_STATE_DIR_STEP
    with pytest.raises(CatalogError, match="durable run data has no format marker"):
        Registry.load(catalog)

    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    assert result.exit_code == 2
    assert "durable run data has no format marker" in result.output
    assert f"\nfix: {FRESH_STATE_DIR_STEP}" in result.output
    assert "directory path this user can write" not in result.output


@pytest.mark.parametrize(
    "actions", [(), ("launch",), ("launch", "cancel")], ids=["read-only", "launch", "launch-cancel"]
)
def test_mcp_check_cli_exit_codes_and_table(tmp_path: Path, actions: tuple[str, ...]) -> None:
    """Catalog checks list permitted actions, provision state, and report a failed sibling."""
    runner = CliRunner()
    names = ["tiny", "tiny-other"]
    good = write_mcp_config_catalog(
        tmp_path,
        {name: mcp_experiment_config_text(tmp_path, name=name) for name in names},
        allow=dict.fromkeys(actions, True) if actions else None,
        filename="good.yaml",
    )
    if actions != ("launch",):
        report = check_catalog(good)
        assert report.ok
        assert [entry.experiment_id for entry in report.entries] == names
        assert all(entry.actions == actions for entry in report.entries)
        assert all(entry.trainer_cwd == tmp_path.resolve() for entry in report.entries)
        assert (tmp_path / "state" / "runs").is_dir()
        assert (tmp_path / "state" / "logs").is_dir()
        Registry.load(good)

    ok_result = invoke_cli(["mcp", "check", "--catalog", str(good)], runner=runner)
    assert "tiny" in ok_result.output
    assert "ok" in ok_result.output
    assert f"({', '.join(actions) or 'read-only'})" in ok_result.output
    assert f"trainer cwd {tmp_path.resolve()}" in ok_result.output
    assert (tmp_path / "state" / "runs").is_dir()
    assert (tmp_path / "state" / "logs").is_dir()

    bad = write_mcp_config_catalog(
        tmp_path,
        {
            "tiny2": mcp_experiment_config_text(tmp_path, name="tiny2"),
            "mem": _in_memory_config(tmp_path, "mem"),
        },
        filename="bad.yaml",
    )
    fail_result = runner.invoke(cli_main, ["mcp", "check", "--catalog", str(bad)])
    assert fail_result.exit_code == 2
    assert "FAIL" in fail_result.output
    assert "fix:" in fail_result.output
    # The good entry is still reported ok even though a sibling failed.
    assert "tiny2" in fail_result.output


@pytest.mark.parametrize(
    ("field", "error", "refused"),
    [
        ("execution.cwd", errno.EACCES, True),
        ("execution.cwd", errno.EIO, False),
        ("trial_command", errno.EACCES, False),
    ],
)
def test_catalog_reports_a_definite_trainer_directory_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, error: int, refused: bool
) -> None:
    """A denied cwd has a permissions fix, while inconclusive inspections are deferred."""
    denied = tmp_path / "denied" / "trainer"
    blocked = mcp_experiment_config_text(tmp_path, name="blocked")
    if field == "execution.cwd":
        blocked += f"execution:\n  cwd: {denied}\n"
    else:
        blocked = blocked.replace("python train.py", str(denied))
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"blocked": blocked, "healthy": mcp_experiment_config_text(tmp_path, name="healthy")},
        allow={"launch": True},
    )
    patch_path_method_failure(
        monkeypatch, denied, "stat", OSError(error, os.strerror(error), denied)
    )
    blocked_entry, healthy_entry = check_catalog(catalog).entries
    assert blocked_entry.ok is not refused
    if refused:
        assert "Cannot access the trainer directory" in (blocked_entry.error or "")
        assert str(denied) in (blocked_entry.error or "")
        assert "Restore access" in (blocked_entry.suggestion or "")
    assert healthy_entry.ok
    registry = Registry.load(catalog)
    assert registry.get("healthy").id == "healthy"
    assert not registry.failures
