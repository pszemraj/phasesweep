"""Catalog preflight: check_catalog and the ``mcp check`` CLI command."""

from __future__ import annotations

import errno
import os
import tempfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from phasesweep.cli import cli as cli_main
from phasesweep.mcp.errors import CatalogError
from phasesweep.mcp.registry import Registry, check_catalog
from phasesweep.mcp.runs import FRESH_STATE_DIR_STEP, RunStore
from phasesweep.runtime.files import PlatformCapabilityError, private_atomic_write_text
from tests.conftest import patch_path_method_failure
from tests.mcp_helpers import mcp_experiment_config_text, write_mcp_config_catalog


def _in_memory_config(tmp_path: Path, name: str) -> str:
    return mcp_experiment_config_text(tmp_path, name=name, with_storage=False)


def _empty_workdir_config(tmp_path: Path, name: str) -> str:
    return mcp_experiment_config_text(tmp_path, name=name).replace(
        f"workdir: {tmp_path}/runs/{name}", "workdir: ''"
    )


def test_check_catalog_reports_every_entry_ok(tmp_path: Path) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path,
        {
            "alpha": mcp_experiment_config_text(tmp_path, name="alpha"),
            "beta": mcp_experiment_config_text(tmp_path, name="beta"),
        },
        allow={"launch": True, "cancel": True},
    )
    report = check_catalog(catalog)
    assert report.ok
    assert [entry.experiment_id for entry in report.entries] == ["alpha", "beta"]
    assert all(entry.actions == ("launch", "cancel") for entry in report.entries)
    assert all(entry.trainer_cwd == tmp_path.resolve() for entry in report.entries)
    assert (tmp_path / "state" / "runs").is_dir()
    assert (tmp_path / "state" / "logs").is_dir()
    Registry.load(catalog)


def test_check_catalog_read_only_entry_has_no_actions(tmp_path: Path) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path, {"quiet": mcp_experiment_config_text(tmp_path, name="quiet")}
    )
    report = check_catalog(catalog)
    assert report.ok
    assert report.entries[0].actions == ()


def test_check_catalog_schema_errors_name_fields_without_library_dump(tmp_path: Path) -> None:
    """Catalog schema failures expose concise field messages without raw input or help URLs."""
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("bogus: true\n")
    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])
    assert result.exit_code == 2
    assert "state_dir: Field required" in result.output
    assert "experiments: Field required" in result.output
    assert "bogus: Extra inputs are not permitted" in result.output
    assert "errors.pydantic.dev" not in result.output
    assert "input_value" not in result.output


def test_check_catalog_rejects_unsafe_existing_state_layout_without_mutation(
    tmp_path: Path,
) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path, {"quiet": mcp_experiment_config_text(tmp_path, name="quiet")}
    )
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o755)
    state_dir.chmod(0o755)

    with pytest.raises(CatalogError, match="found uid.*mode 0755") as exc_info:
        check_catalog(catalog)

    assert f"chmod 700 {state_dir}" in (exc_info.value.suggestion or "")
    assert state_dir.stat().st_mode & 0o777 == 0o755
    assert not (state_dir / "runs").exists()
    assert not (state_dir / "logs").exists()


def test_check_catalog_collects_failures_past_the_first(tmp_path: Path) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path,
        {
            "bad-workdir": _empty_workdir_config(tmp_path, "w"),
            "good": mcp_experiment_config_text(tmp_path, name="good"),
            "bad-storage": _in_memory_config(tmp_path, "s"),
        },
    )
    report = check_catalog(catalog)
    verdicts = {entry.experiment_id: entry for entry in report.entries}
    assert not report.ok
    assert verdicts["good"].ok
    assert "workdir: must be a nonempty path" in (verdicts["bad-workdir"].error or "")
    assert "storage must be persistent" in (verdicts["bad-storage"].error or "")
    assert "storage: auto" in (verdicts["bad-storage"].suggestion or "")
    assert not (tmp_path / "state").exists()
    # Registry.load stays fail-fast on the same catalog.
    with pytest.raises(CatalogError, match="workdir: must be a nonempty path"):
        Registry.load(catalog)


@pytest.mark.parametrize("invalid_path", ["inaccessible", "unknown-home"])
def test_catalog_keeps_healthy_entries_when_a_config_path_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_path: str
) -> None:
    """A failed path inspection gives one entry an operator fix and leaves its sibling readable."""
    catalog = write_mcp_config_catalog(
        tmp_path, {name: mcp_experiment_config_text(tmp_path, name=name) for name in ("bad", "ok")}
    )
    blocked = tmp_path / "bad.yaml"
    if invalid_path == "inaccessible":
        patch_path_method_failure(
            monkeypatch,
            blocked,
            "stat",
            PermissionError(errno.EACCES, os.strerror(errno.EACCES), blocked),
        )
    else:
        catalog.write_text(
            catalog.read_text().replace(str(blocked), "~missing-phasesweep-user/bad.yaml")
        )

    registry = Registry.load(catalog, collect_errors=True)
    assert [entry.id for entry in registry] == ["ok"]
    (failed,) = registry.failures
    assert failed.experiment_id == "bad"
    assert "bad.yaml" in (failed.error or "")
    assert failed.suggestion
    checked, healthy = check_catalog(catalog).entries
    assert checked == failed
    assert healthy.ok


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
    assert not (tmp_path / "state").exists()
    with pytest.raises(CatalogError, match=expected_error):
        Registry.load(catalog)


def test_check_catalog_resolves_symlinked_output_namespaces(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "real").mkdir()
    (runs / "alias").symlink_to(runs / "real")
    real = mcp_experiment_config_text(tmp_path, name="real").replace(
        f"workdir: {tmp_path}/runs/real",
        f"workdir: {runs}",
    )
    alias = mcp_experiment_config_text(tmp_path, name="alias").replace(
        f"workdir: {tmp_path}/runs/alias",
        f"workdir: {runs}",
    )
    catalog = write_mcp_config_catalog(tmp_path, {"first": real, "second": alias})

    report = check_catalog(catalog)

    assert not report.ok
    assert report.entries[0].ok
    assert "same experiment output namespace" in (report.entries[1].error or "")
    assert not (tmp_path / "state").exists()
    with pytest.raises(CatalogError, match="same experiment output namespace"):
        Registry.load(catalog)


def test_check_catalog_raises_on_catalog_level_error(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("experiments: []\n")
    with pytest.raises(CatalogError, match="catalog"):
        check_catalog(catalog)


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


@pytest.mark.parametrize("blocked_path", ["state", "state/runs", "state/logs"])
def test_check_catalog_rejects_unusable_state_layout(tmp_path: Path, blocked_path: str) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
    )
    blocked = tmp_path / blocked_path
    if blocked_path != "state":
        state_dir = tmp_path / "state"
        state_dir.mkdir(mode=0o700)
        state_dir.chmod(0o700)
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("not a directory\n")

    with pytest.raises(CatalogError, match="state_dir is not usable") as exc_info:
        check_catalog(catalog)

    assert "writable directory path" in (exc_info.value.suggestion or "")
    with pytest.raises(CatalogError, match="state_dir is not usable"):
        Registry.load(catalog)


@pytest.mark.parametrize(
    "marker_text",
    ['{"schema_version": "x"}\n', '{"schema_version": \n'],
    ids=["non_integer_version", "truncated"],
)
def test_check_catalog_tells_the_operator_to_restore_a_malformed_format_marker(
    tmp_path: Path, marker_text: str
) -> None:
    """A malformed marker refuses with the restore step, names the state directory once, and never suggests another state_dir."""
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
    )
    state_dir = tmp_path / "state"
    RunStore(state_dir)
    private_atomic_write_text(state_dir / ".phasesweep-format.json", marker_text)

    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    assert result.exit_code == 2
    assert "format marker" in result.output
    assert "is malformed." in result.output
    assert "\nfix: restore the marker from a backup of the state directory" in result.output
    assert "writable directory path" not in result.output
    assert result.output.count(str(state_dir)) == 1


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

    with pytest.raises(CatalogError, match="durable run data has no format marker") as exc_info:
        check_catalog(catalog)
    assert exc_info.value.suggestion == FRESH_STATE_DIR_STEP
    with pytest.raises(CatalogError, match="durable run data has no format marker"):
        Registry.load(catalog)

    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    assert result.exit_code == 2
    assert "durable run data has no format marker" in result.output
    assert f"\nfix: {FRESH_STATE_DIR_STEP}" in result.output
    assert "writable directory path" not in result.output


def test_check_catalog_reports_state_write_probe_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
    )
    Registry.load(catalog)
    logs_dir = tmp_path / "state" / "logs"
    real_named_temporary_file = tempfile.NamedTemporaryFile

    def fail_logs_probe(*args, dir=None, **kwargs):
        if Path(dir) == logs_dir:
            raise PermissionError("write denied")
        return real_named_temporary_file(*args, dir=dir, **kwargs)

    monkeypatch.setattr(
        "phasesweep.mcp.registry.tempfile.NamedTemporaryFile",
        fail_logs_probe,
    )

    with pytest.raises(CatalogError, match="state_dir is not usable"):
        check_catalog(catalog)


def test_mcp_check_cli_exit_codes_and_table(tmp_path: Path) -> None:
    runner = CliRunner()
    good = write_mcp_config_catalog(
        tmp_path,
        {"tiny": mcp_experiment_config_text(tmp_path, name="tiny")},
        allow={"launch": True},
        filename="good.yaml",
    )
    ok_result = runner.invoke(cli_main, ["mcp", "check", "--catalog", str(good)])
    assert ok_result.exit_code == 0
    assert "tiny" in ok_result.output
    assert "ok" in ok_result.output
    assert "(launch)" in ok_result.output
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


def test_mcp_check_prints_the_trainer_directory_and_refuses_a_missing_one(tmp_path: Path) -> None:
    """The ok line shows where the trainer starts, its execution.cwd when set, and an entry whose execution.cwd is missing fails with validate's fix."""
    (tmp_path / "trainer").mkdir()
    pinned = mcp_experiment_config_text(tmp_path, name="pinned") + "execution:\n  cwd: ./trainer\n"
    missing = mcp_experiment_config_text(tmp_path, name="missing") + "execution:\n  cwd: ./nope\n"
    catalog = write_mcp_config_catalog(
        tmp_path, {"pinned": pinned, "missing": missing}, allow={"launch": True}
    )

    report = check_catalog(catalog)
    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    pinned_entry, missing_entry = report.entries
    assert pinned_entry.trainer_cwd == (tmp_path / "trainer").resolve()
    assert f"trainer cwd {(tmp_path / 'trainer').resolve()}" in result.output
    assert not missing_entry.ok
    assert "which is not a directory on this host" in (missing_entry.error or "")
    suggestion = missing_entry.suggestion or ""
    assert suggestion.startswith("Create /")
    assert suggestion.endswith("/nope, or set execution.cwd to an existing directory.")
    assert f"fix: {suggestion}" in result.output
    assert result.exit_code == 2
    registry = Registry.load(catalog, collect_errors=True)
    assert not registry.failures
    assert registry.get("pinned").allow_launch

    archive = write_mcp_config_catalog(tmp_path, {"retired": missing})
    assert check_catalog(archive).ok
    assert not Registry.load(archive).get("retired").allow_launch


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
    registry = Registry.load(catalog, collect_errors=True)
    assert registry.get("healthy").id == "healthy"
    assert not registry.failures


def test_mcp_check_prints_a_fix_for_every_failing_entry(tmp_path: Path) -> None:
    """Each way an entry can fail to load prints a fix: line under its FAIL line."""
    config = tmp_path / "one.yaml"
    config.write_text(mcp_experiment_config_text(tmp_path, name="one"))
    broken = tmp_path / "broken.yaml"
    broken.write_text(mcp_experiment_config_text(tmp_path, name="broken") + "bogus_key: 1\n")
    memory = tmp_path / "memory.yaml"
    memory.write_text(_in_memory_config(tmp_path, "memory"))
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        f"""\
state_dir: {tmp_path}/state
experiments:
  - id: one
    config: {config}
  - id: one
    config: {config}
  - id: alias
    config: {config}
  - id: ghost
    config: {tmp_path}/missing.yaml
  - id: nowhere
    config: {config}
    cwd: {tmp_path}/missing-dir
  - id: broken
    config: {broken}
  - id: memory
    config: {memory}
"""
    )

    report = check_catalog(catalog)
    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])

    failing = [entry for entry in report.entries if not entry.ok]
    assert len(failing) == 6
    assert all(entry.suggestion for entry in failing), failing
    assert result.exit_code == 2
    lines = result.output.splitlines()
    fail_lines = [index for index, line in enumerate(lines) if "  FAIL  " in line]
    assert len(fail_lines) == 6
    assert all(lines[index + 1].lstrip().startswith("fix: ") for index in fail_lines), lines


def test_mcp_check_cli_catalog_level_failure_exits_2(tmp_path: Path) -> None:
    runner = CliRunner()
    broken = tmp_path / "broken.yaml"
    broken.write_text("not: [valid catalog\n")
    result = runner.invoke(cli_main, ["mcp", "check", "--catalog", str(broken)])
    assert result.exit_code == 2
