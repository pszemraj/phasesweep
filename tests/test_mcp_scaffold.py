"""Catalog scaffolding and the ``mcp init-catalog`` CLI command."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from phasesweep.cli import cli as cli_main
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.scaffold import derive_experiment_id
from tests.conftest import invoke_cli
from tests.mcp_helpers import mcp_experiment_config_text


def _write_config(tmp_path: Path, filename: str, *, name: str = "srv") -> Path:
    config = tmp_path / filename
    config.write_text(mcp_experiment_config_text(tmp_path, name=name))
    return config


def _init_catalog(config: Path, output: Path) -> Result:
    """Invoke catalog scaffolding for one configuration through the CLI."""
    return CliRunner().invoke(
        cli_main, ["mcp", "init-catalog", "--from", str(config), "-o", str(output)]
    )


def test_init_catalog_writes_read_only_catalog(tmp_path: Path) -> None:
    config = _write_config(tmp_path, "srv.yaml")
    output = tmp_path / "catalog.yaml"
    result = _init_catalog(config, output)
    assert result.exit_code == 0, result.output
    assert f"wrote {output}" in result.output

    # The scaffold boots the real server loader as-is, read-only.
    registry = Registry.load(output)
    entry = registry.get("srv")
    digest = hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:12]
    assert registry.state_dir == tmp_path / "state-home" / "phasesweep" / "mcp" / digest
    assert (registry.state_dir / "runs").is_dir()
    assert (registry.state_dir / "logs").is_dir()
    assert (registry.state_dir / "origin").read_text() == str(output.resolve()) + "\n"
    assert stat.S_IMODE(registry.state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((registry.state_dir / "origin").stat().st_mode) == 0o600
    assert not (tmp_path / "runs").exists()
    assert entry.config_path == config
    assert entry.cwd == output.parent.resolve()
    assert entry.allow_launch is False
    assert entry.allow_cancel is False
    assert entry.visible_params == "none"
    assert entry.description == ""


def test_init_catalog_refuses_an_invalid_config_and_writes_no_catalog(tmp_path: Path) -> None:
    """A config that fails validation is refused before the catalog is published."""
    config = tmp_path / "bad.yaml"
    config.write_text("experiment: bad\nunknown_key: 1\n")
    output = tmp_path / "catalog.yaml"
    result = _init_catalog(config, output)
    assert result.exit_code == 2, result.output
    assert "phasesweep mcp init-catalog:" in result.output
    assert not output.exists()


def test_init_catalog_write_failure_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog publish failure exits with the general failure status."""
    monkeypatch.setenv("PHASESWEEP_HOME", str(tmp_path / "home"))
    config = _write_config(tmp_path, "srv.yaml")
    output = tmp_path / "catalog.yaml"

    link = os.link

    def fail(
        source: str | Path,
        target: str | Path,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        if target == output:
            raise PermissionError("hard links are not supported")
        link(
            source,
            target,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr("phasesweep.runtime.files.os.link", fail)
    result = _init_catalog(config, output)
    assert result.exit_code == 1
    assert "phasesweep mcp init-catalog: cannot write" in result.output


def test_init_catalog_leaves_cwd_to_each_config_outside_the_catalog_directory(
    tmp_path: Path,
) -> None:
    """A catalog kept apart from its projects must not start their trainers in its own directory."""
    projects = [tmp_path / "projects" / name for name in ("alpha", "beta")]
    configs = []
    for project in projects:
        project.mkdir(parents=True)
        configs.append(_write_config(project, f"{project.name}.yaml", name=project.name))
    catalogs = tmp_path / "catalogs"
    catalogs.mkdir()
    output = catalogs / "catalog.yaml"

    result = invoke_cli(
        ["mcp", "init-catalog", "-o", str(output)]
        + [arg for config in configs for arg in ("--from", str(config))],
    )
    text = output.read_text()
    assert "\n    cwd:" not in text
    assert text.count("# cwd unset: the detached runner starts in the config's directory") == 2
    assert text.count("# absolute; a relative path resolves against this catalog file") == 2
    registry = Registry.load(output)
    for project in projects:
        assert registry.get(project.name).cwd == project.resolve()
        assert f"ok    (read-only)  trainer cwd {project.resolve()}\n" in result.output


@pytest.mark.parametrize(
    "filename",
    [
        "model # 1.yaml",
        "model: 1.yaml",
        "model\n1.yaml",
        "null.yaml",
        "true.yaml",
        "123.yaml",
    ],
)
def test_init_catalog_quotes_config_paths_and_implicit_yaml_scalar_ids(
    tmp_path: Path, filename: str
) -> None:
    """Config paths and ids survive YAML punctuation and implicit-scalar spellings.

    A path with ``#``, ``:``, or a line break must round-trip into ``config_path``,
    and an id such as ``null``, ``true``, or ``123`` must stay a quoted string.
    """
    config = _write_config(tmp_path, filename)
    output = tmp_path / "catalog.yaml"

    result = _init_catalog(config, output)

    assert result.exit_code == 0, result.output
    experiment_id = derive_experiment_id(config)
    assert f'- id: "{experiment_id}"' in output.read_text()
    entry = Registry.load(output).get(experiment_id)
    assert entry.id == experiment_id
    assert entry.config_path == config.resolve()


def test_init_catalog_losing_publish_race_preserves_other_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _write_config(tmp_path, "srv.yaml")
    output = tmp_path / "catalog.yaml"
    original_link = os.link

    def lose_publish_race(
        source: str | Path,
        destination: str | Path,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        if Path(destination) == output:
            output.write_text("other process\n")
            raise FileExistsError(destination)
        original_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr("phasesweep.runtime.files.os.link", lose_publish_race)

    result = _init_catalog(config, output)

    assert result.exit_code == 2
    assert "refusing to overwrite" in result.output
    assert output.read_text() == "other process\n"
    assert not list(tmp_path.glob(".catalog.yaml.*.tmp"))
