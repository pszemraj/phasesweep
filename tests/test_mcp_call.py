"""``phasesweep mcp call``: one tool of a catalog run from the shell through the server's own dispatch."""

from __future__ import annotations

import importlib.util
import json
import shlex
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from phasesweep.cli import cli as cli_main
from phasesweep.mcp import MCP_EXTRA_INSTALL_COMMAND, agent_prompt_text
from phasesweep.mcp.tool_names import (
    TOOL_GET_GUIDE,
    TOOL_LIST_EXPERIMENTS,
)
from tests.mcp_helpers import (
    call_mcp_tool,
    make_mcp_app,
    mcp_experiment_config_text,
    write_mcp_config_catalog,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None, reason="the mcp extra is not installed"
)


def _catalog(tmp_path: Path) -> Path:
    """Write a read-only catalog of two experiments.

    :param Path tmp_path: Directory receiving the configs, catalog and state.
    :return Path: The written catalog.
    """
    return write_mcp_config_catalog(
        tmp_path,
        {
            "srv": mcp_experiment_config_text(tmp_path, name="srv"),
            "other": mcp_experiment_config_text(tmp_path, name="other"),
        },
    )


def _mcp_call(catalog: Path, tool: str, *arguments: str) -> Result:
    """Invoke ``phasesweep mcp call`` with stdout and stderr kept apart.

    :param Path catalog: Catalog to serve.
    :param str tool: Tool name.
    :param str arguments: Optional JSON argument text.
    :return Result: Click's result.
    """
    return CliRunner().invoke(
        cli_main, ["mcp", "call", tool, "--catalog", str(catalog), *arguments]
    )


def test_mcp_call_help_shows_valid_arguments_for_every_tool(tmp_path: Path) -> None:
    """The shell examples pass the server's argument checks without dispatching any tool."""
    from phasesweep.mcp.server import build_server

    result = CliRunner().invoke(cli_main, ["mcp", "call", "--help"], terminal_width=60)
    assert result.exit_code == 0
    lines = [line.strip() for line in result.stdout.splitlines()]
    server = build_server(make_mcp_app(_catalog(tmp_path))[0])
    for tool in server._tool_manager.list_tools():
        (example,) = [
            line for line in lines if line == tool.name or line.startswith(f"{tool.name}  ")
        ]
        (payload,) = shlex.split(example)[1:] or ["{}"]
        tool.fn_metadata.arg_model.model_validate_json(payload)


def test_mcp_call_prints_the_guide_as_text(tmp_path: Path) -> None:
    """``get_guide`` is the one tool whose result is prose, so it prints as written."""
    result = _mcp_call(_catalog(tmp_path), TOOL_GET_GUIDE)

    assert result.exit_code == 0
    assert result.stderr == ""
    assert result.stdout == agent_prompt_text() + "\n"


def test_mcp_call_prints_structured_result_as_json(tmp_path: Path) -> None:
    """The printed object is the structured content a client receives, for default and given arguments."""
    catalog = _catalog(tmp_path)

    result = _mcp_call(catalog, TOOL_LIST_EXPERIMENTS)

    assert result.exit_code == 0
    assert result.stderr == ""
    assert result.stdout.startswith('{\n  "experiments": [')
    client = call_mcp_tool(make_mcp_app(catalog)[0], TOOL_LIST_EXPERIMENTS, {})
    assert client.isError is False
    assert json.loads(result.stdout) == client.structuredContent
    assert [entry["id"] for entry in json.loads(result.stdout)["experiments"]] == ["srv", "other"]


def test_mcp_call_requires_mcp_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the MCP SDK the call exits 2 with the install command, as ``serve`` does."""
    find_spec = importlib.util.find_spec

    def without_mcp(name: str, package: str | None = None) -> ModuleSpec | None:
        return None if name == "mcp" else find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", without_mcp)

    result = _mcp_call(_catalog(tmp_path), TOOL_LIST_EXPERIMENTS)

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "the MCP package is not installed" in result.stderr
    assert MCP_EXTRA_INSTALL_COMMAND in result.stderr
    assert not (tmp_path / "state").exists()


def test_mcp_call_catalog_level_error_exits_2(tmp_path: Path) -> None:
    """A catalog that cannot be parsed exits 2 before any tool exists, as ``serve`` does."""
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("not: [valid catalog\n")

    result = _mcp_call(catalog, TOOL_LIST_EXPERIMENTS)

    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr.startswith("phasesweep mcp: ")
