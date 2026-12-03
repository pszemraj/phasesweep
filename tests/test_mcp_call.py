"""``phasesweep mcp call``: one tool of a catalog run from the shell through the server's own dispatch."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from phasesweep.cli import cli as cli_main
from phasesweep.mcp import MCP_EXTRA_INSTALL_COMMAND, agent_prompt_text
from phasesweep.mcp.tool_names import (
    TOOL_GET_GUIDE,
    TOOL_LAUNCH_RUN,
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

    limited = _mcp_call(catalog, TOOL_LIST_EXPERIMENTS, '{"limit": 1}')

    assert limited.exit_code == 0
    payload = json.loads(limited.stdout)
    assert [entry["id"] for entry in payload["experiments"]] == ["srv"]
    assert payload["next_cursor"] is not None


def _audit_records(tmp_path: Path) -> list[dict[str, object]]:
    """Read the audit log of the catalog written by ``_catalog``.

    :param Path tmp_path: Directory holding the catalog's ``state`` directory.
    :return list[dict[str, object]]: One decoded record per line, oldest first.
    """
    return [
        json.loads(line) for line in (tmp_path / "state" / "audit.jsonl").read_text().splitlines()
    ]


def test_audit_records_tell_a_cli_call_from_a_served_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``mcp call`` records ``cli`` and ``local-cli``; a served call keeps ``stdio`` and ``local-stdio``."""
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    from phasesweep.mcp.server import serve

    catalog = _catalog(tmp_path)

    def run_one_launch(self: FastMCP, transport: str = "stdio") -> None:
        """Stand in for the blocking stdio loop with one client call through the same dispatch."""
        with pytest.raises(ToolError):
            asyncio.run(self.call_tool(TOOL_LAUNCH_RUN, {"experiment_id": "srv"}))

    monkeypatch.setattr(FastMCP, "run", run_one_launch)

    assert serve(catalog) == 0
    assert _mcp_call(catalog, TOOL_LAUNCH_RUN, '{"experiment_id": "srv"}').exit_code == 1

    served, called = _audit_records(tmp_path)
    assert (served["transport"], served["actor"]) == ("stdio", "local-stdio")
    assert (called["transport"], called["actor"]) == ("cli", "local-cli")
    assert served["session_id"] != called["session_id"]


def test_mcp_call_requires_mcp_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the MCP SDK the call exits 2 with the install command, as ``serve`` does."""
    find_spec = importlib.util.find_spec

    def without_mcp(name: str, package: str | None = None) -> ModuleSpec | None:
        return None if name == "mcp" else find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", without_mcp)

    result = _mcp_call(_catalog(tmp_path), TOOL_LIST_EXPERIMENTS)

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "MCP support is not installed" in result.stderr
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
