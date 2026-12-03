"""Optional MCP tools that let agents run operator-cataloged experiments and read path-free results."""

from __future__ import annotations

import functools
import importlib.resources

MCP_EXTRA_INSTALL_COMMAND = 'pip install "phasesweep[mcp]"'


@functools.cache
def agent_prompt_text() -> str:
    """Return the packaged agent guide.

    :return str: Contents of ``agent_prompt.md``.
    """
    text = (
        importlib.resources.files("phasesweep.mcp")
        .joinpath("agent_prompt.md")
        .read_text(encoding="utf-8")
    )
    return text.strip()
