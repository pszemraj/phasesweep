"""MCP tool names, as agents call them and the audit log records them."""

from __future__ import annotations

TOOL_GET_GUIDE = "get_guide"
TOOL_INSPECT_EXPERIMENT = "inspect_experiment"
TOOL_GET_LATEST_RUN = "get_latest_run"
TOOL_GET_RUN_STATUS = "get_run_status"
TOOL_GET_RUN_RESULTS = "get_run_results"
TOOL_LAUNCH_RUN = "launch_run"
TOOL_CANCEL_RUN = "cancel_run"
TOOL_AWAIT_RUN = "await_run"
TOOL_LIST_EXPERIMENTS = "list_experiments"
TOOL_EXPLAIN_CONFIG = "explain_config"

#: Every registered tool, in the order a session meets them; `phasesweep mcp call` offers these.
TOOL_NAMES = (
    TOOL_GET_GUIDE,
    TOOL_LIST_EXPERIMENTS,
    TOOL_INSPECT_EXPERIMENT,
    TOOL_EXPLAIN_CONFIG,
    TOOL_LAUNCH_RUN,
    TOOL_AWAIT_RUN,
    TOOL_GET_RUN_STATUS,
    TOOL_GET_LATEST_RUN,
    TOOL_GET_RUN_RESULTS,
    TOOL_CANCEL_RUN,
)
