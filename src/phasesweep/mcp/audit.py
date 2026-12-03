"""Operator-facing JSONL audit records for state-changing MCP calls.

Records contain identifiers, counts, outcomes, transitions and transport; they exclude
result payloads, paths, commands, environment values, logs and sampled parameters.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import uuid4

from phasesweep.mcp.errors import McpToolError
from phasesweep.runtime.files import open_private_text
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.time import utc_now_iso

log = logging.getLogger("phasesweep.mcp.audit")
AUDIT_LOG_NAME = "audit.jsonl"
MAX_AUDIT_STRING_LENGTH = 256
AuditTransport = Literal["stdio", "cli"]


def _compact_mapping(values: JsonObject) -> JsonObject:
    """Return a copy without ``None`` values and with overlong strings truncated.

    :param JsonObject values: Mapping to compact.
    :return JsonObject: The compacted copy.
    """
    limit = MAX_AUDIT_STRING_LENGTH
    return {
        key: f"{value[: limit - 3]}..." if isinstance(value, str) and len(value) > limit else value
        for key, value in values.items()
        if value is not None
    }


@dataclass
class AuditLogger:
    """Append-only JSONL audit sink for MCP side effects.

    ``transport`` is ``stdio`` for the served MCP server and ``cli`` for a call made
    by ``phasesweep mcp call``; every record carries it, and the ``actor`` derived from it.
    """

    path: Path
    transport: AuditTransport = "stdio"
    session_id: str = field(default_factory=lambda: uuid4().hex)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record(
        self,
        tool: str,
        args: JsonObject,
        resolved: JsonObject,
        state_before: JsonObject | None,
        *,
        state_after: JsonObject | None = None,
        error: Exception | None = None,
    ) -> None:
        """Append one launch or cancel audit event without changing the tool's result.

        :param str tool: MCP tool name.
        :param JsonObject args: Safe agent-supplied arguments.
        :param JsonObject resolved: Server-resolved identifiers.
        :param JsonObject | None state_before: State summary before the call, if known.
        :param JsonObject | None state_after: State summary after a successful call.
        :param Exception | None error: Failure raised by the call, if any.
        """
        event: JsonObject = {
            "timestamp": utc_now_iso(),
            "actor": f"local-{self.transport}",
            "session_id": self.session_id,
            "transport": self.transport,
            "tool": tool,
            "args": _compact_mapping(args),
            "outcome": "success" if error is None else "error",
        }
        if resolved_values := _compact_mapping(resolved):
            event["resolved"] = resolved_values
        if state_before is not None:
            event["state_before"] = state_before
        if state_after is not None:
            event["state_after"] = state_after
        if error is None:
            event["result_counts"] = {"runs": 1}
        else:
            event["error_type"] = type(error).__name__
            event["error"] = str(error) if isinstance(error, McpToolError) else "internal error"

        try:
            line = json.dumps(event, sort_keys=True, separators=(",", ":"), default=str)
            with self._lock, open_private_text(self.path, "a") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            log.warning("failed to write MCP audit record to %s: %s", self.path, exc)
