"""Run-handle store: persistence round-trip and derived run-state logic."""

from __future__ import annotations

import contextlib
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest

import phasesweep.mcp.runs as mcp_runs
from phasesweep.formats import MCP_STATE_FORMAT_VERSION
from phasesweep.mcp.runs import (
    RunStore,
)
from phasesweep.runtime.files import (
    private_atomic_write_text,
)
from phasesweep.runtime.reaper import read_proc_starttime
from tests.ledger_fixtures import tree_snapshot
from tests.mcp_helpers import make_run_handle


@pytest.mark.integration
def test_launch_lease_distinguishes_live_child_from_abandoned_preparation(
    tmp_path: Path,
) -> None:
    """The inherited lease closes the Popen-before-receipt recovery race."""
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-lease", launch_state="launching")
    preparation = store.prepare_launch(handle, b"experiment: exp\n")
    ready_read, ready_write = os.pipe()
    release_read, release_write = os.pipe()
    proc: subprocess.Popen | None = None
    child = (
        "import os, sys\n"
        "lease_fd, ready_fd, release_fd = map(int, sys.argv[1:])\n"
        "os.fstat(lease_fd)\n"
        "os.write(ready_fd, b'R')\n"
        "raise SystemExit(0 if os.read(release_fd, 1) == b'X' else 2)\n"
    )
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                child,
                str(preparation.lease_fd),
                str(ready_write),
                str(release_read),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(preparation.lease_fd, ready_write, release_read),
        )
        os.close(ready_write)
        ready_write = -1
        os.close(release_read)
        release_read = -1
        readable, _, _ = select.select([ready_read], [], [], 5)
        assert readable and os.read(ready_read, 1) == b"R"

        assert not store.is_pre_spawn_orphan(handle.run_id)
        preparation.close()
        assert not store.is_pre_spawn_orphan(handle.run_id)

        assert os.write(release_write, b"X") == 1
        os.close(release_write)
        release_write = -1
        assert proc.wait(timeout=5) == 0
    finally:
        with contextlib.suppress(OSError):
            preparation.close()
        for fd in (ready_read, ready_write, release_read, release_write):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    lease = store.claim_pre_spawn_orphan(handle.run_id)
    assert lease is not None
    store.clear_pre_spawn_orphan(handle.run_id, lease)
    assert store.launch_inventory() == ([], set())


def test_run_store_refuses_another_format_without_writing(tmp_path: Path) -> None:
    """A state directory another PhaseSweep wrote is refused with both format numbers and left as it is."""
    state_dir = tmp_path / "state"
    RunStore(state_dir)
    other = MCP_STATE_FORMAT_VERSION - 1
    private_atomic_write_text(
        state_dir / ".phasesweep-format.json", json.dumps({"schema_version": other})
    )
    before = tree_snapshot(state_dir)

    with pytest.raises(
        mcp_runs.UnsupportedStateFormatError,
        match=f"format {other}; this PhaseSweep reads format {MCP_STATE_FORMAT_VERSION}",
    ):
        RunStore(state_dir)

    assert tree_snapshot(state_dir) == before


def test_state_reserves_recovery_on_pid_reuse_mismatch(tmp_path: Path) -> None:
    """A run whose PID now belongs to another process waits for recovery, since the trainers of its dead runner are not proven gone."""
    store = RunStore(tmp_path / "state")
    live_starttime = read_proc_starttime(os.getpid())
    if live_starttime is None:
        pytest.skip("/proc starttime unavailable; no PID-reuse guard")
    handle = make_run_handle(run_id="exp-x", pid=os.getpid(), starttime=live_starttime + 99_999)
    observation = store.observe(handle)
    assert observation.state == "running"
    assert observation.recovery_required
    assert not store.cleanup_uncertain_path(handle.run_id).exists()


def test_status_writer_refuses_a_non_finite_number_and_keeps_finite_bytes(tmp_path: Path) -> None:
    """No MCP payload carries a non-finite number, so the writer refuses one and keeps the file."""
    status_path = tmp_path / "status.json"
    finite = {"run_id": "exp-x", "returncode": 0, "metric": 0.5}
    mcp_runs.write_status_file(status_path, finite)

    with pytest.raises(ValueError, match="JSON compliant"):
        mcp_runs.write_status_file(status_path, {**finite, "metric": float("nan")})
    assert json.loads(status_path.read_text(), parse_constant=pytest.fail) == finite
