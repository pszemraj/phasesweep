"""Run-handle store: persistence round-trip and derived run-state logic."""

from __future__ import annotations

import contextlib
import json
import os
import select
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import phasesweep.mcp.runs as mcp_runs
from phasesweep.formats import CLEANUP_UNCERTAINTY_SCHEMA_VERSION, MCP_STATE_FORMAT_VERSION
from phasesweep.mcp.runs import (
    RunStore,
)
from phasesweep.runtime.files import (
    UnsafePrivatePathError,
    private_atomic_write_text,
)
from phasesweep.runtime.reaper import read_proc_starttime
from tests.ledger_fixtures import tree_snapshot
from tests.mcp_helpers import (
    earlier_boot_id,
    make_dead_run_handle,
    make_run_handle,
    write_run_status,
    write_unsafe_cleanup_status,
)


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


def test_free_launch_lease_cannot_override_missing_handle_with_runner_log(
    tmp_path: Path,
) -> None:
    """A stale lease cannot erase the remaining evidence of a spawned runner."""
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-stale-lease", launch_state="launching")
    preparation = store.prepare_launch(handle, b"experiment: exp\n")
    preparation.close()
    handle_path = tmp_path / "state" / "runs" / f"{handle.run_id}.json"
    handle_path.unlink()
    store.log_path(handle.run_id).write_text("runner may still be active\n")

    assert not store.is_pre_spawn_orphan(handle.run_id)

    assert store.launch_lease_path(handle.run_id).is_file()
    assert store.config_snapshot_path(handle.run_id).is_file()
    assert store.log_path(handle.run_id).is_file()


@pytest.mark.parametrize(
    ("marker_text", "match"),
    [
        ("not json\n", "format marker .* is malformed"),
        (
            json.dumps({"schema_version": MCP_STATE_FORMAT_VERSION, "unexpected": True}),
            "format marker .* is malformed",
        ),
        (
            '{"schema_version": 0}\n',
            f"format marker uses format 0; this PhaseSweep reads format {MCP_STATE_FORMAT_VERSION}",
        ),
        (
            json.dumps({"schema_version": MCP_STATE_FORMAT_VERSION - 1}),
            f"format marker uses format {MCP_STATE_FORMAT_VERSION - 1}; "
            f"this PhaseSweep reads format {MCP_STATE_FORMAT_VERSION}",
        ),
        # A missing or non-integer version is damage to restore, never another format.
        ('{"schema_version": true}\n', "format marker .* is malformed"),
        ('{"schema_version": "x"}\n', "format marker .* is malformed"),
        ("{}\n", "format marker .* is malformed"),
    ],
)
def test_run_store_rejects_invalid_format_marker_without_mutation(
    tmp_path: Path,
    marker_text: str,
    match: str,
) -> None:
    state_dir = tmp_path / "state"
    RunStore(state_dir)
    marker = state_dir / ".phasesweep-format.json"
    private_atomic_write_text(marker, marker_text)
    before = tree_snapshot(state_dir)

    # A malformed marker is damage to restore; another format is a format refusal.
    with pytest.raises((UnsafePrivatePathError, ValueError), match=match) as caught:
        RunStore(state_dir)
    damaged = "is malformed" in match
    assert isinstance(caught.value, UnsafePrivatePathError) is damaged
    assert isinstance(caught.value, mcp_runs.UnsupportedStateFormatError) is not damaged

    assert tree_snapshot(state_dir) == before


@pytest.mark.parametrize(
    ("evidence", "text"),
    [
        (lambda store, _: store.status_path("exp-1"), '{"run_id": "exp-1", "returncode": 0}\n'),
        (lambda store, _: store.log_path("exp-1"), "runner output\n"),
        (lambda store, _: store.launch_lease_path("exp-1"), ""),
        (lambda _, state_dir: state_dir / "audit.jsonl", '{"tool":"launch_run"}\n'),
    ],
    ids=["status", "log", "lease", "audit"],
)
def test_run_store_refuses_unmarked_durable_state_before_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: Callable[[RunStore, Path], Path],
    text: str,
) -> None:
    state_dir = tmp_path / "state"
    private_atomic_write_text(evidence(RunStore(state_dir), state_dir), text)
    marker = state_dir / ".phasesweep-format.json"
    marker.unlink()
    before = tree_snapshot(state_dir)
    initialized: list[Path] = []

    real_ensure_private_dir = mcp_runs.ensure_private_dir

    def fail_if_initialized(path: Path, *, create: bool = True) -> None:
        if not create:
            real_ensure_private_dir(path, create=False)
            return
        initialized.append(path)
        raise AssertionError("unmarked durable state must not be initialized")

    monkeypatch.setattr(mcp_runs, "ensure_private_dir", fail_if_initialized)

    with pytest.raises(mcp_runs.UnsupportedStateFormatError, match="no format marker"):
        RunStore(state_dir)

    assert initialized == []
    assert tree_snapshot(state_dir) == before


@pytest.mark.parametrize(
    ("record_fields", "include_reaped", "accepted"),
    [
        pytest.param({}, True, True, id="json-true"),
        pytest.param({"cleanup_confirmed": 1}, True, False, id="confirmation-int"),
        pytest.param({"cleanup_confirmed": 1.0}, True, False, id="confirmation-float"),
        pytest.param({"cleanup_confirmed": False}, True, False, id="confirmation-false"),
        pytest.param({"config_sha256": "b" * 64}, False, False, id="hash_of_another_config"),
        pytest.param({}, False, False, id="missing_reaped_fields"),
        pytest.param(
            {"reaped_attempt_ids": "not-a-list"}, False, False, id="reaped_ids_not_a_list"
        ),
        pytest.param({"reaped_attempt_ids": [""]}, False, False, id="reaped_ids_blank_entry"),
        pytest.param({"reaped_attempt_ids": [1]}, False, False, id="reaped_ids_non_string_entry"),
        pytest.param({"reaped_attempt_ids": {}}, False, False, id="reaped_ids_mapping"),
    ],
)
def test_cleanup_recovery_record_counts_only_a_json_true_confirmation(
    tmp_path: Path, record_fields: dict[str, object], include_reaped: bool, accepted: bool
) -> None:
    """A matching recovery record needs a JSON true confirmation and valid reaped details."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1", config_sha256="a" * 64)
    store.create(handle)
    record: dict[str, object] = {
        "run_id": handle.run_id,
        "config_sha256": handle.config_sha256,
        "cleanup_confirmed": True,
    }
    if include_reaped:
        record.update(reaped_attempt_ids=[], reaped_attempt_locations={})
    else:
        write_unsafe_cleanup_status(store, handle.run_id)
    record.update(record_fields)
    private_atomic_write_text(store.cleanup_recovery_path(handle.run_id), json.dumps(record))

    assert (store.cleanup_recovery(handle) is not None) is accepted
    observation = store.observe(handle)
    assert observation.state == ("failed" if accepted else "running")
    if not include_reaped:
        assert observation.recovery_required


def test_cleanup_marker_cannot_move_a_spawned_identity_to_another_namespace(
    tmp_path: Path,
) -> None:
    """A marker naming a different PID namespace than the handle is not trusted."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1", config_sha256="a" * 64)
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    marker_path = store.cleanup_uncertain_path(handle.run_id)
    marker = json.loads(marker_path.read_text())
    marker["pid_namespace"] = "pid:[4026539001]@100"
    private_atomic_write_text(marker_path, json.dumps(marker))

    assert not store.cleanup_uncertain(handle)
    assert store.cleanup_identity(handle).pid_namespace == handle.pid_namespace


def test_cleanup_marker_cannot_override_live_spawned_identity(tmp_path: Path) -> None:
    """A conflicting marker cannot declare a live spawned runner to be from an old boot."""
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-1", config_sha256="a" * 64)
    store.create(handle)
    private_atomic_write_text(
        store.cleanup_uncertain_path(handle.run_id),
        json.dumps(
            {
                "schema_version": CLEANUP_UNCERTAINTY_SCHEMA_VERSION,
                "run_id": handle.run_id,
                "config_sha256": handle.config_sha256,
                "pid": handle.pid,
                "pgid": handle.pgid,
                "pid_starttime": handle.pid_starttime,
                "boot_id": earlier_boot_id(),
                "cleanup_confirmed": False,
            }
        ),
    )

    assert store.runner_may_be_alive(handle)
    assert not store.cleanup_uncertain(handle)
    assert store.cleanup_identity(handle).boot_id == handle.boot_id
    observation = store.observe(handle)
    assert observation.state == "running"
    assert not observation.recovery_required


def test_terminal_status_written_during_liveness_check_does_not_require_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-racing-status")
    store.create(handle)

    def runner_finishes(_pid: int | None, _starttime: int | None) -> bool:
        write_run_status(
            store,
            handle.run_id,
            returncode=0,
            cleanup_confirmed=True,
            result_snapshot_state="failed",
        )
        return False

    monkeypatch.setattr(mcp_runs, "is_same_live_process", runner_finishes)
    observation = store.observe(handle)
    assert observation.state == "succeeded"
    assert observation.recovery_required is False
    assert not store.cleanup_uncertain_path(handle.run_id).exists()


def test_cleanup_recovered_attempt_evidence_uses_one_authorized_snapshot(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-1", config_sha256="a" * 64)
    write_unsafe_cleanup_status(
        store,
        handle.run_id,
        recovered_attempt_ids=["runner-match", "runner-other"],
        recovered_attempt_generations={
            "runner-match": handle.run_id,
            "runner-other": "other-run",
        },
    )
    private_atomic_write_text(
        store.cleanup_recovery_path(handle.run_id),
        json.dumps(
            {
                "run_id": handle.run_id,
                "config_sha256": handle.config_sha256,
                "cleanup_confirmed": True,
                "reaped_attempt_ids": ["operator-match"],
                "reaped_attempt_locations": {
                    "operator-match": {
                        "phase": "p",
                        "trial_number": 3,
                        "generation_id": handle.run_id,
                    },
                    "not-authorized": {
                        "phase": "p",
                        "trial_number": 4,
                        "generation_id": handle.run_id,
                    },
                },
            }
        ),
    )

    attempt_ids, locations = store.cleanup_recovered_attempt_evidence(
        handle, store.recorded_terminal_status(handle)
    )

    assert attempt_ids == {"runner-match", "operator-match"}
    assert locations == {"operator-match": ("p", 3, handle.run_id)}

    # Optional runner evidence may be persisted as null by a partial writer;
    # the operator record remains independently usable.
    write_unsafe_cleanup_status(
        store,
        handle.run_id,
        recovered_attempt_ids=None,
        recovered_attempt_generations={"runner-match": handle.run_id},
    )
    attempt_ids, locations = store.cleanup_recovered_attempt_evidence(
        handle, store.recorded_terminal_status(handle)
    )
    assert attempt_ids == {"operator-match"}
    assert locations == {"operator-match": ("p", 3, handle.run_id)}


def test_state_reserves_recovery_on_pid_reuse_mismatch(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    live_starttime = read_proc_starttime(os.getpid())
    if live_starttime is None:
        pytest.skip("/proc starttime unavailable; no PID-reuse guard")
    # PID is alive (our own) but the saved starttime does not match, so it is a
    # different process than the one we launched. The runner is gone, but its
    # separately-sessioned descendants are not proven gone, so fail closed.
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
    assert status_path.read_text() == json.dumps(finite, indent=2) + "\n"

    with pytest.raises(ValueError, match="JSON compliant"):
        mcp_runs.write_status_file(status_path, {**finite, "metric": float("nan")})
    assert json.loads(status_path.read_text(), parse_constant=pytest.fail) == finite
