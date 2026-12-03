"""Run-handle store: persistence round-trip and derived run-state logic."""

from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import pytest

import phasesweep.mcp.runs as mcp_runs
from phasesweep.formats import CLEANUP_UNCERTAINTY_SCHEMA_VERSION, MCP_STATE_FORMAT_VERSION
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import (
    RunHandle,
    RunState,
    RunStore,
    TerminalStatus,
    UnreadableRecord,
    write_status_file,
)
from phasesweep.runtime.files import UnsafePrivatePathError, private_atomic_write_text
from phasesweep.runtime.reaper import read_boot_id, read_pid_namespace, read_proc_starttime
from tests.conftest import (
    file_mode,
    is_pid_zombie,
    patch_directory_fsync_failure,
    reaped_pid,
    requires_nonroot,
)
from tests.ledger_fixtures import tree_snapshot
from tests.mcp_helpers import (
    earlier_boot_id,
    live_runs,
    make_dead_run_handle,
    make_run_handle,
    write_run_status,
    write_unsafe_cleanup_status,
)


def test_launching_handle_reserves_concurrency_until_outcome_is_known(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-1", launch_state="launching")

    store.create(handle)
    loaded = store.get("exp-1")

    assert loaded == handle
    observation = store.observe(loaded)
    assert observation.state == "running"
    assert observation.recovery_required
    assert live_runs(store) == [loaded]


def test_create_serializes_before_reserving_the_final_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A serialization error cannot publish an empty or partial handle."""
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-serialization")

    def fail_serialization(*_args: object, **_kwargs: object) -> str:
        raise TypeError("injected serialization failure")

    monkeypatch.setattr(mcp_runs.json, "dumps", fail_serialization)

    with pytest.raises(TypeError, match="serialization"):
        store.create(handle)

    assert store.get(handle.run_id) is None
    assert list((tmp_path / "state" / "runs").glob("*.tmp")) == []


@pytest.mark.parametrize("failing_create", [1, 2, 3])
def test_prepare_launch_rolls_back_each_create_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_create: int,
) -> None:
    """Lease, snapshot, and handle create failures leave no capacity reservation."""
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id=f"exp-create-{failing_create}", launch_state="launching")
    real_create = mcp_runs.private_atomic_create_text
    calls = 0

    def fail_one_create(path: Path, text: str) -> None:
        nonlocal calls
        calls += 1
        if calls == failing_create:
            raise OSError(f"injected create {failing_create} failure")
        real_create(path, text)

    monkeypatch.setattr(mcp_runs, "private_atomic_create_text", fail_one_create)

    with pytest.raises(OSError, match=f"create {failing_create}"):
        store.prepare_launch(handle, b"experiment: exp\n")

    assert store.get(handle.run_id) is None
    assert not store.config_snapshot_path(handle.run_id).exists()
    assert not store.launch_lease_path(handle.run_id).exists()


def test_failed_pre_spawn_cleanup_retains_recoverable_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient rollback failure retains the proof needed for retry cleanup."""
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-cleanup", launch_state="launching")
    real_unlink = mcp_runs.unlink_durably
    real_create = store.create
    failed = False

    def fail_handle_create(_handle: object) -> None:
        raise OSError("injected handle create failure")

    def fail_snapshot_cleanup(path: Path, *, require_private_dir: bool) -> None:
        nonlocal failed
        if path == store.config_snapshot_path(handle.run_id) and not failed:
            failed = True
            raise OSError("injected pre-spawn cleanup failure")
        real_unlink(path, require_private_dir=require_private_dir)

    monkeypatch.setattr(store, "create", fail_handle_create)
    monkeypatch.setattr(mcp_runs, "unlink_durably", fail_snapshot_cleanup)
    with pytest.raises(OSError, match="handle create"):
        store.prepare_launch(handle, b"experiment: exp\n")

    assert failed
    assert store.launch_lease_path(handle.run_id).is_file()
    monkeypatch.setattr(store, "create", real_create)
    monkeypatch.setattr(mcp_runs, "unlink_durably", real_unlink)
    assert store.is_pre_spawn_orphan(handle.run_id)
    store.clear_pre_spawn_orphan(handle.run_id)
    assert store.launch_inventory() == ([], set())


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

    assert store.is_pre_spawn_orphan(handle.run_id)
    store.clear_pre_spawn_orphan(handle.run_id)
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
    with pytest.raises(ValueError, match="not a provably abandoned preparation"):
        store.clear_pre_spawn_orphan(handle.run_id)

    assert store.launch_lease_path(handle.run_id).is_file()
    assert store.config_snapshot_path(handle.run_id).is_file()
    assert store.log_path(handle.run_id).is_file()


@pytest.mark.parametrize("fail_directory_fsync", [False, True], ids=["durable", "fsync-failure"])
def test_update_allows_only_spawn_transition_and_idempotent_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_directory_fsync: bool
) -> None:
    store = RunStore(tmp_path / "state")
    pending = make_run_handle(run_id="exp-1", launch_state="launching")
    spawned = replace(
        pending,
        pid=os.getpid(),
        pgid=os.getpid(),
        pid_starttime=read_proc_starttime(os.getpid()),
        launch_state="spawned",
        boot_id=read_boot_id(),
        pid_namespace=read_pid_namespace(),
    )
    store.create(pending)

    if fail_directory_fsync:
        with monkeypatch.context() as patch:
            patch_directory_fsync_failure(patch, "injected update directory fsync failure")
            with pytest.raises(OSError, match="update directory fsync failure"):
                store.update(spawned)
    else:
        store.update(spawned)
    store.update(spawned)

    assert store.get("exp-1") == spawned
    with pytest.raises(ValueError, match="immutable field"):
        store.update(replace(spawned, experiment_id="other"))
    with pytest.raises(ValueError, match="immutable field"):
        store.update(replace(spawned, visible_params_at_launch="all"))
    with pytest.raises(ValueError, match="launching-to-spawned"):
        store.update(replace(spawned, pid=os.getppid(), pgid=os.getppid()))


def test_write_status_file_if_absent_creates_once_then_refuses(tmp_path: Path) -> None:
    """The first call creates the status; a second call reports it already exists."""
    status_path = tmp_path / "state" / "logs" / "exp-1.status.json"

    assert mcp_runs.write_status_file_if_absent(status_path, {"run_id": "exp-1"}) is True
    assert json.loads(status_path.read_text()) == {"run_id": "exp-1"}
    assert (
        mcp_runs.write_status_file_if_absent(status_path, {"run_id": "exp-1", "other": True})
        is False
    )
    assert json.loads(status_path.read_text()) == {"run_id": "exp-1"}
    assert list(status_path.parent.glob("*.tmp")) == []
    assert list(status_path.parent.glob(".*.tmp")) == []


def test_write_status_file_if_absent_rolls_back_on_post_link_fsync_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A post-link directory-fsync failure removes the newly created status file."""
    status_path = tmp_path / "state" / "logs" / "exp-1.status.json"
    patch_directory_fsync_failure(monkeypatch, "injected directory fsync failure")

    with pytest.raises(OSError, match="directory fsync"):
        mcp_runs.write_status_file_if_absent(status_path, {"run_id": "exp-1"})

    assert not status_path.exists()
    assert list(status_path.parent.glob("*.tmp")) == []
    assert list(status_path.parent.glob(".*.tmp")) == []


def test_private_create_rolls_back_when_staging_unlink_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure removing the published staging link releases the new reservation."""
    target = tmp_path / "state" / "identity.json"
    real_unlink = os.unlink
    failed = False

    def fail_staging_unlink(path: str | Path, *, dir_fd: int | None = None) -> None:
        nonlocal failed
        if not failed and str(path).endswith(".tmp") and target.exists():
            failed = True
            raise OSError("injected staging unlink failure")
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", fail_staging_unlink)
    with pytest.raises(OSError, match="staging unlink failure"):
        mcp_runs.private_atomic_create_text(target, "new")
    assert failed
    assert list(target.parent.iterdir()) == []


def test_mcp_state_files_are_private_under_permissive_umask(tmp_path: Path) -> None:
    old_umask = os.umask(0)
    try:
        store = RunStore(tmp_path / "state")
        handle = make_run_handle(run_id="exp-1")
        store.create(handle)
        write_status_file(store.status_path("exp-1"), {"run_id": "exp-1", "returncode": 0})
        store.mark_cleanup_uncertain(handle)
    finally:
        os.umask(old_umask)

    assert file_mode(tmp_path / "state") == 0o700
    assert file_mode(tmp_path / "state" / "runs") == 0o700
    assert file_mode(tmp_path / "state" / "logs") == 0o700
    assert file_mode(tmp_path / "state" / ".phasesweep-format.json") == 0o600
    assert file_mode(tmp_path / "state" / "runs" / "exp-1.json") == 0o600
    assert file_mode(tmp_path / "state" / "logs" / "exp-1.status.json") == 0o600
    assert file_mode(tmp_path / "state" / "logs" / "exp-1.cleanup_uncertain.json") == 0o600


def test_existing_store_is_observational_and_requires_run_store_layout(tmp_path: Path) -> None:
    missing = tmp_path / "mistyped-state"

    with pytest.raises(ValueError, match="expected directories are missing"):
        RunStore(missing, existing=True)

    assert not missing.exists()

    state_dir = tmp_path / "state"
    RunStore(state_dir)
    before_modes = {
        path: file_mode(path) for path in (state_dir, state_dir / "runs", state_dir / "logs")
    }

    RunStore(state_dir, existing=True)

    assert {
        path: file_mode(path) for path in (state_dir, state_dir / "runs", state_dir / "logs")
    } == before_modes


def test_run_store_marks_fresh_scaffolded_state(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    state_dir.chmod(0o700)
    private_atomic_write_text(state_dir / "origin", "catalog.yaml\n")

    RunStore(state_dir)

    marker = state_dir / ".phasesweep-format.json"
    assert json.loads(marker.read_text()) == {"schema_version": MCP_STATE_FORMAT_VERSION}
    assert file_mode(marker) == 0o600
    assert (state_dir / "origin").read_text() == "catalog.yaml\n"
    assert (state_dir / "runs").is_dir()
    assert (state_dir / "logs").is_dir()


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


def test_existing_store_requires_supported_format_marker_without_mutation(tmp_path: Path) -> None:
    """Without a marker or run handles, the path names some other directory."""
    state_dir = tmp_path / "state"
    RunStore(state_dir)
    (state_dir / ".phasesweep-format.json").unlink()
    before = tree_snapshot(state_dir)

    with pytest.raises(ValueError, match="no format marker and no run data") as wrong:
        RunStore(state_dir, existing=True)
    assert not isinstance(wrong.value, mcp_runs.UnsupportedStateFormatError)
    assert tree_snapshot(state_dir) == before


def _logs_deleted(tmp_path: Path) -> Path:
    state_dir = tmp_path / "state"
    RunStore(state_dir)
    (state_dir / "logs").rmdir()
    return state_dir


def _shared_project_dir(tmp_path: Path, mode: int) -> Path:
    project = tmp_path / "project"
    for path in (project, project / "runs", project / "logs"):
        path.mkdir(exist_ok=True)
        path.chmod(mode)
    return project


def _marker_mode(mode: int) -> Callable[[Path], Path]:
    def build(tmp_path: Path) -> Path:
        state_dir = tmp_path / "state"
        RunStore(state_dir)
        (state_dir / ".phasesweep-format.json").chmod(mode)
        return state_dir

    return build


def _marker_text(text: str) -> Callable[[Path], Path]:
    def build(tmp_path: Path) -> Path:
        state_dir = tmp_path / "state"
        RunStore(state_dir)
        private_atomic_write_text(state_dir / ".phasesweep-format.json", text)
        return state_dir

    return build


def _regular_file(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("x: 1\n")
    return catalog


def _below_regular_file(tmp_path: Path) -> Path:
    return _regular_file(tmp_path) / "state"


def _symlink_to_state_dir(tmp_path: Path) -> Path:
    RunStore(tmp_path / "real")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    return tmp_path / "link"


def _under_unsearchable_dir(tmp_path: Path) -> Path:
    locked = tmp_path / "someone-elses-home"
    locked.mkdir()
    locked.chmod(0o000)
    return locked / "state"


@pytest.mark.parametrize(
    ("build", "message"),
    [
        # The marker is there, so the directory is the state directory and the
        # missing, shared, or unreadable part of it is damage to restore.
        (_logs_deleted, "has its format marker but is missing"),
        pytest.param(_marker_mode(0o000), "cannot be read", marks=requires_nonroot),
        (_marker_mode(0o644), "with mode 0600; found"),
        (_marker_text("not json\n"), "is malformed"),
        (
            _marker_text(
                json.dumps({"schema_version": MCP_STATE_FORMAT_VERSION, "unexpected": True})
            ),
            "is malformed",
        ),
        # The CLI resolves a symlinked state_dir first; through the API the
        # marker is reached, so the link standing in for the directory is damage.
        (_symlink_to_state_dir, "is a symlink"),
        (
            _marker_text('{"schema_version": 0}\n'),
            f"uses format 0; this PhaseSweep reads format {MCP_STATE_FORMAT_VERSION}",
        ),
        # No marker and no run handles: the path names some other directory,
        # whatever its layout or permissions, and no chmod turns it into state.
        (
            lambda tmp_path: _shared_project_dir(tmp_path, 0o755),
            "no format marker and no run data",
        ),
        (
            lambda tmp_path: _shared_project_dir(tmp_path, 0o700),
            "no format marker and no run data",
        ),
        (_regular_file, "expected directories are missing"),
        # A walk that fails above state_dir never reached a state directory.
        (_below_regular_file, "is not reachable through real"),
        pytest.param(
            _under_unsearchable_dir, "is not reachable through real", marks=requires_nonroot
        ),
    ],
    ids=[
        "logs-deleted",
        "marker-mode-000",
        "marker-mode-0644",
        "marker-not-json",
        "marker-extra-field",
        "symlinked-state-dir",
        "marker-other-format",
        "shared-project-dir",
        "private-project-dir",
        "regular-file",
        "below-regular-file",
        "under-unsearchable-dir",
    ],
)
def test_recovery_tells_a_wrong_state_dir_from_a_damaged_one(
    tmp_path: Path, build: Callable[[Path], Path], message: str
) -> None:
    """recover-run tells a wrong path, a damaged state dir, and another release's apart."""
    state_dir = build(tmp_path)
    locked = tmp_path / "someone-elses-home"
    try:
        with pytest.raises(RunRecoveryError) as excinfo:
            recover_run(state_dir, "exp-1", confirm=False, emit=lambda _message: None)
    finally:
        if locked.exists():
            locked.chmod(0o700)
    assert message in str(excinfo.value)


@pytest.mark.parametrize(
    "unsafe",
    [
        "../../etc/passwd",
        "a/b",
        "..",
        "exp-1/../../../secret",
        "exp 1",
        "exp.1",
        "exp-1\n",
        "",
    ],
)
def test_get_rejects_unsafe_run_id(tmp_path: Path, unsafe: str) -> None:
    # An agent-supplied id must never be interpolated into a path it could use
    # to escape the runs dir; an out-of-shape id reads as a missing handle.
    store = RunStore(tmp_path / "state")
    store.create(make_run_handle(run_id="exp-1"))
    assert store.get(unsafe) is None


def test_launch_inventory_reports_malformed_and_orphaned_run_authority(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    store.create(make_run_handle(run_id="exp-valid"))
    store.create(make_run_handle(run_id="exp-valid-2"))
    private_atomic_write_text(tmp_path / "state" / "runs" / "broken.json", "{not valid json")
    store.log_path("broken").write_text("runner may still exist\n")
    store.config_snapshot_path("exp-orphan").write_text("experiment: orphan\n")
    store.status_path("exp-orphan").write_text("{}\n")
    store.status_path("exp-dangling").symlink_to("missing-status.json")
    store.log_path("exp-directory").mkdir()
    (tmp_path / "state" / "logs" / "exp-transition.transition.lock").write_text("")
    store.heartbeat_path("exp-heartbeat").write_text("")

    handles, unreadable_records = store.launch_inventory()

    assert {handle.run_id for handle in handles} == {"exp-valid", "exp-valid-2"}
    assert unreadable_records == {
        UnreadableRecord(run_id, run_id)
        for run_id in (
            "broken",
            "exp-dangling",
            "exp-directory",
            "exp-heartbeat",
            "exp-orphan",
            "exp-transition",
        )
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "other"),
        ("experiment_id", "../bad"),
        ("experiment_id", 7),
        ("config_sha256", []),
        ("config_sha256", "a" * 63),
        ("config_sha256", "A" * 64),
        ("pid", 0),
        ("pid", "123"),
        ("pgid", 0),
        ("pgid", "123"),
        ("pid_starttime", 0),
        ("pid_starttime", "123"),
        ("pid_starttime", None),
        ("launch_state", "bogus"),
        ("started_at", "not-a-timestamp"),
        ("started_at", "2026-07-17T12:00:00"),
        ("boot_id", ""),
        ("boot_id", "malformed"),
        ("boot_id", 12345),
        ("boot_id", None),
        ("pid_namespace", ""),
        ("pid_namespace", "malformed"),
        ("pid_namespace", "net:[4026531840]@1"),
        ("pid_namespace", "pid:[0]@1"),
        ("pid_namespace", "pid:[4026531836]"),
        ("pid_namespace", "pid:[4026531836]@"),
        ("pid_namespace", 4026531836),
        ("pid_namespace", None),
        ("visible_params_at_launch", "some"),
        ("visible_params_at_launch", [""]),
        ("visible_params_at_launch", ["lr", "lr"]),
        ("visible_params_at_launch", ["lr", 1]),
        ("visible_params_at_launch", {"lr": True}),
        ("visible_params_at_launch", None),
    ],
)
def test_loaded_handle_shape_is_validated(tmp_path: Path, field: str, value: object) -> None:
    """A handle whose shape is invalid, or whose run id differs from its filename, is not loaded."""
    store = RunStore(tmp_path / "state")
    payload = asdict(make_run_handle(run_id="exp-1"))
    payload[field] = value
    private_atomic_write_text(
        tmp_path / "state" / "runs" / "exp-1.json",
        json.dumps(payload),
    )

    assert store.get("exp-1") is None
    assert store.launch_inventory()[0] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("pid", os.getpid()),
        ("pgid", os.getpid()),
        ("boot_id", "11111111-1111-1111-1111-111111111111"),
        ("pid_namespace", "pid:[4026531836]@1"),
    ],
    ids=["pid", "pgid", "boot-id", "pid-namespace"],
)
def test_launching_handle_cannot_have_process_identity(
    tmp_path: Path, field: str, value: object
) -> None:
    store = RunStore(tmp_path / "state")
    payload = asdict(make_run_handle(run_id="exp-1", launch_state="launching"))
    payload[field] = value
    private_atomic_write_text(
        tmp_path / "state" / "runs" / "exp-1.json",
        json.dumps(payload),
    )

    assert store.get("exp-1") is None
    assert store.launch_inventory()[0] == []


def test_latest_run_for_computes_newest_with_stable_tiebreaker(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    older = replace(
        make_run_handle(run_id="srv-z", experiment_id="srv"),
        started_at="2026-07-17T12:00:00+00:00",
    )
    newer_a = replace(
        make_run_handle(run_id="srv-a", experiment_id="srv"),
        started_at="2026-07-17T13:00:00+00:00",
    )
    newer_b = replace(newer_a, run_id="srv-b")
    unrelated = replace(newer_a, run_id="other-a", experiment_id="other")
    for handle in (newer_b, unrelated, older, newer_a):
        store.create(handle)

    assert store.latest_run_for("srv") == newer_b
    assert store.latest_run_for("missing") is None


@dataclass(frozen=True)
class _RunObservationCase:
    """One run observation and the verdicts this input pins."""

    state: RunState
    runner: Literal["live", "dead", "earlier-boot", "missing-boot"] = "live"
    record: dict[str, object] | Literal["cleanup-marker"] | None = None
    recovery_required: bool | None = None
    cleanup_recovery_required: bool | None = None
    releases_slot: bool = False


@pytest.mark.parametrize(
    "case",
    [
        *[
            pytest.param(
                _RunObservationCase(
                    state, record={"returncode": returncode, "error_class": error_class}
                ),
                id=f"live-terminal-{label}",
            )
            for label, returncode, error_class, state in (
                ("success", 0, None, "succeeded"),
                ("sigterm", 143, "cancelled", "cancelled"),
                ("sigint", 130, "cancelled", "cancelled"),
                ("failure", 1, "RuntimeError", "failed"),
            )
        ],
        pytest.param(
            _RunObservationCase(
                "succeeded",
                record={
                    "returncode": 0,
                    "error_class": None,
                    "cleanup_confirmed": True,
                    "result_snapshot_state": "failed",
                    "result_snapshot_error": "InterruptedFinalization",
                },
            ),
            id="success-with-failed-snapshot",
        ),
        pytest.param(
            _RunObservationCase(
                "failed",
                runner="dead",
                record={"returncode": 1, "error_class": "RuntimeError", "cleanup_confirmed": True},
                releases_slot=True,
            ),
            id="dead-terminal-failure-releases-slot",
        ),
        pytest.param(_RunObservationCase("running"), id="live-without-status"),
        pytest.param(
            _RunObservationCase("running", runner="missing-boot", recovery_required=True),
            id="dead-without-boot-id",
        ),
        pytest.param(
            _RunObservationCase(
                "failed",
                runner="earlier-boot",
                record="cleanup-marker",
                recovery_required=False,
                cleanup_recovery_required=False,
            ),
            id="earlier-boot-with-cleanup-marker",
        ),
        pytest.param(
            _RunObservationCase(
                "failed",
                runner="earlier-boot",
                record={
                    "returncode": 1,
                    "error_class": "UnsafeProcessCleanupError",
                    "cleanup_confirmed": False,
                },
                recovery_required=True,
                cleanup_recovery_required=True,
            ),
            id="earlier-boot-with-unconfirmed-terminal-cleanup",
        ),
        *[
            pytest.param(
                _RunObservationCase(
                    state,
                    runner="dead",
                    record={"returncode": returncode, "error_class": error_class},
                ),
                id=f"dead-terminal-{label}",
            )
            for label, returncode, error_class, state in (
                ("sigint", 130, "cancelled", "cancelled"),
                ("sigterm", 143, "cancelled", "cancelled"),
                ("sighup", 129, "cancelled", "cancelled"),
                ("signal-code-without-cancellation", 143, "RuntimeError", "failed"),
            )
        ],
    ],
)
def test_run_observation_from_saved_evidence(tmp_path: Path, case: _RunObservationCase) -> None:
    """Run state and recovery follow runner identity and the status or marker it recorded."""
    state_dir = tmp_path / "state"
    store = RunStore(state_dir)
    if case.runner == "live":
        handle = make_run_handle(run_id="exp-1")
    else:
        boot_id = earlier_boot_id() if case.runner == "earlier-boot" else None
        handle = make_dead_run_handle(run_id="exp-1", boot_id=boot_id)
        if case.runner == "missing-boot":
            handle = replace(handle, boot_id=None)
            assert handle.boot_id is None
        store.create(handle)

    before = None
    if case.record == "cleanup-marker":
        store.mark_cleanup_uncertain(handle)
        before = tree_snapshot(state_dir)
        assert store.cleanup_uncertain(handle)
    elif case.record is not None:
        write_run_status(store, handle.run_id, **case.record)

    observation = store.observe(handle)
    assert observation.state == case.state
    if case.recovery_required is not None:
        assert observation.recovery_required is case.recovery_required
    if case.cleanup_recovery_required is not None:
        assert observation.cleanup_recovery_required is case.cleanup_recovery_required
    if case.releases_slot:
        assert live_runs(store) == []
    if case.runner == "missing-boot":
        assert not store.cleanup_uncertain_path(handle.run_id).exists()
    if before is not None:
        assert tree_snapshot(state_dir) == before


@pytest.mark.parametrize("runner_live", [True, False], ids=["live_runner", "dead_runner"])
def test_pending_result_snapshot_keeps_run_live_until_finalized(
    tmp_path: Path, runner_live: bool
) -> None:
    """A pending snapshot keeps the run running; only a dead runner needs recovery for it."""
    store = RunStore(tmp_path / "state")
    make_handle = make_run_handle if runner_live else make_dead_run_handle
    handle = make_handle(run_id="exp-1", experiment_id="exp")
    store.create(handle)
    write_run_status(
        store,
        "exp-1",
        returncode=0,
        error_class=None,
        cleanup_confirmed=True,
        result_snapshot_state="pending",
    )

    observation = store.observe(handle)
    assert observation.state == "running"
    assert observation.snapshot_recovery_required == (not runner_live)
    assert observation.recovery_required == (not runner_live)
    assert live_runs(store) == [handle]

    write_run_status(
        store,
        "exp-1",
        returncode=0,
        error_class=None,
        cleanup_confirmed=True,
        result_snapshot_state="complete",
        result_snapshot={},
    )

    observation = store.observe(handle)
    assert observation.state == "succeeded"
    assert not observation.snapshot_recovery_required
    assert not observation.recovery_required
    assert live_runs(store) == []


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param([], id="not-object"),
        pytest.param({"run_id": "exp-1", "returncode": 0}, id="missing-cleanup"),
        *[
            pytest.param(
                {**{"run_id": "exp-1", "returncode": 0, "cleanup_confirmed": True}, **changes},
                id=case,
            )
            for case, changes in [
                ("wrong-run", {"run_id": "other"}),
                ("string-returncode", {"returncode": "0"}),
                ("boolean-returncode", {"returncode": True}),
                ("null-cleanup", {"cleanup_confirmed": None}),
                ("string-cleanup", {"cleanup_confirmed": "yes"}),
                ("error-class", {"error_class": 3}),
                ("snapshot-state", {"result_snapshot_state": "unknown"}),
                ("missing-snapshot", {"result_snapshot_state": "complete"}),
                ("missing-publication-generation", {"result_publication_state": "prepared"}),
                (
                    "publication-state",
                    {
                        "result_snapshot_state": "pending",
                        "result_snapshot": {},
                        "result_publication_state": "unknown",
                        "result_publication_generation_id": "exp-1",
                    },
                ),
                (
                    "prepared-complete",
                    {
                        "result_snapshot_state": "complete",
                        "result_snapshot": {},
                        "result_publication_state": "prepared",
                        "result_publication_generation_id": "exp-1",
                    },
                ),
                ("snapshot-error", {"result_snapshot_error": 3}),
                ("recovered-ids-type", {"recovered_attempt_ids": "attempt-1"}),
                ("empty-recovered-id", {"recovered_attempt_ids": [""]}),
                ("generation-map-type", {"recovered_attempt_generations": []}),
                ("empty-generation-id", {"recovered_attempt_generations": {"attempt-1": ""}}),
                ("uncertain-ids-type", {"uncertain_attempt_ids": "attempt-1"}),
                ("empty-uncertain-id", {"uncertain_attempt_ids": [""]}),
            ]
        ],
    ],
)
def test_status_payload_shape_is_validated(tmp_path: Path, payload: object) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_run_handle(run_id="exp-1")
    private_atomic_write_text(store.status_path("exp-1"), json.dumps(payload))

    assert store.recorded_terminal_status(handle) is None
    assert store.observe(handle).state == "running"


def test_dead_runner_without_status_stays_live_until_recovery_evidence(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1")
    store.create(handle)
    before = tree_snapshot(tmp_path / "state")

    observation = store.observe(handle)
    assert observation.state == "running"
    assert observation.recovery_required
    assert live_runs(store) == [handle]
    assert not store.cleanup_uncertain(handle)
    assert tree_snapshot(tmp_path / "state") == before

    private_atomic_write_text(
        store.cleanup_recovery_path("exp-1"),
        json.dumps(
            {
                "run_id": "exp-1",
                "config_sha256": handle.config_sha256,
                "cleanup_confirmed": True,
                "reaped_attempt_ids": [],
                "reaped_attempt_locations": {},
            }
        ),
    )

    assert store.observe(handle).state == "failed"


@pytest.mark.parametrize(
    ("confirmed", "accepted"), [(True, True), (1, False), (1.0, False), (False, False)]
)
def test_cleanup_recovery_record_counts_only_a_json_true_confirmation(
    tmp_path: Path, confirmed: object, accepted: bool
) -> None:
    """A recovery record releases a dead run only when ``cleanup_confirmed`` is JSON ``true``."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1")
    store.create(handle)
    private_atomic_write_text(
        store.cleanup_recovery_path("exp-1"),
        json.dumps(
            {
                "run_id": "exp-1",
                "config_sha256": handle.config_sha256,
                "cleanup_confirmed": confirmed,
                "reaped_attempt_ids": [],
                "reaped_attempt_locations": {},
            }
        ),
    )

    assert (store.cleanup_recovery(handle) is not None) is accepted
    assert store.observe(handle).state == ("failed" if accepted else "running")


@pytest.mark.parametrize("version", [True, float(CLEANUP_UNCERTAINTY_SCHEMA_VERSION)])
def test_cleanup_marker_refuses_a_schema_version_that_only_equals_the_integer(
    tmp_path: Path, version: object
) -> None:
    """A marker whose ``schema_version`` is ``true`` or a float is not a current marker."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1")
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    assert store.cleanup_uncertain(handle)
    marker = store.cleanup_uncertain_path("exp-1")
    payload = json.loads(marker.read_text())
    payload["schema_version"] = version
    private_atomic_write_text(marker, json.dumps(payload))

    assert not store.cleanup_uncertain(handle)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param([], id="not-object"),
        pytest.param({"run_id": "exp-1", "cleanup_confirmed": False}, id="missing-config-digest"),
        *[
            pytest.param(
                {
                    **{
                        "schema_version": CLEANUP_UNCERTAINTY_SCHEMA_VERSION,
                        "run_id": "exp-1",
                        "config_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "cleanup_confirmed": False,
                    },
                    **changes,
                },
                id=case,
            )
            for case, changes in [
                ("wrong-run", {"run_id": "other"}),
                (
                    "wrong-digest",
                    {
                        "config_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                    },
                ),
                ("cleanup-confirmed", {"cleanup_confirmed": True}),
                ("pid-type", {"pid": "123"}),
                ("pgid-zero", {"pgid": 0}),
                ("starttime-boolean", {"pid_starttime": True}),
                ("pgid-without-pid", {"pgid": 4242}),
                ("starttime-without-pid", {"pid_starttime": 123}),
                ("missing-pgid", {"pid": 4242, "pid_starttime": 123}),
                ("boot_id_empty", {"boot_id": ""}),
                ("boot_id_malformed", {"boot_id": "malformed"}),
                ("boot_id_integer", {"boot_id": 12345}),
                ("boot_id_boolean", {"boot_id": True}),
                ("pid_namespace_empty", {"pid_namespace": ""}),
                ("pid_namespace_malformed", {"pid_namespace": "malformed"}),
                ("pid_namespace_without_pid_1_start_time", {"pid_namespace": "pid:[4026539001]"}),
                ("pid_namespace_integer", {"pid_namespace": 4026531836}),
            ]
        ],
    ],
)
def test_cleanup_uncertain_marker_shape_is_validated(tmp_path: Path, payload: object) -> None:
    """A marker with an invalid shape, including an invalid boot id or PID namespace, is not trusted."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1", config_sha256="a" * 64)
    store.create(handle)
    private_atomic_write_text(store.cleanup_uncertain_path("exp-1"), json.dumps(payload))
    before = tree_snapshot(tmp_path / "state")

    assert not store.cleanup_uncertain(handle)
    observation = store.observe(handle)
    assert observation.state == "running"
    assert not store.cleanup_uncertain(handle)
    assert observation.recovery_required
    assert tree_snapshot(tmp_path / "state") == before


def test_cleanup_uncertain_marker_preserves_spawned_identity_for_pending_handle(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "state")
    pending = make_run_handle(
        run_id="exp-1",
        config_sha256="a" * 64,
        launch_state="launching",
    )
    runner_pid = reaped_pid()
    spawned = make_run_handle(
        run_id="exp-1",
        config_sha256="a" * 64,
        pid=runner_pid,
        starttime=111,
    )
    store.create(pending)

    store.mark_cleanup_uncertain(spawned)
    store.mark_cleanup_uncertain(pending)

    marker = json.loads(store.cleanup_uncertain_path("exp-1").read_text())
    assert marker["pid"] == runner_pid
    assert marker["pgid"] == runner_pid
    assert marker["pid_starttime"] == 111
    identity = store.cleanup_identity(pending)
    assert (identity.pid, identity.pgid, identity.pid_starttime) == (runner_pid, runner_pid, 111)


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


def test_confirmed_terminal_status_supersedes_stale_cleanup_marker(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1")
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    write_run_status(
        store,
        "exp-1",
        returncode=143,
        error_class="cancelled",
        cleanup_confirmed=True,
    )
    before = tree_snapshot(tmp_path / "state")

    observation = store.observe(handle)
    assert observation.state == "cancelled"
    assert store.cleanup_uncertain_path("exp-1").exists()
    assert not observation.cleanup_recovery_required
    assert not observation.recovery_required
    assert tree_snapshot(tmp_path / "state") == before


@pytest.mark.parametrize(
    "record_fields",
    [
        pytest.param({"config_sha256": "b" * 64}, id="hash_of_another_config"),
        pytest.param({}, id="missing_reaped_fields"),
        pytest.param({"reaped_attempt_ids": "not-a-list"}, id="reaped_ids_not_a_list"),
        pytest.param({"reaped_attempt_ids": [""]}, id="reaped_ids_blank_entry"),
        pytest.param({"reaped_attempt_ids": [1]}, id="reaped_ids_non_string_entry"),
        pytest.param({"reaped_attempt_ids": {}}, id="reaped_ids_mapping"),
    ],
)
def test_cleanup_recovery_rejects_records_that_cannot_release_the_reservation(
    tmp_path: Path,
    record_fields: dict[str, object],
) -> None:
    """A recovery record for another config, missing a reaped field, or malformed is refused.

    ``record_fields`` overrides a record that is otherwise valid for the handle
    but carries no reaped details.
    """
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-1", config_sha256="a" * 64)
    store.create(handle)
    write_unsafe_cleanup_status(store, handle.run_id)
    private_atomic_write_text(
        store.cleanup_recovery_path(handle.run_id),
        json.dumps(
            {
                "run_id": handle.run_id,
                "config_sha256": handle.config_sha256,
                "cleanup_confirmed": True,
                **record_fields,
            }
        ),
    )

    assert not store.cleanup_recovery(handle)
    observation = store.observe(handle)
    assert observation.state == "running"
    assert observation.recovery_required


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

    attempt_ids, locations = store.cleanup_recovered_attempt_evidence(handle)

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
    attempt_ids, locations = store.cleanup_recovered_attempt_evidence(handle)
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


@pytest.mark.integration
def test_state_reserves_recovery_for_zombie_runner_without_status(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    # Kill a child that is paused until signalled. As its unreaping parent, the
    # PID lingers as a zombie that os.kill(pid, 0) still reports as alive.
    proc = subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"])
    try:
        starttime = read_proc_starttime(proc.pid)
        os.kill(proc.pid, signal.SIGKILL)
        deadline = time.time() + 5
        while time.time() < deadline and not is_pid_zombie(proc.pid):
            time.sleep(0.02)
        assert is_pid_zombie(proc.pid)
        handle = make_run_handle(run_id="zomb", pid=proc.pid, starttime=starttime)
        observation = store.observe(handle)
        assert observation.state == "running"
        assert observation.recovery_required
        assert not store.cleanup_uncertain_path(handle.run_id).exists()
        # observe() reaped the child, so the zombie is gone, not merely filtered.
        assert not is_pid_zombie(proc.pid)
    finally:
        proc.wait()


def test_observation_uses_one_terminal_record_for_state_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent replacement cannot mix terminal cleanup facts within a decision."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="exp-observation")
    write_unsafe_cleanup_status(store, handle.run_id)
    read_status = store._read_status
    reads = 0

    def read_then_replace(saved: RunHandle) -> TerminalStatus | None:
        nonlocal reads
        reads += 1
        status = read_status(saved)
        write_run_status(store, saved.run_id, returncode=0, cleanup_confirmed=True)
        return status

    monkeypatch.setattr(store, "_read_status", read_then_replace)
    observation = store.observe(handle)

    assert reads == 1
    assert observation.state == "running"
    assert observation.recovery_required
    assert observation.cleanup_recovery_required
    assert observation.terminal_status is not None
    assert observation.terminal_status["cleanup_confirmed"] is False
    assert store.observe(handle).state == "succeeded"
