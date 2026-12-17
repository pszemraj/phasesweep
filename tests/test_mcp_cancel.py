"""MCP server cancel behavior. Logic that does not need a real detached runner."""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
from pathlib import Path

import pytest

import phasesweep.mcp.errors as mcp_errors
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.mcp.errors import (
    PermissionDeniedError,
)
from phasesweep.mcp.failures import cleanup_uncertain_payload, terminal_failure_payload
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunHandle, RunnerView, RunObservation, RunStore
from phasesweep.mcp.tools import PhaseSweepMCP
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
    earlier_boot_id,
    make_mcp_app,
    make_run_handle,
    side_effect_app,
    stage_dead_run,
    write_mcp_catalog,
    write_run_status,
    write_srv_catalog,
    write_srv_config,
    write_unsafe_cleanup_status,
)
from tests.recovery_helpers import recover_run_cli, write_launched_stale_trial


def _kill_records_cancellation(
    monkeypatch: pytest.MonkeyPatch, store: RunStore, run_id: str
) -> None:
    """Replace the group kill with one that writes the cancelled status a stopped runner leaves."""

    def fake_kill_stale_group(*args: object, **kwargs: object) -> bool:
        write_run_status(
            store, run_id, returncode=143, error_class="cancelled", cleanup_confirmed=True
        )
        return True

    monkeypatch.setattr("phasesweep.mcp.tools.kill_stale_group", fake_kill_stale_group)


@pytest.mark.parametrize("granted", [True, False], ids=["later-grant", "later-revocation"])
@pytest.mark.parametrize("reassigned", [False, True], ids=["same-output", "id-reassigned"])
def test_cancel_follows_the_catalog_edited_after_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, granted: bool, reassigned: bool
) -> None:
    """The entry whose output holds the run decides by its current allow.cancel, so a later grant permits the cancel and a later revocation refuses it. An id since pointed at another experiment's output decides nothing: the run keeps its launch-time permission."""
    monkeypatch.setattr(mcp_errors, "in_initial_pid_namespace", lambda: True)
    config = write_srv_config(tmp_path)
    at_launch = {"launch": True, "cancel": not granted, "from_phase": True}
    app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config, allow=at_launch))
    reg = registry.get("srv")
    run_id = "srv-edited"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
        allow_cancel=not granted,
    )
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    edited = write_srv_config(tmp_path, name="other") if reassigned else config
    write_srv_catalog(tmp_path, edited, allow={**at_launch, "cancel": granted})
    _kill_records_cancellation(monkeypatch, store, run_id)

    # After a reassignment the launch-time permission, the opposite of the edit, is in force.
    allowed = (not granted) if reassigned else granted
    if allowed:
        assert app.cancel(run_id)["state"] == "cancelled"
        return
    with pytest.raises(PermissionDeniedError) as denied:
        app.cancel(run_id)
    assert store.observe(handle).state == "running"
    denial = (
        "action 'cancel' was not permitted for experiment 'srv' when this run launched, and its "
        "catalog entry has since been removed or pointed at another output location, so the "
        "catalog cannot grant it now."
        if reassigned
        else "action 'cancel' is not permitted for experiment 'srv' by catalog policy; only the "
        "operator can enable it (allow.cancel: true)."
    )
    assert str(denied.value) == (
        f"{denial} To stop this run, the operator can check "
        f"that `ps -p {handle.pid} -o args=` shows `runner.py --run-id {run_id}`, then run "
        f"`kill -TERM {handle.pid}` from a host shell. Do not retry."
    )


@pytest.mark.parametrize(
    "dead_runner",
    [
        "cleanup-marker",
        "pending-snapshot",
        "pending-snapshot-with-recorded-failure",
        "pending-snapshot-from-earlier-boot",
    ],
)
def test_cancel_refusal_for_a_dead_runner_names_recovery_not_a_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead_runner: str
) -> None:
    """A run whose runner is gone has no group to signal, so the refusal gives its recover-run step, also while a pending result snapshot reads the run as running."""
    # A host-namespace server would name the recorded group, which may now lead another job's.
    monkeypatch.setattr(mcp_errors, "in_initial_pid_namespace", lambda: True)
    config = write_srv_config(tmp_path)
    app, registry, store = make_mcp_app(
        write_srv_catalog(
            tmp_path, config, allow={"launch": True, "cancel": False, "from_phase": True}
        )
    )
    run_id = "srv-denied-dead"
    experiment_id = registry.get("srv").id
    boot_id = earlier_boot_id() if dead_runner == "pending-snapshot-from-earlier-boot" else None
    stage_dead_run(
        store,
        run_id,
        config,
        experiment_id,
        cleanup_uncertain=dead_runner == "cleanup-marker",
        boot_id=boot_id,
    )
    if dead_runner == "pending-snapshot-with-recorded-failure":
        recorded = {
            "code": "trials_failed",
            "stage": "execution",
            "retryable": False,
            "actor": "agent",
            "remediation": "Every trial failed; fix the trainer.",
        }
        write_run_status(
            store, run_id, returncode=1, result_snapshot_state="pending", failure=recorded
        )
    elif dead_runner.startswith("pending-snapshot"):
        write_run_status(store, run_id, returncode=0, result_snapshot_state="pending")

    with pytest.raises(PermissionDeniedError, match="action 'cancel' is not permitted") as denied:
        app.cancel(run_id)

    message = str(denied.value)
    assert "kill" not in message
    assert (
        f"phasesweep mcp recover-run --state-dir STATE_DIR --run-id {run_id} --catalog CATALOG"
        in message
    )
    assert app.status(run_id=run_id)["run"]["recovery_required"] is True


def test_cancel_refusal_gives_no_pid_number_from_a_container_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server in a nested PID namespace finds the runner by run id, since its numbers name other processes on the host."""
    monkeypatch.setattr(mcp_errors, "in_initial_pid_namespace", lambda: False)
    config = write_srv_config(tmp_path)
    app, registry, store = make_mcp_app(
        write_srv_catalog(
            tmp_path,
            config,
            allow={"launch": True, "cancel": False, "from_phase": True},
        )
    )
    reg = registry.get("srv")
    handle = make_run_handle(
        run_id="srv-denied-nested",
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
    )
    store.create(handle)

    with pytest.raises(PermissionDeniedError, match="action 'cancel' is not permitted") as denied:
        app.cancel(handle.run_id)

    message = str(denied.value)
    assert f"find the PID of `runner.py --run-id {handle.run_id}`" in message
    assert str(handle.pid) not in message
    assert str(handle.pgid) not in message


def test_cancel_decataloged_run_uses_launch_time_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A removed catalog entry must not strand a live detached runner.

    Status reads still resolve the run from its snapshot and report it running,
    and ``phasesweep mcp recover-run`` refuses while the runner is alive, so a
    hard deny here would leave no supported way to stop the sweep. There is no
    current policy to intersect with, and cancelling is risk-reducing.
    """
    old_config = write_srv_config(tmp_path, name="old")
    old_snapshot = old_config.read_bytes()
    other_config = write_srv_config(tmp_path, name="other")
    app, _registry, store = make_mcp_app(
        write_mcp_catalog(tmp_path, {"other": other_config}, allow=ALLOW_SIDE_EFFECTS)
    )
    run_id = "old-running"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id="old",
        config_sha256=hashlib.sha256(old_snapshot).hexdigest(),
        allow_cancel=True,
    )
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    assert store.observe(handle).state == "running"
    assert store.cleanup_uncertain_path(run_id).is_file()
    _kill_records_cancellation(monkeypatch, store, run_id)

    result = app.cancel(run_id)

    assert result == {
        "run_id": run_id,
        "state": "cancelled",
        "cleanup_confirmed": True,
        "recovery_required": False,
    }
    assert not store.cleanup_uncertain_path(run_id).exists()


def test_cancel_names_the_catalog_entry_that_failed_to_load(tmp_path: Path) -> None:
    """Cancellation by a failed catalog ID gives the operator the catalog fix."""
    config = write_srv_config(tmp_path, name="broken")
    catalog = write_mcp_catalog(
        tmp_path, {"broken": config}, cwd={"broken": tmp_path / "missing-cwd"}
    )
    app, _registry, _store = make_mcp_app(catalog)

    result = call_mcp_tool(app, "cancel_run", {"run_id": "broken"})

    assert result.isError
    message = result.content[0].text
    assert "experiment 'broken' failed to load from the catalog" in message
    assert mcp_errors.CHECK_CATALOG_COMMAND in message


@pytest.mark.parametrize(
    ("launched_with_cancel", "declared_cancels"),
    [
        pytest.param(True, (False,), id="failed-entry-revokes"),
        pytest.param(True, (True,), id="failed-entry-grants"),
        pytest.param(True, (False, True), id="entry-loaded-before-its-duplicate-revokes"),
        pytest.param(True, (True, True), id="every-entry-of-a-duplicated-id-grants"),
        pytest.param(False, (True,), id="grant-added-after-launch-waits-for-the-entry-to-load"),
    ],
)
def test_cancel_of_an_entry_that_failed_to_load_follows_its_declared_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launched_with_cancel: bool,
    declared_cancels: tuple[bool, ...],
) -> None:
    """A failed id keeps cancellation only while every catalog entry with that id declares it, including one that loaded before its duplicate failed, so a revocation holds and a grant stays usable. A run launched without the permission is refused whatever the failed entry declares, and the refusal names the catalog check, since that entry's allow.cancel takes effect once it loads."""
    monkeypatch.setattr(mcp_errors, "in_initial_pid_namespace", lambda: True)
    config = write_srv_config(tmp_path, name="broken")
    snapshot = config.read_bytes()
    first_cancel, *duplicate_cancels = declared_cancels
    catalog = write_mcp_catalog(
        tmp_path,
        {"broken": config},
        allow={"launch": True, "cancel": first_cancel, "from_phase": True},
        # A lone entry fails on its missing cwd; a repeated id fails on its duplicate.
        cwd=None if duplicate_cancels else {"broken": tmp_path / "missing-cwd"},
    )
    for duplicate_cancel in duplicate_cancels:
        catalog.write_text(
            catalog.read_text()
            + f"  - id: broken\n    config: {config}\n    allow:\n"
            + f"      cancel: {str(duplicate_cancel).lower()}\n"
        )
    declared_cancel = all(declared_cancels)
    registry = Registry.load(catalog)
    assert [failure.experiment_id for failure in registry.failures] == ["broken"]
    store = RunStore(registry.state_dir)
    app = PhaseSweepMCP(registry, store)
    run_id = "broken-running"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id="broken",
        config_sha256=hashlib.sha256(snapshot).hexdigest(),
        allow_cancel=launched_with_cancel,
    )
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    _kill_records_cancellation(monkeypatch, store, run_id)

    if launched_with_cancel and declared_cancel:
        assert app.cancel(run_id)["state"] == "cancelled"
        return
    with pytest.raises(PermissionDeniedError) as denied:
        app.cancel(run_id)
    assert store.observe(handle).state == "running"
    denial = (
        "action 'cancel' is not permitted for experiment 'broken' by catalog policy; only the "
        "operator can enable it (allow.cancel: true)."
        if launched_with_cancel
        else "action 'cancel' was not permitted for experiment 'broken' when this run launched, "
        "and its catalog entry fails to load, so allow.cancel cannot grant it until the operator "
        f"runs {mcp_errors.CHECK_CATALOG_COMMAND} and fixes what it reports."
    )
    assert str(denied.value) == (
        f"{denial} To stop this run, the operator can check "
        f"that `ps -p {handle.pid} -o args=` shows `runner.py --run-id {run_id}`, then run "
        f"`kill -TERM {handle.pid}` from a host shell. Do not retry."
    )


@pytest.mark.parametrize("unobservable", [False, True], ids=["host", "sandbox"])
def test_terminal_cleanup_failure_precedes_the_cancellation_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unobservable: bool
) -> None:
    """Terminal storage remedies survive an older marker in both cancellation and reads."""
    config, app, _registry, store = side_effect_app(tmp_path)
    handle = stage_dead_run(
        store, "srv-terminal-failure", config, "srv", cleanup_uncertain=False, allow_cancel=True
    )
    specific = terminal_failure_payload(
        StudyStorageUnavailableError("ledger unavailable"),
        run_id=handle.run_id,
        stage="execution",
        cleanup_confirmed=False,
    )
    store.mark_cleanup_uncertain(
        handle, failure=cleanup_uncertain_payload([], run_id=handle.run_id)
    )
    write_unsafe_cleanup_status(store, handle.run_id, failure=specific)
    if unobservable:
        monkeypatch.setattr(store, "runner_view", lambda _handle: RunnerView("unobservable"))

    cancelled = call_mcp_tool(app, "cancel_run", {"run_id": handle.run_id})

    assert cancelled.isError
    assert specific["remediation"] in cancelled.content[0].text
    assert app.status(handle.run_id)["run"]["failure"] == specific


def test_concurrent_cancel_calls_converge_on_the_same_terminal_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-concurrent-cancel"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        allow_cancel=True,
    )
    store.create(handle)
    barrier = threading.Barrier(2)
    status_lock = threading.Lock()

    def fake_kill_stale_group(*args: object, **kwargs: object) -> bool:
        barrier.wait(timeout=2.0)
        with status_lock:
            if not store.status_path(run_id).exists():
                write_run_status(
                    store,
                    run_id,
                    returncode=143,
                    error_class="cancelled",
                    cleanup_confirmed=True,
                )
        return True

    monkeypatch.setattr("phasesweep.mcp.tools.kill_stale_group", fake_kill_stale_group)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: app.cancel(run_id), range(2)))

    assert results == [
        {
            "run_id": run_id,
            "state": "cancelled",
            "cleanup_confirmed": True,
            "recovery_required": False,
        },
        {
            "run_id": run_id,
            "state": "cancelled",
            "cleanup_confirmed": True,
            "recovery_required": False,
        },
    ]
    assert not store.cleanup_uncertain_path(run_id).exists()


def test_cancel_does_not_resurrect_marker_after_operator_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_srv_config(tmp_path)
    run_id = "srv-cancel-after-recovery"
    write_launched_stale_trial(config, generation_id=run_id, terminal=True)
    app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    reg = registry.get("srv")
    handle = stage_dead_run(
        store, run_id, config, reg.id, cleanup_uncertain=True, allow_cancel=True, claimed=True
    )
    write_unsafe_cleanup_status(store, run_id)
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process", lambda _identity, **_kwargs: True
    )

    read_running = threading.Event()
    recovery_done = threading.Event()
    original_observe = store.observe
    first_cancel_read = True

    def pause_cancel_observation(
        saved: RunHandle, *, view: RunnerView | None = None
    ) -> RunObservation:
        nonlocal first_cancel_read
        observation = original_observe(saved, view=view)
        if threading.current_thread() is not threading.main_thread() and first_cancel_read:
            first_cancel_read = False
            read_running.set()
            assert recovery_done.wait(timeout=10)
        return observation

    monkeypatch.setattr(store, "observe", pause_cancel_observation)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        cancelling = pool.submit(app.cancel, run_id)
        assert read_running.wait(timeout=10)
        confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)
        recovery_done.set()
        assert confirmed.exit_code == 0, confirmed.output
        result = cancelling.result(timeout=10)

    assert result["state"] == "failed"
    assert result["recovery_required"] is False
    assert not store.cleanup_uncertain_path(run_id).exists()
    assert store.observe(handle).state == "failed"


def test_a_cancel_that_leaves_recovery_names_the_operators_step(tmp_path: Path) -> None:
    """A run with confirmed cleanup and unfinished results gives a usable recovery step."""
    config, app, _registry, store = side_effect_app(tmp_path)
    run_id = "srv-needs-recovery"
    stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False, allow_cancel=True)
    write_run_status(store, run_id, returncode=143, result_snapshot_state="pending")

    status = app.status(run_id)["run"]
    results = app.winners(run_id)
    assert status["recovery_required"] is True
    assert not store.cleanup_uncertain_path(run_id).exists()
    cancelled = app.cancel(run_id)

    assert (cancelled["cleanup_confirmed"], cancelled["recovery_required"]) == (True, True)
    for failure in (status["failure"], results["failure"], cancelled["failure"]):
        assert failure["code"] == "result_snapshot_unavailable"
        assert (
            f"phasesweep mcp recover-run --state-dir STATE_DIR --run-id {run_id} --catalog CATALOG"
            in failure["remediation"]
        )
