"""MCP server cancel behavior. Logic that does not need a real detached runner."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import phasesweep.mcp.errors as mcp_errors
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.engine.locking import sweep_marker
from phasesweep.mcp.errors import (
    McpToolError,
    PermissionDeniedError,
)
from phasesweep.mcp.failures import cleanup_uncertain_payload, terminal_failure_payload
from phasesweep.mcp.runs import RunStore
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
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


@pytest.mark.parametrize(
    ("granted", "reassigned"),
    [(True, False), (False, False), (True, True)],
    ids=["later-grant", "later-revocation", "grant-to-another-experiment"],
)
def test_cancel_follows_the_catalog_edited_after_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, granted: bool, reassigned: bool
) -> None:
    """The entry whose output holds the run decides by its current allow.cancel; an id since pointed at another experiment's output leaves the run its launch-time permission."""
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
    edited = write_srv_config(tmp_path, name="other") if reassigned else config
    write_srv_catalog(tmp_path, edited, allow={**at_launch, "cancel": granted})
    _kill_records_cancellation(monkeypatch, store, run_id)

    if granted and not reassigned:
        assert app.cancel(run_id)["state"] == "cancelled"
        return
    with pytest.raises(PermissionDeniedError):
        app.cancel(run_id)
    assert store.observe(handle).state == "running"


def test_cancel_decataloged_run_uses_launch_time_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run whose catalog entry was removed can still be stopped, since recover-run refuses while its runner lives."""
    snapshot = write_srv_config(tmp_path, name="old").read_bytes()
    other_config = write_srv_config(tmp_path, name="other")
    app, _registry, store = make_mcp_app(
        write_mcp_catalog(tmp_path, {"other": other_config}, allow=ALLOW_SIDE_EFFECTS)
    )
    run_id = "old-running"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id="old",
        config_sha256=hashlib.sha256(snapshot).hexdigest(),
        allow_cancel=True,
    )
    store.create(handle)
    store.mark_cleanup_uncertain(handle)
    _kill_records_cancellation(monkeypatch, store, run_id)

    assert app.cancel(run_id) == {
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
    assert mcp_errors.CHECK_CATALOG_COMMAND in result.content[0].text


@pytest.mark.parametrize(
    "declared_cancels",
    [
        pytest.param((False,), id="failed-entry-revokes"),
        pytest.param((True,), id="failed-entry-grants"),
        pytest.param((False, True), id="one-of-two-duplicates-revokes"),
    ],
)
def test_cancel_of_an_entry_that_failed_to_load_follows_its_declared_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared_cancels: tuple[bool, ...]
) -> None:
    """A failed id keeps cancellation only while every catalog entry with that id declares it."""
    config = write_srv_config(tmp_path, name="broken")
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
    app, registry, store = make_mcp_app(catalog)
    assert [failure.experiment_id for failure in registry.failures] == ["broken"]
    run_id = "broken-running"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id="broken",
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        allow_cancel=True,
    )
    store.create(handle)
    _kill_records_cancellation(monkeypatch, store, run_id)

    if all(declared_cancels):
        assert app.cancel(run_id)["state"] == "cancelled"
        return
    with pytest.raises(PermissionDeniedError):
        app.cancel(run_id)
    assert store.observe(handle).state == "running"


def test_terminal_cleanup_failure_precedes_the_cancellation_marker(tmp_path: Path) -> None:
    """The failure the runner recorded outranks the generic one of an older cleanup marker, in cancellation and reads."""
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
    store.mark_cleanup_uncertain(handle, failure=cleanup_uncertain_payload(handle.run_id))
    write_unsafe_cleanup_status(store, handle.run_id, failure=specific)

    cancelled = call_mcp_tool(app, "cancel_run", {"run_id": handle.run_id})

    assert cancelled.isError
    assert specific["remediation"] in cancelled.content[0].text
    assert app.status(handle.run_id)["run"]["failure"] == specific


def test_cancel_requires_a_live_runner_to_exit_before_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery refuses a live runner, so a failed cancellation identifies it first."""
    config, app, registry, store = side_effect_app(tmp_path)
    handle = make_run_handle(
        run_id="srv-still-live",
        experiment_id="srv",
        config_sha256=registry.get("srv").config_sha256,
        config_path=str(config),
        allow_cancel=True,
    )
    store.create(handle)
    monkeypatch.setattr("phasesweep.mcp.tools.kill_stale_group", lambda *args, **kwargs: False)

    cancelled = call_mcp_tool(app, "cancel_run", {"run_id": handle.run_id})

    assert cancelled.isError
    message = cancelled.content[0].text
    assert f"runner PID {handle.pid}" in message
    assert message.index("after it exits") < message.index("recover-run")


def test_cancel_of_a_dead_runner_names_recovery_while_its_sweep_lock_is_held(
    tmp_path: Path,
) -> None:
    """A detached trainer still holding this run's marker needs operator recovery to stop."""
    config, app, registry, store = side_effect_app(tmp_path)
    handle = stage_dead_run(
        store, "srv-killed", config, "srv", cleanup_uncertain=False, allow_cancel=True
    )
    experiment = registry.get("srv").experiment
    with sweep_marker(experiment, generation_id=handle.run_id):
        with pytest.raises(McpToolError) as error:
            app.cancel(handle.run_id)
        assert mcp_errors.recover_run_step(handle.run_id) in str(error.value)
        assert "--confirm" in str(error.value)
        assert not store.cleanup_uncertain(handle)

    with sweep_marker(experiment, generation_id="srv-newer"):
        assert app.cancel(handle.run_id) == {
            "run_id": handle.run_id,
            "state": "failed",
            "cleanup_confirmed": None,
            "recovery_required": False,
        }


def test_a_cancel_that_leaves_recovery_names_the_operators_step(tmp_path: Path) -> None:
    """A run with confirmed cleanup and unfinished results gives a usable recovery step."""
    config, app, _registry, store = side_effect_app(tmp_path)
    run_id = "srv-needs-recovery"
    stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False, allow_cancel=True)
    write_run_status(store, run_id, returncode=143, result_snapshot_state="pending")

    status = app.status(run_id)["run"]
    assert status["recovery_required"] is True
    cancelled = app.cancel(run_id)

    assert (cancelled["cleanup_confirmed"], cancelled["recovery_required"]) == (True, True)
    for failure in (status["failure"], app.winners(run_id)["failure"], cancelled["failure"]):
        assert failure["code"] == "result_snapshot_unavailable"
        assert f"mcp recover-run --state-dir STATE_DIR --run-id {run_id}" in failure["remediation"]
