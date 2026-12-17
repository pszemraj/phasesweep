"""A running MCP server rereads an edited catalog and its configs before each call."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pytest

from phasesweep.mcp.errors import (
    CatalogEntryInvalidError,
    CatalogReloadRefusedError,
    ConfigChangedError,
    ExperimentBusyError,
    PermissionDeniedError,
    UnknownExperimentError,
)
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunHandle, RunStore
from phasesweep.mcp.tool_names import TOOL_LAUNCH_RUN
from phasesweep.mcp.tools import PhaseSweepMCP, _CatalogReloadRefusal
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
    make_mcp_app,
    patch_popen_capture,
    side_effect_app,
    stage_dead_run,
    stage_live_run,
    write_mcp_catalog,
    write_run_status,
    write_srv_catalog,
    write_srv_config,
)

LOGGER = "phasesweep.mcp.server"


def _listed_ids(app: PhaseSweepMCP) -> list[str]:
    return [entry["id"] for entry in app.list_experiments()["experiments"]]


def _messages(caplog: pytest.LogCaptureFixture, needle: str) -> list[str]:
    return [record.getMessage() for record in caplog.records if needle in record.getMessage()]


@pytest.mark.parametrize("repoint", [False, True])
def test_launch_refuses_a_config_edited_after_its_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repoint: bool
) -> None:
    """An edit between the call's reread and the spawn refuses that launch; the next call loads it."""
    config, app, registry, store = side_effect_app(tmp_path)
    startup_sha256 = registry.get("srv").config_sha256
    captured = patch_popen_capture(monkeypatch)
    edited = config.read_text().replace("n_trials: 1", "n_trials: 3")
    original_inventory = store.launch_inventory

    def edit_during_launch() -> tuple[list[RunHandle], set[str]]:
        if repoint:
            target = config.rename(tmp_path / "copy.yaml")
            config.symlink_to(target)
            return original_inventory()
        config.write_text(edited)
        return original_inventory()

    monkeypatch.setattr(store, "launch_inventory", edit_during_launch)
    with pytest.raises(ConfigChangedError, match="changed on disk during this call; retry once"):
        app.launch("srv")
    assert "cmd" not in captured
    assert original_inventory()[0] == []

    monkeypatch.setattr(store, "launch_inventory", original_inventory)
    if repoint:
        config.write_text(edited)
    assert app.validate("srv")["phases"][0]["n_trials"] == 3
    handle = store.get(str(app.launch("srv")["run_id"]))
    assert handle is not None
    assert handle.config_sha256 == hashlib.sha256(edited.encode()).hexdigest() != startup_sha256
    assert store.config_snapshot_path(handle.run_id).read_bytes() == config.read_bytes()
    cmd = captured["cmd"]
    assert cmd[cmd.index("--run-id") + 1] == handle.run_id


def _break_catalog(tmp_path: Path, catalog: Path, config: Path, damage: str) -> None:
    """Apply one operator edit that fails the catalog as a whole."""
    if damage == "catalog_yaml":
        catalog.write_text(catalog.read_text() + "  - id: [unterminated\n")
    else:
        write_mcp_catalog(
            tmp_path,
            {"srv": config, "alias": config},
            allow=ALLOW_SIDE_EFFECTS,
            filename=catalog.name,
        )


#: How the refusal of each catalog-wide edit begins: it names the entries that fail to load.
_REFUSED = ", so launches and inspection of a changed config are refused"
REFUSALS = {
    "catalog_yaml": f"the catalog file does not validate{_REFUSED}",
    "namespace_alias": (
        "catalog entry 'alias' failed to load and two catalog entries share one experiment's "
        f"output or study{_REFUSED}"
    ),
}


@pytest.mark.parametrize("damage", REFUSALS)
def test_invalid_edit_keeps_reads_and_refuses_launch_until_fixed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    """An unreadable catalog or two entries sharing a namespace concern the whole catalog: reads serve the last valid catalog, every launch refuses path-free naming the failed entries, and the refusal logs once."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    config, app, _registry, store = side_effect_app(tmp_path)
    catalog = tmp_path / "srv.catalog.yaml"
    original_catalog, original_config = catalog.read_bytes(), config.read_bytes()
    stage_live_run(store, "srv-live", config, "srv")

    _break_catalog(tmp_path, catalog, config, damage)

    assert _listed_ids(app) == ["srv"]
    listed = app.list_experiments()
    # A refused launch takes its from_phase option with it; cancel still covers the live run.
    assert listed["experiments"][0]["capabilities"] == {
        "launch": False,
        "cancel": True,
        "from_phase": False,
    }
    catalog_status = listed["catalog_status"]
    assert catalog_status["stale"] is True
    assert catalog_status["reload_refusal"] == "invalid"
    assert catalog_status["remediation"].startswith(REFUSALS[damage])
    assert "`phasesweep mcp check --catalog CATALOG`" in catalog_status["remediation"]
    latest = app.latest_run("srv")
    assert latest["run"] is not None and latest["run"]["run_id"] == "srv-live"
    assert latest["catalog_status"] == catalog_status
    status = app.status(run_id="srv-live")
    assert status["run"]["state"] == "running"
    assert status["catalog_status"] == catalog_status
    inspected = call_mcp_tool(app, "inspect_experiment", {"experiment_id": "srv"})
    assert not inspected.isError
    assert inspected.structuredContent["experiment_id"] == "srv"
    assert inspected.structuredContent["capabilities"] == {
        "launch": False,
        "cancel": True,
        "from_phase": False,
    }
    with pytest.raises(CatalogReloadRefusedError, match=REFUSALS[damage]) as excinfo:
        app.launch("srv")
    refused = call_mcp_tool(app, TOOL_LAUNCH_RUN, {"experiment_id": "srv"})
    assert refused.isError
    refusal_text = " ".join(getattr(item, "text", "") for item in refused.content)
    assert str(excinfo.value) in refusal_text
    assert "phasesweep mcp check" in refusal_text
    for message in (str(excinfo.value), refusal_text):
        assert str(tmp_path) not in message
    warnings = _messages(caplog, "catalog reload refused")
    assert len(warnings) == 1
    assert str(catalog) in warnings[0]

    catalog.write_bytes(original_catalog)
    config.write_bytes(original_config)
    with pytest.raises(ExperimentBusyError):
        app.launch("srv")
    assert app.list_experiments()["catalog_status"]["stale"] is False
    assert app.list_experiments()["experiments"][0]["capabilities"]["launch"] is True
    assert len(_messages(caplog, "again matches the loaded catalog")) == 1


def _assert_only_broken_is_refused(app: PhaseSweepMCP, store: RunStore, tmp_path: Path) -> None:
    """Check that the failed ``broken`` entry refuses its own tools and ``srv`` works as if it were absent.

    :param PhaseSweepMCP app: Server whose catalog lists a healthy ``srv`` and a failed ``broken``.
    :param RunStore store: The server's run store.
    :param Path tmp_path: Directory no refusal may name.
    """
    with pytest.raises(CatalogEntryInvalidError, match="failed to load") as invalid:
        app.launch("broken")
    launched = store.get(str(app.launch("srv")["run_id"]))
    assert launched is not None and launched.experiment_id == "srv"
    listed = app.list_experiments()
    assert _listed_ids(app) == ["srv"]
    assert listed["experiments"][0]["capabilities"] == ALLOW_SIDE_EFFECTS
    assert listed["catalog_status"] == {
        "stale": False,
        "reload_refusal": None,
        "remediation": str(invalid.value),
    }
    healthy_status = {"stale": False, "reload_refusal": None, "remediation": None}
    inspected = app.validate("srv")
    assert inspected["capabilities"] == ALLOW_SIDE_EFFECTS
    assert inspected["catalog_status"] == healthy_status
    assert app.latest_run("srv")["catalog_status"] == healthy_status
    assert app.latest_run("broken")["catalog_status"] == listed["catalog_status"]
    with pytest.raises(CatalogEntryInvalidError):
        app.validate("broken")
    assert call_mcp_tool(app, "inspect_experiment", {"experiment_id": "broken"}).isError
    assert str(tmp_path) not in str(invalid.value)


@pytest.mark.parametrize("damage", ["yaml_syntax", "invalid_config", "missing_config"])
def test_an_entry_broken_after_startup_refuses_only_its_own_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    """A config saved mid-edit, invalid or deleted fails only its own entry: every tool for the other experiments works, launch included, and the failure logs once."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    healthy = write_srv_config(tmp_path)
    failing = write_srv_config(tmp_path, name="broken")
    catalog = write_mcp_catalog(
        tmp_path,
        {"srv": healthy, "broken": failing},
        allow=ALLOW_SIDE_EFFECTS,
        filename="srv.catalog.yaml",
    )
    app, _registry, store = make_mcp_app(catalog)
    original = failing.read_bytes()
    patch_popen_capture(monkeypatch)
    if damage == "yaml_syntax":
        failing.write_text(failing.read_text() + 'env:\n  TOKEN: "unterminated\n')
    elif damage == "invalid_config":
        failing.write_text(failing.read_text() + "unknown_top_level_key: 1\n")
    else:
        failing.unlink()

    _assert_only_broken_is_refused(app, store, tmp_path)
    assert len(_messages(caplog, "catalog entries broken failed to load")) == 1
    assert _messages(caplog, "catalog reload refused") == []

    failing.write_bytes(original)
    assert _listed_ids(app) == ["srv", "broken"]
    assert app.list_experiments()["catalog_status"]["remediation"] is None
    assert app.validate("broken")["capabilities"]["launch"] is True


def test_startup_with_a_failed_entry_serves_the_rest_and_refuses_only_its_own_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One entry failing at startup refuses only its own tools, launch included, and clears with the fix."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    healthy = write_srv_config(tmp_path)
    failing = write_srv_config(tmp_path, name="broken")
    missing_cwd = tmp_path / "missing-cwd"
    catalog = write_mcp_catalog(
        tmp_path,
        {"srv": healthy, "broken": failing},
        allow=ALLOW_SIDE_EFFECTS,
        cwd={"broken": missing_cwd},
        filename="srv.catalog.yaml",
    )
    registry = Registry.load(catalog)
    store = RunStore(registry.state_dir)
    app = PhaseSweepMCP(registry, store)
    assert [failure.experiment_id for failure in registry.failures] == ["broken"]
    patch_popen_capture(monkeypatch)

    _assert_only_broken_is_refused(app, store, tmp_path)
    with pytest.raises(UnknownExperimentError) as unknown:
        app.validate("nope")
    assert type(unknown.value) is UnknownExperimentError
    # The server logged the failure it started with, so an unchanged reread logs nothing.
    assert _messages(caplog, "failed to load") == []
    assert _messages(caplog, "catalog reload refused") == []

    stage_dead_run(store, "srv-done", healthy, "srv", cleanup_uncertain=False)
    stage_dead_run(store, "broken-done", failing, "broken", cleanup_uncertain=False)
    for run_id in ("srv-done", "broken-done"):
        write_run_status(
            store,
            run_id,
            returncode=1,
            error_class="RuntimeError",
            result_snapshot_state="failed",
        )
    assert app.latest_run("broken")["run"]["run_id"] == "broken-done"
    assert app.status(run_id="srv-done")["run"]["state"] == "failed"
    assert app.status(run_id="broken-done")["run"]["state"] == "failed"

    # Creating the directory changes no file the registry hashes; the next call still notices.
    missing_cwd.mkdir()
    assert app.list_experiments()["catalog_status"]["remediation"] is None
    assert _listed_ids(app) == ["srv", "broken"]
    assert app.validate("broken")["experiment_id"] == "broken"
    assert len(_messages(caplog, "reloaded catalog")) == 1


@pytest.mark.parametrize(
    "tool", ["list_experiments", "inspect_experiment", "get_latest_run", "status", "results"]
)
def test_catalog_status_reports_the_refusal_its_own_reread_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """A refusal another call records after this call's reread never reaches this call's response."""
    config, app, _registry, store = side_effect_app(tmp_path)
    stage_dead_run(store, "srv-done", config, "srv", cleanup_uncertain=False)
    write_run_status(
        store, "srv-done", returncode=1, error_class="RuntimeError", result_snapshot_state="failed"
    )
    refresh = app._refresh_registry

    def refresh_then_other_call_refuses() -> tuple[Registry, _CatalogReloadRefusal | None]:
        result = refresh()
        app._reload_refusal = _CatalogReloadRefusal("invalid", "another call's refusal", ())
        return result

    monkeypatch.setattr(app, "_refresh_registry", refresh_then_other_call_refuses)
    calls = {
        "list_experiments": app.list_experiments,
        "inspect_experiment": lambda: app.validate("srv"),
        "get_latest_run": lambda: app.latest_run("srv"),
        "status": lambda: app.status("srv-done"),
        "results": lambda: app.winners("srv-done"),
    }

    response = calls[tool]()

    assert response["catalog_status"]["stale"] is False
    if tool == "list_experiments":
        assert response["experiments"][0]["capabilities"]["launch"] is True


def test_changed_state_dir_refuses_launch_and_keeps_the_original_store(tmp_path: Path) -> None:
    """A catalog naming another state_dir is not adopted, created or partly applied."""
    config, app, registry, store = side_effect_app(tmp_path)
    stage_live_run(store, "srv-live", config, "srv")
    catalog = tmp_path / "srv.catalog.yaml"
    moved = tmp_path / "moved-state"
    catalog.write_text(
        catalog.read_text().replace(f"state_dir: {tmp_path}/state", f"state_dir: {moved}")
        + f"  - id: other\n    config: {write_srv_config(tmp_path, name='other')}\n"
    )

    with pytest.raises(CatalogReloadRefusedError, match="restarts it") as excinfo:
        app.launch("srv")

    assert str(tmp_path) not in str(excinfo.value)
    assert not moved.exists()
    assert _listed_ids(app) == ["srv"]
    assert app.list_experiments()["experiments"][0]["capabilities"]["launch"] is False
    latest = app.latest_run("srv")
    assert latest["run"] is not None and latest["run"]["run_id"] == "srv-live"
    assert registry.state_dir == tmp_path / "state"


def test_granting_launch_takes_effect_on_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flipping allow.launch to true needs no restart."""
    config = write_srv_config(tmp_path)
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    with pytest.raises(PermissionDeniedError, match=r"\(allow\.launch: true\)"):
        app.launch("srv")

    write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    patch_popen_capture(monkeypatch)
    handle = store.get(str(app.launch("srv")["run_id"]))

    assert handle is not None
    assert handle.allow_cancel is True
