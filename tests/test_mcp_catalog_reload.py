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
from phasesweep.mcp.runs import RunHandle
from phasesweep.mcp.tool_names import TOOL_LAUNCH_RUN
from phasesweep.mcp.tools import PhaseSweepMCP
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


def test_launch_refuses_a_config_edited_after_its_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit between the call's reread and the spawn refuses that launch; the next call loads it."""
    config, app, _registry, store = side_effect_app(tmp_path)
    captured = patch_popen_capture(monkeypatch)
    edited = config.read_text().replace("n_trials: 1", "n_trials: 3")
    original_inventory = store.launch_inventory

    def edit_during_launch() -> tuple[list[RunHandle], set[str]]:
        config.write_text(edited)
        return original_inventory()

    monkeypatch.setattr(store, "launch_inventory", edit_during_launch)
    with pytest.raises(ConfigChangedError):
        app.launch("srv")
    assert "cmd" not in captured
    assert original_inventory()[0] == []

    handle = store.get(str(app.launch("srv")["run_id"]))
    assert handle is not None
    assert handle.config_sha256 == hashlib.sha256(edited.encode()).hexdigest()
    assert store.config_snapshot_path(handle.run_id).read_text() == edited


@pytest.mark.parametrize("damage", ["catalog_yaml", "namespace_alias"])
def test_invalid_edit_keeps_reads_and_refuses_launch_until_fixed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    """An unreadable catalog or two entries sharing a namespace concern the whole catalog: reads serve the last valid catalog, every launch refuses path-free, and the refusal logs once."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    config, app, _registry, store = side_effect_app(tmp_path)
    catalog = tmp_path / "srv.catalog.yaml"
    original_catalog = catalog.read_bytes()
    stage_live_run(store, "srv-live", config, "srv")

    if damage == "catalog_yaml":
        catalog.write_text(catalog.read_text() + "  - id: [unterminated\n")
    else:
        write_mcp_catalog(
            tmp_path,
            {"srv": config, "alias": config},
            allow=ALLOW_SIDE_EFFECTS,
            filename=catalog.name,
        )

    listed = app.list_experiments()
    # A refused launch takes its from_phase option with it; cancel still covers the live run.
    (entry,) = listed["experiments"]
    assert entry["capabilities"] == {"launch": False, "cancel": True, "from_phase": False}
    assert listed["catalog_status"]["stale"] is True
    assert listed["catalog_status"]["reload_refusal"] == "invalid"
    status = app.status(run_id="srv-live")
    assert status["run"]["state"] == "running"
    assert status["catalog_status"] == listed["catalog_status"]
    assert app.validate("srv")["capabilities"] == entry["capabilities"]
    refused = call_mcp_tool(app, TOOL_LAUNCH_RUN, {"experiment_id": "srv"})
    assert refused.isError
    assert "phasesweep mcp check" in refused.content[0].text
    assert str(tmp_path) not in refused.content[0].text
    assert len(_messages(caplog, "catalog reload refused")) == 1

    catalog.write_bytes(original_catalog)
    with pytest.raises(ExperimentBusyError):
        app.launch("srv")
    assert app.list_experiments()["catalog_status"]["stale"] is False


def test_an_entry_broken_after_startup_refuses_only_its_own_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A config saved mid-edit fails only its own entry: every tool for the other experiments works, launch included, and the failure logs once."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    failing = write_srv_config(tmp_path, name="broken")
    app, _registry, store = make_mcp_app(
        write_mcp_catalog(
            tmp_path,
            {"srv": write_srv_config(tmp_path), "broken": failing},
            allow=ALLOW_SIDE_EFFECTS,
        )
    )
    original = failing.read_bytes()
    patch_popen_capture(monkeypatch)
    failing.write_text(failing.read_text() + 'env:\n  TOKEN: "unterminated\n')

    for refused in (app.launch, app.validate):
        with pytest.raises(CatalogEntryInvalidError) as invalid:
            refused("broken")
        assert str(tmp_path) not in str(invalid.value)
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
    assert app.latest_run("srv")["catalog_status"]["remediation"] is None
    assert len(_messages(caplog, "catalog entries broken failed to load")) == 1

    failing.write_bytes(original)
    assert _listed_ids(app) == ["srv", "broken"]
    assert app.validate("broken")["capabilities"]["launch"] is True


def test_an_entry_that_failed_at_startup_keeps_its_runs_readable_and_clears_with_the_fix(
    tmp_path: Path,
) -> None:
    """The past runs of an entry whose ``cwd`` is missing still read, and creating the directory, which changes no file, is noticed on the next call."""
    failing = write_srv_config(tmp_path, name="broken")
    missing_cwd = tmp_path / "missing-cwd"
    app, registry, store = make_mcp_app(
        write_mcp_catalog(
            tmp_path,
            {"srv": write_srv_config(tmp_path), "broken": failing},
            cwd={"broken": missing_cwd},
        )
    )
    assert [failure.experiment_id for failure in registry.failures] == ["broken"]
    with pytest.raises(CatalogEntryInvalidError):
        app.validate("broken")
    with pytest.raises(UnknownExperimentError) as unknown:
        app.validate("nope")
    assert type(unknown.value) is UnknownExperimentError
    stage_dead_run(store, "broken-done", failing, "broken", cleanup_uncertain=False)
    write_run_status(store, "broken-done", returncode=1, result_snapshot_state="failed")
    assert app.latest_run("broken")["run"]["run_id"] == "broken-done"
    assert app.status(run_id="broken-done")["run"]["state"] == "failed"

    missing_cwd.mkdir()

    assert _listed_ids(app) == ["srv", "broken"]
    assert app.validate("broken")["experiment_id"] == "broken"


def test_changed_state_dir_refuses_launch_and_keeps_the_original_store(tmp_path: Path) -> None:
    """A catalog naming another state_dir is not adopted, created or partly applied."""
    config, app, _registry, store = side_effect_app(tmp_path)
    stage_live_run(store, "srv-live", config, "srv")
    catalog = tmp_path / "srv.catalog.yaml"
    moved = tmp_path / "moved-state"
    catalog.write_text(
        catalog.read_text().replace(f"state_dir: {tmp_path}/state", f"state_dir: {moved}")
        + f"  - id: other\n    config: {write_srv_config(tmp_path, name='other')}\n"
    )

    with pytest.raises(CatalogReloadRefusedError, match="state_dir"):
        app.launch("srv")

    assert not moved.exists()
    assert _listed_ids(app) == ["srv"]
    assert app.latest_run("srv")["run"]["run_id"] == "srv-live"


def test_granting_launch_takes_effect_on_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only entry refuses a launch, and flipping allow.launch to true needs no restart."""
    config = write_srv_config(tmp_path)
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    with pytest.raises(PermissionDeniedError):
        app.launch("srv")

    write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    patch_popen_capture(monkeypatch)
    handle = store.get(str(app.launch("srv")["run_id"]))

    assert handle is not None
    assert handle.allow_cancel is True
