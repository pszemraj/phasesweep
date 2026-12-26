"""Elapsed time and the await_run wait loop."""

from __future__ import annotations

import asyncio
from pathlib import Path

import optuna
import pytest

from phasesweep.engine.paths import (
    _generation_summary_path,
    _generation_winner_path,
    _last_successful_generation_path,
)
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.snapshots import capture_result_snapshot
from phasesweep.mcp.tools import (
    AWAIT_MAX_TIMEOUT_SECONDS,
    AWAIT_MIN_TIMEOUT_SECONDS,
    AWAIT_RECHECK_SECONDS,
    _run_elapsed_seconds,
)
from tests.conftest import new_phase_study, write_experiment_config
from tests.ledger_fixtures import golden_publication
from tests.mcp_helpers import (
    make_dead_run_handle,
    make_mcp_app,
    mcp_experiment_config_text,
    stage_live_run,
    write_run_status,
    write_srv_catalog,
)


def test_an_ended_runs_elapsed_time_stops_at_its_recorded_end(tmp_path: Path) -> None:
    """A run that recorded its end reports the time it took, and one that never did reports none."""
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="r1", started_at="2026-07-16T00:00:00+00:00")
    assert _run_elapsed_seconds(handle, "failed", store.recorded_terminal_status(handle)) is None
    write_run_status(store, "r1", returncode=0, ended_at="2026-07-16T00:02:05+00:00")
    assert _run_elapsed_seconds(handle, "succeeded", store.recorded_terminal_status(handle)) == 125


@pytest.mark.parametrize("event", ["winner", "failed-trial", "failed-run"])
def test_await_run_returns_when_phase_gains_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    """Await returns at once for a phase's winner or the run's end, and at its timeout for trial progress."""
    config = tmp_path / "srv.yaml"
    run_id = "r1"
    if event == "winner":
        measured, run_id = golden_publication(tmp_path)
        write_experiment_config(config, measured)
        # Start after the trial finished, just before the winner is written and published.
        _last_successful_generation_path(measured).unlink()
        _generation_summary_path(measured, run_id).unlink()
        winner = _generation_winner_path(measured, run_id, measured.phases[0].name)
        saved = winner.read_bytes()
        winner.unlink()
    else:
        config.write_text(mcp_experiment_config_text(tmp_path))
    app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    stage_live_run(store, run_id, config, "srv")
    experiment = registry.get("srv").experiment
    clock = {"now": 0.0}

    async def sleep_then_update(seconds: float) -> None:
        clock["now"] += seconds
        if event == "winner":
            winner.write_bytes(saved)
        elif event == "failed-trial":
            study = new_phase_study(experiment, experiment.phases[0].name)
            study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
        else:
            write_run_status(
                store,
                run_id,
                returncode=1,
                error_class="RuntimeError",
                cleanup_confirmed=True,
                result_snapshot=capture_result_snapshot(experiment),
            )

    monkeypatch.setattr("phasesweep.mcp.tools.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr("phasesweep.mcp.tools.asyncio.sleep", sleep_then_update)

    timeout = AWAIT_MIN_TIMEOUT_SECONDS if event == "failed-trial" else AWAIT_MAX_TIMEOUT_SECONDS
    result = asyncio.run(app.await_run(run_id, timeout_seconds=timeout))
    assert result["changed"] is True
    if event == "failed-trial":
        assert result["reason"] == "timeout"
        assert result["phases"][0]["trials"]["FAIL"] == 1
        return
    assert clock["now"] == pytest.approx(AWAIT_RECHECK_SECONDS)
    if event == "failed-run":
        assert (result["reason"], result["run"]["state"]) == ("terminal", "failed")
    else:
        assert (result["reason"], result["run"]["state"]) == ("phase_completed", "running")
        assert result["phases"][0]["winner_present"] is True
