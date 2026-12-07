"""Status progress, elapsed time, and the await_run wait loop."""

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
from phasesweep.engine.state import Winner, WinnerSource
from phasesweep.mcp.runs import RunState, RunStore
from phasesweep.mcp.snapshots import capture_result_snapshot
from phasesweep.mcp.tools import (
    AWAIT_MAX_TIMEOUT_SECONDS,
    AWAIT_MIN_TIMEOUT_SECONDS,
    AWAIT_RECHECK_SECONDS,
    _run_elapsed_seconds,
)
from tests.conftest import (
    new_phase_study,
    phase_study,
    single_trial_confound,
    write_experiment_config,
)
from tests.ledger_fixtures import golden_publication
from tests.mcp_helpers import (
    make_dead_run_handle,
    make_mcp_app,
    mcp_experiment_config_text,
    stage_live_run,
    write_run_status,
    write_srv_catalog,
)


def _complete_trials(experiment, *, n: int) -> None:
    study = new_phase_study(experiment, experiment.phases[0].name)
    for i in range(n):
        study.tell(study.ask(), float(i))


@pytest.mark.parametrize(
    ("status_fields", "state", "expected"),
    [
        pytest.param(
            {"ended_at": "2026-07-16T00:02:05+00:00"}, "succeeded", 125, id="runner-stamp"
        ),
        pytest.param({}, "succeeded", None, id="missing-ended-at"),
        pytest.param(None, "failed", None, id="missing-status"),
    ],
)
def test_elapsed_seconds_terminal(
    tmp_path: Path, status_fields: dict[str, str] | None, state: RunState, expected: int | None
) -> None:
    store = RunStore(tmp_path / "state")
    handle = make_dead_run_handle(run_id="r1", started_at="2026-07-16T00:00:00+00:00")
    if status_fields is not None:
        write_run_status(store, "r1", returncode=0, error_class=None, **status_fields)
    terminal = store.recorded_terminal_status(handle)
    assert _run_elapsed_seconds(handle, state, terminal) == expected


def test_run_scoped_status_reports_zero_progress_before_generation(tmp_path: Path) -> None:
    app, registry, _store = _app_with_run(tmp_path)
    phase_target = registry.get("srv").experiment.phases[0].n_trials

    phase = app.status(run_id="r1")["phases"][0]

    assert phase["trials"] == {
        "WAITING": 0,
        "RUNNING": 0,
        "COMPLETE": 0,
        "INFEASIBLE": 0,
        "FAIL": 0,
        "INTERRUPTED": 0,
    }
    assert phase["finished_trials_total"] == 0
    assert phase["finished_trials_before_run"] == 0
    assert phase["attempts_this_run"] == 0
    assert phase["finished_trials_this_run"] == 0
    assert phase["target_already_satisfied"] is False
    assert phase["remaining_trials"] == phase_target


def test_terminal_run_reads_do_not_drift_with_shared_study_state(tmp_path: Path) -> None:
    app, registry, store = _app_with_run(tmp_path)
    experiment = registry.get("srv").experiment
    _complete_trials(experiment, n=2)
    study = phase_study(experiment, experiment.phases[0].name)
    study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
    winner = Winner(
        trial_number=1,
        metric=0.25,
        params={"lr": 0.00025},
        effective_overrides={"lr": 0.00025},
        generation_id="prior-generation",
        attempt_id="attempt-1",
        source=WinnerSource(
            kind="phase_trial",
            phase="p",
            trial_number=1,
            generation_id="prior-generation",
            attempt_id="attempt-1",
        ),
        confound=single_trial_confound(1),
    )
    write_run_status(
        store,
        "r1",
        returncode=0,
        error_class=None,
        cleanup_confirmed=True,
        result_snapshot=capture_result_snapshot(experiment, engine_winners={"p": winner}),
    )
    study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)

    run_status = app.status(run_id="r1")
    assert run_status["phases"][0]["trials"] == {
        "WAITING": 0,
        "RUNNING": 0,
        "COMPLETE": 2,
        "INFEASIBLE": 0,
        "FAIL": 1,
        "INTERRUPTED": 0,
    }
    assert run_status["phases"][0]["finished_trials_total"] == 3
    assert run_status["phases"][0]["finished_trials_before_run"] == 3
    assert run_status["phases"][0]["attempts_this_run"] == 0
    assert run_status["phases"][0]["finished_trials_this_run"] == 0
    assert run_status["phases"][0]["target_already_satisfied"] is True
    assert run_status["phases"][0]["remaining_trials"] == 0
    assert run_status["result_source"] == "frozen_run_snapshot"
    assert app.winners(run_id="r1")["phases"][0]["metric"] == 0.25


def _app_with_run(tmp_path: Path, run_id: str = "r1", *, config: Path | None = None):
    """App plus a fabricated live run resolvable by run_id (snapshot + handle)."""
    if config is None:
        config = tmp_path / "srv.yaml"
        config.write_text(mcp_experiment_config_text(tmp_path))
    app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    stage_live_run(store, run_id, config, "srv")
    return app, registry, store


@pytest.mark.parametrize("event", ["winner", "failed-trial", "failed-run"])
def test_await_run_returns_when_phase_gains_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    """Await reports winner, terminal failure, and failed-trial progress during one wait."""
    config = None
    run_id = "r1"
    if event == "winner":
        measured, run_id = golden_publication(tmp_path)
        config = write_experiment_config(tmp_path / "srv.yaml", measured)
        # Start after the trial finished, just before the winner is written and published.
        _last_successful_generation_path(measured).unlink()
        _generation_summary_path(measured, run_id).unlink()
        winner = _generation_winner_path(measured, run_id, measured.phases[0].name)
        saved = winner.read_bytes()
        winner.unlink()
    app, registry, store = _app_with_run(tmp_path, run_id, config=config)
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
    elif event == "failed-run":
        assert result["reason"] == "terminal"
        assert result["run"]["state"] == "failed"
    else:
        assert result["reason"] == "phase_completed"
        assert result["run"]["state"] == "running"
        assert result["phases"][0]["winner_present"] is True
    if event != "failed-trial":
        assert clock["now"] == pytest.approx(AWAIT_RECHECK_SECONDS)


def test_await_run_is_cancellable_during_recheck_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _registry, _store = _app_with_run(tmp_path)

    async def exercise() -> None:
        entered_sleep = asyncio.Event()

        async def wait_forever(_seconds: float) -> None:
            entered_sleep.set()
            await asyncio.Event().wait()

        monkeypatch.setattr("phasesweep.mcp.tools.asyncio.sleep", wait_forever)
        task = asyncio.create_task(app.await_run("r1"))
        await entered_sleep.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
