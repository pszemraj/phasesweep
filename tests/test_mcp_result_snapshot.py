"""Terminal result snapshots: how the runner captures, finalizes, and freezes a run's results."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

import optuna
import pytest

import phasesweep.mcp.recovery as mcp_recovery
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment, Phase, Repeats
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.run import TerminalReport, run_experiment
from phasesweep.engine.state import CLEANUP_RECOVERED_TRIALS_ATTR, TRIAL_OUTCOME_ATTR
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.snapshots import RunResultSnapshot, capture_result_snapshot
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.json import JsonObject, json_object, json_path
from tests.conftest import (
    make_experiment,
    phase_study,
    trial_outcome,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)
from tests.experiments import write_experiment
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    SEEDED_RANDOM,
    assert_no_sensitive,
    make_mcp_app,
    run_claimed_runner,
    stage_dead_run,
    stage_live_run,
    write_run_status,
    write_srv_catalog,
    write_srv_config,
)
from tests.recovery_helpers import write_launched_stale_trial


def _snapshot_phases(snapshot: Mapping[str, object]) -> list[JsonObject]:
    """Return the ``status.phases`` records of a captured result snapshot."""
    phases = json_path(snapshot, "status", "phases")
    assert isinstance(phases, list)
    return [json_object(phase) for phase in phases]


@pytest.mark.integration
def test_terminal_snapshot_keeps_its_counts_after_a_later_top_up(tmp_path: Path) -> None:
    """A run's snapshot, captured as it ends, still describes that run once a later one adds trials."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    captured: dict[str, object] = {}

    def capture(report: TerminalReport) -> None:
        captured.update(capture_result_snapshot(experiment, generation_id=report.generation_id))

    run_experiment(experiment, terminal_callback=capture)
    top_up = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    run_experiment(top_up)

    for snapshot, trials in ((captured, 1), (capture_result_snapshot(top_up), 2)):
        (phase,) = _snapshot_phases(snapshot)
        assert phase["n_trials"] == trials
        assert phase["trials"] == {"COMPLETE": trials}
        assert phase["generation_trials"] == {"COMPLETE": 1}


@pytest.mark.integration
def test_terminal_snapshot_reads_partial_winners_from_failed_generation(tmp_path: Path) -> None:
    """A run that failed in its second phase still reports the first phase's winner."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        import sys

        if os.environ["PHASESWEEP_PHASE"] == "a":
            print("x=0.5")
        else:
            sys.exit(2)
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"{sys.executable} {trainer} {{overrides}}",
        phases=[
            Phase(name="a", n_trials=1, sampler=SEEDED_RANDOM, search_space={}),
            Phase(
                name="b",
                n_trials=1,
                max_consecutive_failures=1,
                sampler=SEEDED_RANDOM,
                search_space={},
                # Another input than the first phase's, whose result it would take otherwise.
                fixed_overrides={"y": 1},
            ),
        ],
    )
    captured: dict[str, object] = {}

    def capture_failed(report: TerminalReport) -> None:
        captured.update(capture_result_snapshot(experiment, generation_id=report.generation_id))

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment, terminal_callback=capture_failed)

    assert [phase["winner_present"] for phase in _snapshot_phases(captured)] == [True, False]
    winners = captured["winners"]
    assert isinstance(winners, list)
    assert [json_object(winner)["phase"] for winner in winners] == ["a"]


def test_recovery_records_what_a_finished_trials_pending_evidence_became(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trial whose trainer finished before its runner was killed moves from RUNNING to its real outcome in the run's snapshot, and no other count changes."""
    run_id = "srv-pending-result"
    config = write_srv_config(tmp_path)
    number = write_launched_stale_trial(config, cleanup_confirmed=False, generation_id=run_id)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    _app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    stage_dead_run(
        store, run_id, config, registry.get("srv").id, cleanup_uncertain=True, claimed=True
    )
    frozen = RunResultSnapshot.model_validate(
        capture_result_snapshot(experiment, generation_id=run_id)
    )
    phase = frozen.status.phases[0]
    assert phase.running_attempts is not None
    phase.running_attempts[0].recovers_as = "EVIDENCE_PENDING"
    phase.trials["FAIL"] = 4
    write_run_status(
        store,
        run_id,
        returncode=1,
        error_class="UnsafeProcessCleanupError",
        cleanup_confirmed=False,
        result_snapshot_state="complete",
        result_snapshot=frozen.model_dump(mode="json"),
    )
    study = phase_study(experiment)
    active = optuna.Trial(study, study.get_trials()[number]._trial_id)
    active.set_user_attr(TRIAL_OUTCOME_ATTR, trial_outcome(1, "success"))
    study.tell(number, 1.0)
    study.set_user_attr(CLEANUP_RECOVERED_TRIALS_ATTR, [number])
    monkeypatch.setattr(mcp_recovery, "kill_stale_group", lambda *_args, **_kwargs: True)

    mcp_recovery.recover_run(registry.state_dir, run_id, confirm=True, emit=lambda _: None)

    status = json.loads(store.status_path(run_id).read_text())
    (recovered,) = _snapshot_phases(status["result_snapshot"])
    assert recovered["trials"] == {"RUNNING": 0, "FAIL": 4, "COMPLETE": 1}
    assert recovered["generation_trials"] == {"RUNNING": 0, "COMPLETE": 1}
    assert recovered["running_attempts"] == []


def test_run_results_say_whether_the_run_wrote_its_generation(tmp_path: Path) -> None:
    """A replay's results and status both say that its winners are the earlier generation's."""
    config = write_experiment(
        tmp_path / "srv.yaml",
        experiment="srv",
        trial_command="echo x=0.5 {overrides}",
        metric={"extractor": {"type": "log_regex", "pattern": r"x=(?P<value>[0-9.eE+-]+)"}},
        storage="auto",
        workdir=str(tmp_path / "runs"),
        provenance={"revision": "rev-1"},
        phases=[
            {
                "name": "p",
                "n_trials": 2,
                "sampler": {"type": "random", "seed": 0},
                "search_space": {"x": {"type": "int", "low": 0, "high": 10}},
            }
        ],
    )
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    for run_id, wrote in (("srv-first", True), ("srv-replay", False)):
        assert run_claimed_runner(store, run_id, config) == 0
        results = app.winners(run_id)
        assert results["run_wrote_generation"] is wrote
        assert app.status(run_id)["run_wrote_generation"] is wrote
        assert results["represented_generation_id"] == "srv-first"


@pytest.mark.integration
def test_frozen_repeats_and_tie_groups_follow_a_narrowed_catalog_policy(tmp_path: Path) -> None:
    """A frozen repeat group reports its spread and members, and its tie group's params are redacted once the catalog narrows visible_params."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--epochs', type=int)
        parser.add_argument('--seed', type=int)
        args, _ = parser.parse_known_args()
        print(f'x={(0.48 if args.seed == 1 else 0.52) + (0.005 if args.epochs == 8 else 0)}')
        """,
    )
    phase = Phase(
        name="epochs",
        n_trials=4,
        gpu_policy="none",
        repeats=Repeats(key="seed", values=[1, 2]),
        sampler=Sampler(type="grid", seed=0),
        search_space={
            "epochs": CategoricalParam(type="categorical", choices=[8, 16]),
            "arch": CategoricalParam(type="categorical", choices=["SECRET_ARCH"]),
        },
    )
    config = write_experiment_config(
        tmp_path / "srv.yaml",
        make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase]),
    )
    registry = Registry.load(write_srv_catalog(tmp_path, config, visible_params="all"))
    experiment = registry.get("srv").experiment
    store = RunStore(registry.state_dir)
    run_id = "srv-repeats"
    stage_live_run(store, run_id, config, "srv", visible_params_at_launch="all")
    run_experiment(experiment, generation_id=run_id)
    write_run_status(
        store,
        run_id,
        returncode=0,
        error_class=None,
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(experiment, generation_id=run_id),
    )

    catalog = write_srv_catalog(tmp_path, config, visible_params=["epochs"])
    payload = PhaseSweepMCP(Registry.load(catalog), store).winners(run_id)

    assert payload["result_source"] == "frozen_run_snapshot"
    (result,) = payload["phases"]
    repeats = result["repeats"]
    assert (repeats["n"], repeats["min"], repeats["max"]) == (2, 0.48, 0.52)
    assert repeats["mean"] == pytest.approx(0.5)
    assert len(repeats["member_trials"]) == 2
    assert result["params_redacted"] is True
    assert result["tie_groups"][0]["params"] == {"epochs": 8, "arch": "<redacted>"}
    assert_no_sensitive(payload, ["SECRET_ARCH"])
