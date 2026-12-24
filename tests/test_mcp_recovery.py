"""MCP server recover-run and cleanup-uncertainty behavior. Logic that does not need a real detached runner."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shlex
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import optuna
import pytest

from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.attempts import _register_active_attempt
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import _attempt_dir, _generation_dir, _trial_dir_for
from phasesweep.engine.state import CLEANUP_RECOVERED_TRIALS_ATTR
from phasesweep.mcp.errors import ExperimentBusyError
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from tests.conftest import phase_study, study_name
from tests.experiments import write_experiment
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    claim_run_generation,
    earlier_boot_id,
    live_runs,
    make_dead_run_handle,
    make_mcp_app,
    make_run_handle,
    patch_popen_capture,
    record_runner_cleanup,
    side_effect_app,
    stage_dead_run,
    write_srv_catalog,
    write_srv_config,
    write_unsafe_cleanup_status,
)
from tests.recovery_helpers import recover_run_cli, write_launched_stale_trial


def _load_first_phase_study(config: Path) -> optuna.Study:
    exp = load_experiment(config)
    assert isinstance(exp, Experiment)
    return phase_study(exp, exp.phases[0].name)


def _load_phase_trial(config: Path, trial_number: int) -> optuna.trial.FrozenTrial:
    study = _load_first_phase_study(config)
    return next(trial for trial in study.get_trials(deepcopy=False) if trial.number == trial_number)


def test_recover_run_leaves_a_live_runner_alone(tmp_path: Path) -> None:
    """A live runner's run is refused with no step, so nothing suggests stopping a healthy run."""
    state_dir = tmp_path / "mcp-state"
    store = RunStore(state_dir)
    handle = make_run_handle(run_id="wrap-recover")
    store.create(handle)
    store.mark_cleanup_uncertain(handle)

    with pytest.raises(RunRecoveryError, match="is still running") as refused:
        recover_run(state_dir, handle.run_id, confirm=True, emit=lambda _message: None)

    assert refused.value.remediation is None
    assert store.cleanup_uncertain_path(handle.run_id).is_file()


def test_operator_recovery_clears_an_abandoned_launch_once_its_lease_is_free(
    tmp_path: Path,
) -> None:
    """A launch that may still be starting is refused; once its server is gone, recovery removes its record and keeps its log."""
    config, app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-abandoned-preparation"
    pending = make_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
        launch_state="launching",
    )
    log_path = store.log_path(run_id)
    preparation = store.prepare_launch(pending, config.read_bytes())
    log_bytes = b"runner failed before persisting its process identity\n"
    log_path.write_bytes(log_bytes)

    assert recover_run_cli(registry.state_dir, run_id, confirm=True).exit_code != 0
    with pytest.raises(ExperimentBusyError):
        app.launch("srv")
    assert store.get(run_id) == pending

    preparation.close()
    preview = recover_run_cli(registry.state_dir, run_id)
    assert preview.exit_code == 0, preview.output
    assert store.get(run_id) == pending

    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)
    assert confirmed.exit_code == 0, confirmed.output
    assert store.launch_inventory() == ([], set())
    assert log_path.with_suffix(".log.recovered").read_bytes() == log_bytes


def test_a_recovery_preview_waits_for_another_process_as_its_confirmation_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While another sweep holds the experiment, the trials on record are its own, so preview and confirmation both exit 75 and signal nothing."""
    config, _app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    stage_dead_run(store, "srv-dead", config, reg.id, cleanup_uncertain=True, claimed=True)
    write_launched_stale_trial(config, generation_id="srv-later-run")
    cleanup = Mock(return_value=True)
    monkeypatch.setattr("phasesweep.mcp.recovery.kill_stale_group", cleanup)

    with _experiment_lock(reg.experiment):
        for confirm in (False, True):
            refused = recover_run_cli(registry.state_dir, "srv-dead", confirm=confirm)
            assert refused.exit_code == 75, refused.output

    cleanup.assert_not_called()
    assert store.cleanup_uncertain_path("srv-dead").is_file()


def test_operator_recovery_clears_no_status_cleanup_uncertainty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A runner that died without a status blocks its experiment until a confirmed recovery, which a preview and a repeat leave unchanged."""
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-operator-recover"
    stage_dead_run(
        store, run_id, config, registry.get("srv").id, cleanup_uncertain=True, claimed=True
    )

    assert app.status(run_id=run_id)["run"]["failure"]["code"] == "cleanup_uncertain"
    with pytest.raises(ExperimentBusyError):
        app.launch("srv")
    preview = recover_run_cli(registry.state_dir, run_id)
    assert preview.exit_code == 0, preview.output
    assert store.cleanup_uncertain_path(run_id).is_file()
    assert not store.status_path(run_id).exists()

    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert confirmed.exit_code == 0, confirmed.output
    assert not store.cleanup_uncertain_path(run_id).exists()
    settled = store.status_path(run_id).read_bytes()
    terminal_status = json.loads(settled)
    assert terminal_status["error_class"] == "RunnerExitedWithoutStatus"
    assert terminal_status["cleanup_confirmed"] is True
    run = app.status(run_id=run_id)["run"]
    assert run["recovery_required"] is False
    assert run["failure"]["code"] == "result_snapshot_unavailable"
    assert run["failure"]["retryable"] is True
    for confirm in (False, True):
        repeat = recover_run_cli(registry.state_dir, run_id, confirm=confirm)
        assert repeat.exit_code == 0, repeat.output
        assert store.status_path(run_id).read_bytes() == settled

    captured = patch_popen_capture(monkeypatch)
    assert app.launch("srv")["state"] == "running"
    assert captured["cmd"]


def test_the_relayed_recover_run_step_recovers_a_first_run_killed_before_its_claim(
    tmp_path: Path,
) -> None:
    """The recover-run command a status read relays works as printed: a first run killed before its claim has no tree, so it refuses, names the empty directory that says so, and with it recovers the run."""
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-killed-before-claim"
    handle = stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False)
    root = Path(handle.artifact_root)

    remediation = app.status(run_id=run_id)["run"]["failure"]["remediation"]

    (command,) = re.findall(r"`(phasesweep mcp recover-run [^`]*)`", remediation)
    placeholders = {"STATE_DIR": str(registry.state_dir), "CATALOG": str(registry.catalog_path)}
    argv = [placeholders.get(word, word) for word in shlex.split(command)]
    assert argv == [
        "phasesweep",
        "mcp",
        "recover-run",
        "--state-dir",
        str(registry.state_dir),
        "--run-id",
        run_id,
        "--catalog",
        str(registry.catalog_path),
    ]
    refused = recover_run_cli(
        registry.state_dir, run_id, confirm=True, catalog=registry.catalog_path
    )
    assert refused.exit_code == 1, refused.output
    text = " ".join(refused.output.split())
    assert f"artifact tree {root} is missing." in text
    assert "an empty directory counts as a run that started none." in text
    assert not root.exists()
    root.mkdir(parents=True)
    for confirm in (False, True):
        followed = recover_run_cli(
            registry.state_dir, run_id, confirm=confirm, catalog=registry.catalog_path
        )
        assert followed.exit_code == 0, followed.output
    assert app.status(run_id=run_id)["run"]["recovery_required"] is False


def _write_moved_tree_config(config: Path, *, workdir: str, storage: str) -> Path:
    """Write the one-phase ``srv`` config whose tree and ledger the move tests relocate.

    :param Path config: The config file, in an existing directory.
    :param str workdir: The ``workdir`` value.
    :param str storage: The ``storage`` value.
    :return Path: The config file.
    """
    return write_experiment(config, experiment="srv", workdir=workdir, storage=storage)


@pytest.mark.parametrize("move", ["workdir", "project"])
def test_recover_run_with_the_catalog_settles_the_run_in_its_moved_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """Recovery uses the catalog's current workdir and journal after a move, refuses a journal that is not the tree's, and releases the next launch."""
    project = tmp_path / "a" / "proj"
    project.mkdir(parents=True)
    storage = (
        f"journal:///{project / 'runs' / 'srv' / 'study.journal'}"
        if move == "workdir"
        else "journal:///../outside.journal"
    )
    config = _write_moved_tree_config(project / "srv.yaml", workdir="./runs", storage=storage)
    run_id = "srv-moved-tree"
    app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=True, claimed=True)
    trial_number = write_launched_stale_trial(config, cleanup_confirmed=False, generation_id=run_id)
    record_runner_cleanup(monkeypatch, module="phasesweep.mcp.recovery")
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process", Mock(return_value=True)
    )
    if move == "workdir":
        moved, tree = project, tmp_path / "other" / "runs"
        tree.parent.mkdir()
        (project / "runs").rename(tree)
        storage = f"journal:///{tree / 'srv' / 'study.journal'}"
        other_journal = tmp_path / "other.journal"
        other_journal.write_bytes((tree / "srv" / "study.journal").read_bytes())
        wrong = _write_moved_tree_config(
            moved / "srv.yaml", workdir=str(tree), storage=f"journal:///{other_journal}"
        )
        refused = recover_run_cli(
            registry.state_dir,
            run_id,
            catalog=write_srv_catalog(tmp_path, wrong, allow=ALLOW_SIDE_EFFECTS),
            confirm=True,
        )
        assert refused.exit_code == 1, refused.output
        assert not store.status_path(run_id).exists()
    else:
        moved = tmp_path / "b" / "proj"
        moved.parent.mkdir()
        project.rename(moved)
        tree = moved / "runs"
        storage = "journal:///../../a/outside.journal"
    config = _write_moved_tree_config(moved / "srv.yaml", workdir=str(tree), storage=storage)
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)

    preview = recover_run_cli(registry.state_dir, run_id, catalog=catalog)
    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True, catalog=catalog)

    assert preview.exit_code == 0, preview.output
    assert confirmed.exit_code == 0, confirmed.output
    assert _load_phase_trial(config, trial_number).state == optuna.trial.TrialState.FAIL
    assert not (project / "runs").exists()
    assert app.status(run_id=run_id)["run"]["recovery_required"] is False
    spawned = patch_popen_capture(monkeypatch)
    assert app.launch("srv")["run_id"] != run_id
    assert spawned


@pytest.mark.parametrize("step", ["workdir", "empty-directory"])
def test_recover_run_refuses_a_tree_moved_away_from_the_place_its_entry_still_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """A run's tree gone from the place its catalog entry still names is refused, creating nothing there: setting ``workdir`` settles a first run's RUNNING trial in the moved tree, and creating the empty directory recovers a later run whose tree was deleted."""
    project = tmp_path / "proj"
    project.mkdir()
    config = _write_moved_tree_config(project / "srv.yaml", workdir="./runs", storage="auto")
    run_id = "srv-run"
    store = RunStore(tmp_path / "state")
    if step == "workdir":
        handle = stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False, claimed=True)
        trial_number = write_launched_stale_trial(
            config, cleanup_confirmed=False, generation_id=run_id
        )
        monkeypatch.setattr(
            "phasesweep.engine.attempts.cleanup_stale_trial_process", Mock(return_value=True)
        )
    else:
        handle = replace(
            make_dead_run_handle(
                run_id=run_id,
                experiment_id="srv",
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                config_path=str(config),
            ),
            prior_generation_id="srv-earlier-run",
        )
        store.create(handle)
        store.config_snapshot_path(run_id).write_bytes(config.read_bytes())
        claim_run_generation(handle)
        _generation_dir(Path(handle.artifact_root), "srv-earlier-run").mkdir()
        store.mark_cleanup_uncertain(handle)
    record_runner_cleanup(monkeypatch, module="phasesweep.mcp.recovery")
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    tree = tmp_path / "other" / "runs"
    tree.parent.mkdir()
    (project / "runs").rename(tree)

    refused = recover_run_cli(tmp_path / "state", run_id, confirm=True, catalog=catalog)

    assert refused.exit_code == 1, refused.output
    assert "is missing" in refused.output
    assert not (project / "runs").exists()
    if step == "workdir":
        _write_moved_tree_config(config, workdir=str(tree), storage="auto")
    else:
        Path(handle.artifact_root).mkdir(parents=True)
    recovered = recover_run_cli(tmp_path / "state", run_id, confirm=True, catalog=catalog)
    assert recovered.exit_code == 0, recovered.output
    assert store.status_path(run_id).is_file()
    if step == "workdir":
        assert _load_phase_trial(config, trial_number).state == optuna.trial.TrialState.FAIL
        assert not (project / "runs").exists()


def test_earlier_boot_runner_without_status_never_reads_later_shared_results(
    tmp_path: Path,
) -> None:
    """A run lost to a reboot stops blocking launches without borrowing later results."""
    config, app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-earlier-boot-no-status"
    handle = make_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
        boot_id=earlier_boot_id(),
    )
    store.create(handle)
    store.config_snapshot_path(run_id).write_bytes(config.read_bytes())
    write_launched_stale_trial(config, generation_id="srv-later-run")

    assert live_runs(store) == []
    status = app.status(run_id=run_id)
    awaited = asyncio.run(app.await_run(run_id, timeout_seconds=0))
    winners = app.winners(run_id=run_id)

    for payload in (status, awaited):
        assert payload["run"]["state"] == "failed"
        assert payload["run"]["recovery_required"] is False
        assert payload["phases"][0]["trials"] is None
    for payload in (status, awaited, winners):
        assert payload["result_source"] == "terminal_snapshot_unavailable"
        assert payload["represented_generation_id"] is None
    for failure in (status["run"]["failure"], winners["failure"]):
        assert (failure["code"], failure["retryable"]) == ("result_snapshot_unavailable", True)
    assert awaited["reason"] == "terminal"


def test_registered_trial_previews_and_recovers_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered trial that its study also names previews once and is recovered once."""
    config = write_srv_config(tmp_path)
    run_id = "srv-registered-trial-count"
    trial_number = write_launched_stale_trial(config, generation_id=run_id)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    phase = experiment.phases[0]
    attempt_id = f"stale-attempt-{trial_number}"
    trial_dir = _trial_dir_for(experiment, phase.name, trial_number, attempt_id=attempt_id)
    _register_active_attempt(
        experiment,
        attempt_id=attempt_id,
        phase_name=phase.name,
        study_name=study_name(experiment, phase.name),
        trial_number=trial_number,
        trial_dir=trial_dir,
        attempt_dir=_attempt_dir(trial_dir.parent, attempt_id),
        generation_id=run_id,
    )
    _app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False, claimed=True)
    write_unsafe_cleanup_status(store, run_id)
    record_runner_cleanup(monkeypatch, module="phasesweep.mcp.recovery")
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process", Mock(return_value=True)
    )

    preflight = recover_run_cli(registry.state_dir, run_id)
    assert preflight.exit_code == 0, preflight.output
    assert preflight.output.count(f"Trial {trial_number} of phase 'p'") == 1
    assert _load_phase_trial(config, trial_number).state == optuna.trial.TrialState.RUNNING

    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)
    assert confirmed.exit_code == 0, confirmed.output
    recovery = json.loads(store.cleanup_recovery_path(run_id).read_text())
    assert recovery["registered_attempts_reconciled"] == 1
    assert recovery["reaped_running_trials"] == 1
    assert _load_phase_trial(config, trial_number).state == optuna.trial.TrialState.FAIL
    study = _load_first_phase_study(config)
    assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [trial_number]


def test_operator_recovery_refuses_uncertain_cleanup_that_no_record_names(
    tmp_path: Path,
) -> None:
    """A runner that reported unconfirmed cleanup stays unrecovered while no record names the processes it left."""
    config, _app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-unverifiable-recovery"
    handle = stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False, claimed=True)
    write_unsafe_cleanup_status(store, run_id)

    result = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert result.exit_code != 0
    assert "no record names them" in result.output
    assert not store.cleanup_recovery_path(run_id).exists()
    assert store.observe(handle).recovery_required
