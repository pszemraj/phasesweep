"""MCP server recover-run and cleanup-uncertainty behavior. Logic that does not need a real detached runner."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shlex
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NamedTuple
from unittest.mock import DEFAULT, Mock

import optuna
import pytest
import yaml

import phasesweep.engine.attempts as attempts_module
import phasesweep.mcp.recovery as mcp_recovery
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.engine.attempts import (
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _register_active_attempt,
    _register_tracking_operation,
    _tracking_cleanup_receipts,
)
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _attempt_dir,
    _attempts_dir,
    _generation_dir,
    _generation_record_path,
    _trial_dir_for,
    _trials_csv_path,
)
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import (
    CLEANUP_RECOVERED_TRIALS_ATTR,
)
from phasesweep.evidence.models import JsonExtractor
from phasesweep.formats import MCP_STATE_FORMAT_VERSION
from phasesweep.mcp.errors import (
    ExperimentBusyError,
    RunLaunchUnsettledError,
)
from phasesweep.mcp.failures import cleanup_uncertain_payload
from phasesweep.mcp.runs import (
    FRESH_STATE_DIR_STEP,
    RunHandle,
    RunStore,
)
from phasesweep.mcp.snapshots import capture_result_snapshot, finalize_result_snapshot
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.files import private_atomic_write_text
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.tracking.session import tracking_root
from tests.conftest import (
    make_experiment,
    mark_current_format,
    new_phase_study,
    phase_study,
    study_name,
    write_constant_trainer,
    write_experiment_config,
)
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
    write_run_status,
    write_srv_catalog,
    write_srv_config,
    write_unsafe_cleanup_status,
)
from tests.recovery_helpers import (
    CliOutcome,
    recover_run_cli,
    stamp_artifact_root,
    write_launched_stale_trial,
)


def test_recovery_cli_renders_state_directory_remedy(tmp_path: Path) -> None:
    """An unsupported MCP store calls for pointing the catalog's state_dir at a new directory."""
    write_srv_config, _app, registry, store = side_effect_app(tmp_path)
    marker = store._format_marker_path
    marker.write_text(json.dumps({"schema_version": MCP_STATE_FORMAT_VERSION + 1}))
    before = marker.read_bytes()

    result = recover_run_cli(registry.state_dir, "refused-run", confirm=True)

    assert result.exit_code == 1
    assert result.output.startswith("phasesweep: ")
    assert f"format marker uses format {MCP_STATE_FORMAT_VERSION + 1}" in result.output
    assert f"fix: {FRESH_STATE_DIR_STEP}" in result.output
    assert "artifact root" not in result.output
    assert marker.read_bytes() == before


@pytest.mark.integration
def test_recover_run_keeps_trials_csv_in_the_addressed_study(tmp_path: Path) -> None:
    """Sweeping cleanup across sibling studies cannot relabel the current CSV."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key="x")),
        phases=[Phase(name="p", n_trials=1, gpu_policy="none")],
    )
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    winner = run_experiment(experiment)["p"]
    run_id = winner.generation_id
    assert run_id is not None
    phase_study(experiment).set_user_attr(CLEANUP_RECOVERED_TRIALS_ATTR, [winner.trial_number])

    changed = experiment.model_copy(
        update={
            "metric": Metric(extractor=JsonExtractor(type="json", path="r.json", key="missing"))
        }
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(changed)
    run_experiment(experiment)
    path = _trials_csv_path(experiment, "p")
    before = path.read_bytes()
    assert b"COMPLETE" in before
    assert b"FAIL" not in before

    _app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    stage_dead_run(store, run_id, config, registry.get("srv").id, cleanup_uncertain=True)
    write_run_status(
        store,
        run_id,
        returncode=1,
        error_class="UnsafeProcessCleanupError",
        cleanup_confirmed=False,
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(experiment, generation_id=run_id),
    )

    mcp_recovery.recover_run(registry.state_dir, run_id, confirm=True, emit=lambda _: None)
    assert path.read_bytes() == before


def _load_first_phase_study(config: Path) -> optuna.Study:
    exp = load_experiment(config)
    assert isinstance(exp, Experiment)
    phase = exp.phases[0]
    return phase_study(exp, phase.name)


def _load_phase_trial(config: Path, trial_number: int) -> optuna.trial.FrozenTrial:
    study = _load_first_phase_study(config)
    return next(trial for trial in study.get_trials(deepcopy=False) if trial.number == trial_number)


def _stage_stale_running_recovery_scaffold(
    tmp_path: Path,
    *,
    run_id: str,
    error_class: str,
    include_generation_record: bool,
    mark_cleanup_uncertain: bool,
    snapshot_bound_to_generation: bool,
    kill_stale_group_stub: Callable[..., bool],
    cleanup_trial_stub: Callable[..., bool],
    monkeypatch: pytest.MonkeyPatch,
    allow_cancel: bool = False,
    earlier_boot: bool = False,
) -> tuple[PhaseSweepMCP, RunStore, RunHandle, str, Callable[[], CliOutcome]]:
    """Shared scaffold for the interrupted-recovery --confirm retry tests: a
    stale RUNNING trial, a run handle, and a terminal status with a captured
    ``result_snapshot``, with ``kill_stale_group``/``cleanup_stale_trial_process``
    stubbed to succeed. Callers monkeypatch their own fail-once target and
    call the returned ``recover`` twice. ``allow_cancel`` permits an intervening
    cancellation in a retry test. ``earlier_boot`` records both runner and
    trial identities under a different boot ID. Returns ``(app, store, handle,
    attempt_id, recover)``.
    """
    config = write_srv_config(tmp_path)
    recorded_boot_id = earlier_boot_id() if earlier_boot else None
    trial_number = write_launched_stale_trial(
        config,
        cleanup_confirmed=False,
        generation_id=run_id,
        boot_id=recorded_boot_id,
    )
    attempt_id = f"stale-attempt-{trial_number}"
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    reg = registry.get("srv")
    handle = make_dead_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
        allow_cancel=allow_cancel,
        boot_id=recorded_boot_id,
    )
    store.create(handle)
    store.config_snapshot_path(run_id).write_bytes(config.read_bytes())
    if include_generation_record:
        generation_path = _generation_record_path(experiment, run_id)
        generation_path.parent.mkdir(parents=True, exist_ok=True)
        generation_path.write_text(yaml.safe_dump({"generation_id": run_id}))
    if mark_cleanup_uncertain:
        store.mark_cleanup_uncertain(handle)
    snapshot = (
        capture_result_snapshot(experiment, generation_id=run_id)
        if snapshot_bound_to_generation
        else capture_result_snapshot(experiment)
    )
    write_run_status(
        store,
        run_id,
        returncode=1,
        error_class=error_class,
        cleanup_confirmed=False,
        result_snapshot_state="complete",
        result_snapshot=snapshot,
    )
    monkeypatch.setattr("phasesweep.mcp.recovery.kill_stale_group", kill_stale_group_stub)
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process",
        cleanup_trial_stub,
    )
    recover = partial(recover_run_cli, registry.state_dir, run_id, confirm=True)
    return app, store, handle, attempt_id, recover


@pytest.mark.parametrize("with_lease", [True, False], ids=["free-lease", "no-lease"])
def test_operator_recovery_clears_abandoned_transactional_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_lease: bool
) -> None:
    """Only a free recorded launch lease proves a pending launch can be cleared."""
    config, app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-abandoned-preparation"
    pending = make_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
        launch_state="launching",
        allow_cancel=with_lease,
    )
    log_path = store.log_path(run_id)
    recovered_log = log_path.with_suffix(".log.recovered")
    log_bytes = b"runner failed before persisting its process identity\n"
    artifacts = [registry.state_dir / "runs" / f"{run_id}.json", store.config_snapshot_path(run_id)]
    if not with_lease:
        preparation = None
        store.create(pending)
        store.config_snapshot_path(run_id).write_bytes(config.read_bytes())
    else:
        preparation = store.prepare_launch(pending, config.read_bytes())
        with pytest.raises(RunLaunchUnsettledError, match="its runner identity"):
            app.cancel(run_id)
        log_path.write_bytes(log_bytes)
        artifacts.extend(
            [
                store.launch_lease_path(run_id),
                store._logs_dir / f"{run_id}.transition.lock",
                log_path,
            ]
        )
    original = {path: path.read_bytes() for path in artifacts}

    cleanup = Mock(side_effect=AssertionError("an unresolved launch cannot identify a process"))
    with monkeypatch.context() as patch:
        patch.setattr(mcp_recovery, "kill_stale_group", cleanup)
        held = recover_run_cli(registry.state_dir, run_id, confirm=True)
    cleanup.assert_not_called()

    assert held.exit_code != 0
    assert "launch outcome is unresolved" in held.output
    assert "stays reserved" in held.output
    assert "look for its runner on the host" in held.output
    assert "fix: retry once the reported blocker clears." in held.output
    assert "start a new run" not in held.output
    assert not store.cleanup_recovery_path(run_id).exists()
    assert not store.status_path(run_id).exists()
    observation = store.observe(pending)
    assert observation.state == "running"
    assert observation.recovery_required
    with pytest.raises(ExperimentBusyError, match="already has a running sweep"):
        app.launch("srv")
    assert {path: path.read_bytes() for path in artifacts} == original
    if preparation is None:
        return

    preparation.close()

    preflight = recover_run_cli(registry.state_dir, run_id)

    assert preflight.exit_code == 0, preflight.output
    assert "would remove the abandoned launch preparation" in preflight.output
    assert f" runner log {log_path} as {recovered_log}." in preflight.output
    assert not recovered_log.exists()
    assert {path: path.read_bytes() for path in original} == original

    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert confirmed.exit_code == 0, confirmed.output
    assert "no runner can still start a trainer under this identity" in confirmed.output
    assert str(recovered_log) in confirmed.output
    assert all(not path.exists() for path in artifacts)
    assert recovered_log.read_bytes() == log_bytes
    assert store.launch_inventory() == ([], set())


def test_operator_recovery_clears_no_status_cleanup_uncertainty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-operator-recover"
    stage_dead_run(store, run_id, config, reg.id, cleanup_uncertain=True, claimed=True)

    before = app.status(run_id=run_id)
    assert before["run"]["failure"]["code"] == "cleanup_uncertain"
    assert "runner exited without writing a final status" in before["run"]["failure"]["remediation"]
    assert "phasesweep mcp recover-run" in before["run"]["failure"]["remediation"]

    with pytest.raises(ExperimentBusyError, match="already has a running sweep"):
        app.launch("srv")

    dry = recover_run_cli(registry.state_dir, run_id)

    assert dry.exit_code == 0, dry.output
    assert dry.output.endswith(f"--run-id {run_id} --confirm\n")
    assert "Recovery preflight" in dry.output
    assert store.cleanup_uncertain_path(run_id).is_file()
    assert not store.status_path(run_id).exists()

    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert confirmed.exit_code == 0, confirmed.output
    assert "Cleared cleanup uncertainty" in confirmed.output
    assert not store.cleanup_uncertain_path(run_id).exists()
    recovery = json.loads(store.cleanup_recovery_path(run_id).read_text())
    assert recovery["run_id"] == run_id
    assert recovery["config_sha256"] == reg.config_sha256
    assert recovery["cleanup_confirmed"] is True
    terminal_status = json.loads(store.status_path(run_id).read_text())
    assert terminal_status["error_class"] == "RunnerExitedWithoutStatus"
    assert terminal_status["cleanup_confirmed"] is True
    assert terminal_status["result_snapshot_state"] == "failed"
    assert terminal_status["result_snapshot_error"] == "HistoricalSnapshotUnavailable"
    unavailable = app.status(run_id=run_id)
    assert unavailable["result_source"] == "terminal_snapshot_unavailable"
    assert unavailable["run"]["failure"]["code"] == "result_snapshot_unavailable"
    assert (
        "runner exited without writing a final status"
        in unavailable["run"]["failure"]["remediation"]
    )
    assert "settled its process cleanup" in unavailable["run"]["failure"]["remediation"]
    assert (
        "get_run_status or get_run_results with run_id 'srv', the experiment id, shows them."
        in unavailable["run"]["failure"]["remediation"]
    )
    # Recovery left the agent's own next run as the only step.
    assert unavailable["run"]["failure"]["actor"] == "agent"
    assert unavailable["run"]["failure"]["retryable"] is True
    assert unavailable["phases"][0]["trial_data_available"] is False

    captured = patch_popen_capture(monkeypatch)
    launched = app.launch("srv")
    assert launched["state"] == "running"
    assert captured["cmd"]


def test_the_relayed_recover_run_step_recovers_a_first_run_killed_before_its_claim(
    tmp_path: Path,
) -> None:
    """A first run killed before its claim leaves no generation and no tree, which nothing tells from a tree that moved, so the step a status read relays, through the catalog naming the project, refuses without creating one and names the empty directory that says the run never had a tree; with it the same step recovers the run: preview, then ``--confirm``."""
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-killed-before-claim"
    handle = stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False)
    root = Path(handle.artifact_root)

    remediation = app.status(run_id=run_id)["run"]["failure"]["remediation"]

    (command,) = re.findall(r"`(phasesweep mcp recover-run [^`]*)`", remediation)
    assert (
        f"`{command}` (CATALOG is the MCP catalog whose entry names the run's project and "
        "`workdir` where they are now, STATE_DIR its `state_dir`) on the server host, outside "
        "any sandbox, then repeat it with `--confirm`" in remediation
    )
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
    for confirm in (False, True):
        refused = recover_run_cli(
            registry.state_dir, run_id, confirm=confirm, catalog=registry.catalog_path
        )
        assert refused.exit_code == 1, refused.output
        assert (
            f"If the run never created the tree or it was deleted, create the empty directory "
            f"{root} and rerun." in " ".join(refused.output.split())
        )
        assert not root.exists()
    root.mkdir(parents=True)
    for confirm in (False, True):
        followed = recover_run_cli(
            registry.state_dir, run_id, confirm=confirm, catalog=registry.catalog_path
        )
        assert followed.exit_code == 0, followed.output
    assert store.status_path(run_id).is_file()
    assert app.status(run_id=run_id)["run"]["recovery_required"] is False


def _write_moved_tree_config(config: Path, *, workdir: str, storage: str) -> Path:
    """Write the one-phase ``srv`` config whose tree and ledger the move tests relocate.

    :param Path config: The config file, in an existing directory.
    :param str workdir: The ``workdir`` value.
    :param str storage: The ``storage`` value.
    :return Path: The config file.
    """
    return write_experiment(config, experiment="srv", workdir=workdir, storage=storage)


@pytest.mark.parametrize(
    "move",
    [
        "workdir",
        "workdir-outside-journal",
        "workdir-explicit-inside",
        "project",
        "project-explicit-inside",
        "project-explicit-beside",
        "project-relative-outside",
    ],
)
def test_recover_run_with_the_catalog_settles_the_run_in_its_moved_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """Recovery uses the catalog's current workdir and journal after a move and releases the next launch."""
    project = tmp_path / "a" / "proj"
    project.mkdir(parents=True)
    journal_paths = {
        "workdir-outside-journal": tmp_path / "outside.journal",
        "workdir-explicit-inside": project / "runs" / "srv" / "study.journal",
        "project-explicit-inside": project / "runs" / "srv" / "study.journal",
        "project-explicit-beside": project / "runs" / "study.journal",
        "project-relative-outside": Path("../outside.journal"),
    }
    journal = journal_paths.get(move)
    storage = "auto" if journal is None else f"journal:///{journal}"
    config = _write_moved_tree_config(
        project / "srv.yaml", workdir="../runs" if move == "project" else "./runs", storage=storage
    )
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
    if move.startswith("project"):
        moved = tmp_path / "b" / "proj"
        moved.parent.mkdir()
        project.rename(moved)
        tree = tmp_path / "a" / "runs" if move == "project" else moved / "runs"
        absent_workdir = moved.parent / "runs" if move == "project" else project / "runs"
    else:
        tree, moved = tmp_path / "other" / "runs", project
        tree.parent.mkdir()
        (project / "runs").rename(tree)
        absent_workdir = project / "runs"
    if journal is not None and journal.is_relative_to(project / "runs"):
        storage = f"journal:///{tree / journal.relative_to(project / 'runs')}"
    elif move == "project-relative-outside":
        storage = "journal:///../../a/outside.journal"
    if move == "workdir-explicit-inside":
        other_journal = tmp_path / "other.journal"
        other_journal.write_bytes((tree / "srv" / "study.journal").read_bytes())
        wrong_config = _write_moved_tree_config(
            moved / "srv.yaml", workdir=str(tree), storage=f"journal:///{other_journal}"
        )
        wrong_catalog = write_srv_catalog(tmp_path, wrong_config, allow=ALLOW_SIDE_EFFECTS)
        for confirm in (False, True):
            refused = recover_run_cli(
                registry.state_dir, run_id, catalog=wrong_catalog, confirm=confirm
            )
            assert refused.exit_code == 1, refused.output
            assert "different storage ledger" in " ".join(refused.output.split())
        assert not store.status_path(run_id).exists()
    config = _write_moved_tree_config(moved / "srv.yaml", workdir=str(tree), storage=storage)
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)

    preview = recover_run_cli(registry.state_dir, run_id, catalog=catalog)
    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True, catalog=catalog)

    assert preview.exit_code == 0, preview.output
    assert "settle 1 stale trial(s)" in preview.output
    assert confirmed.exit_code == 0, confirmed.output
    assert "settled 1 stale trial(s)" in confirmed.output
    assert _load_phase_trial(config, trial_number).state == optuna.trial.TrialState.FAIL
    assert not absent_workdir.exists()
    assert app.status(run_id=run_id)["run"]["recovery_required"] is False
    spawned = patch_popen_capture(monkeypatch)
    assert app.launch("srv")["run_id"] != run_id
    assert spawned


@pytest.mark.parametrize("step", ["workdir", "empty-directory"])
@pytest.mark.parametrize("later", [True, False], ids=["later-run", "first-run"])
def test_recover_run_refuses_a_tree_moved_away_from_the_place_its_entry_still_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: bool, step: str
) -> None:
    """A run's tree gone from the place its catalog entry still names is refused, creating nothing there, whether it held the generation current at the run's launch or is a first run's whose runner reported no status, with a step for each cause: setting ``workdir`` recovers the run in the moved tree, settling a first run's RUNNING trial there, and creating the empty directory recovers the run of a deleted tree."""
    project = tmp_path / "proj"
    project.mkdir()
    config = _write_moved_tree_config(project / "srv.yaml", workdir="./runs", storage="auto")
    run_id = "srv-run"
    store = RunStore(tmp_path / "state")
    if later:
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
    else:
        handle = stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False, claimed=True)
        write_launched_stale_trial(config, cleanup_confirmed=False, generation_id=run_id)
        monkeypatch.setattr(
            "phasesweep.engine.attempts.cleanup_stale_trial_process", Mock(return_value=True)
        )
    record_runner_cleanup(monkeypatch, module="phasesweep.mcp.recovery")
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    tree = tmp_path / "other" / "runs"
    tree.parent.mkdir()
    (project / "runs").rename(tree)

    refused = recover_run_cli(tmp_path / "state", run_id, confirm=True, catalog=catalog)
    created_by_refusal = (project / "runs").exists()
    if step == "workdir":
        _write_moved_tree_config(config, workdir=str(tree), storage="auto")
    else:
        Path(handle.artifact_root).mkdir(parents=True)
    recovered = recover_run_cli(tmp_path / "state", run_id, confirm=True, catalog=catalog)

    text = " ".join(refused.output.split())
    assert refused.exit_code == 1, text
    assert f"Run {run_id}'s artifact tree {project / 'runs' / 'srv'} is missing." in text
    assert "set `workdir` in the config of catalog entry 'srv' to the directory that holds" in text
    assert f"create the empty directory {project / 'runs' / 'srv'} and rerun" in text
    assert not created_by_refusal
    assert recovered.exit_code == 0, recovered.output
    assert ("settled 1 stale trial(s)" in recovered.output) == (not later and step == "workdir")
    assert store.status_path(run_id).is_file()
    assert (project / "runs").exists() == (step == "empty-directory")


def test_recover_run_preview_ends_with_its_confirm_command_and_skips_zero_counts(
    tmp_path: Path,
) -> None:
    """The preview lists only actions with something to act on, then the --confirm command whole."""
    config, _app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-preview-command"
    stage_dead_run(
        store, run_id, config, registry.get("srv").id, cleanup_uncertain=True, claimed=True
    )

    preview = recover_run_cli(registry.state_dir, run_id)

    assert preview.exit_code == 0, preview.output
    command = shlex.join(
        [
            "phasesweep",
            "mcp",
            "recover-run",
            "--state-dir",
            str(registry.state_dir.resolve()),
            "--run-id",
            run_id,
            "--confirm",
        ]
    )
    assert preview.output == (
        f"Recovery preflight for {run_id}: would clean up the runner's process group and record "
        "that the run has no terminal result snapshot.\n"
        "\n"
        "Recover the run:\n"
        f"  {command}\n"
    )


def test_recover_run_repeated_after_it_settled_a_run_without_snapshot_exits_zero(
    tmp_path: Path,
) -> None:
    """A run settled without a snapshot is reported settled by preview and --confirm alike.

    The first confirmed pass and every repeat give one reason the results are unavailable, and a
    repeat writes nothing.
    """
    config, _app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-settled-repeat"
    handle = stage_dead_run(
        store, run_id, config, registry.get("srv").id, cleanup_uncertain=True, claimed=True
    )
    reason = (
        "it has no terminal result snapshot, and none is rebuilt from the shared study, which "
        "later runs may have changed."
    )

    first = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert first.exit_code == 0, first.output
    assert f"Run {run_id}'s results are unavailable: {reason}\n" in first.output
    settled = store.status_path(run_id).read_bytes()
    for confirm in (False, True):
        repeat = recover_run_cli(registry.state_dir, run_id, confirm=confirm)

        assert repeat.exit_code == 0, repeat.output
        assert repeat.output == (
            f"Nothing is left to clean up for run {run_id}, and its results are unavailable: "
            f"{reason}\n"
        )
        assert store.status_path(run_id).read_bytes() == settled
    assert not store.observe(handle).recovery_required


def test_earlier_boot_runner_without_status_never_reads_later_shared_results(
    tmp_path: Path,
) -> None:
    """A rebooted no-status run stops blocking launches without borrowing later results."""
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
    later_trial = write_launched_stale_trial(config, generation_id="srv-later-run")

    assert _load_phase_trial(config, later_trial).state == optuna.trial.TrialState.RUNNING
    observation = store.observe(handle)
    assert observation.state == "failed"
    assert not observation.recovery_required
    assert live_runs(store) == []

    status = app.status(run_id=run_id)
    winners = app.winners(run_id=run_id)
    awaited = asyncio.run(app.await_run(run_id, timeout_seconds=0))

    failure = {
        "code": "result_snapshot_unavailable",
        "stage": "cleanup",
        "retryable": True,
        "actor": "agent",
        "remediation": (
            "The runner ended with an earlier host boot, so no recover-run step is needed. "
            "The run ended before it published a result snapshot; the trials it finished are "
            "kept, and a new run of this experiment resumes from them. get_run_status or "
            "get_run_results with run_id 'srv', the experiment id, shows them."
        ),
    }
    for payload in (status, awaited):
        assert payload["result_source"] == "terminal_snapshot_unavailable"
        assert payload["represented_generation_id"] is None
        assert payload["run"]["state"] == "failed"
        assert payload["run"]["recovery_required"] is False
        assert payload["run"]["failure"] == failure
        assert payload["phases"][0]["trials"] is None
        assert payload["phases"][0]["trial_data_available"] is False
    assert winners["result_source"] == "terminal_snapshot_unavailable"
    assert winners["represented_generation_id"] is None
    assert winners["failure"] == failure
    assert app.latest_run("srv")["run"]["failure"] == failure
    assert awaited["reason"] == "terminal"


def test_a_settled_cleanup_failure_leaves_the_next_run_to_the_agent(tmp_path: Path) -> None:
    """Once recovery settles a recorded cleanup failure, its replaced step and the missing snapshot both name only the agent's new run."""
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-settled-cleanup"
    handle = stage_dead_run(store, run_id, config, registry.get("srv").id, cleanup_uncertain=False)
    write_unsafe_cleanup_status(
        store,
        run_id,
        failure=cleanup_uncertain_payload([], run_id=run_id),
        result_snapshot_state="failed",
    )
    assert app.status(run_id=run_id)["run"]["failure"]["actor"] == "operator"
    # The record a confirmed recover-run leaves.
    private_atomic_write_text(
        store.cleanup_recovery_path(run_id),
        json.dumps(
            {
                "run_id": run_id,
                "config_sha256": handle.config_sha256,
                "cleanup_confirmed": True,
                "reaped_attempt_ids": [],
                "reaped_attempt_locations": {},
            }
        ),
    )

    failure = app.status(run_id=run_id)["run"]["failure"]
    assert failure["code"] == "result_snapshot_unavailable"
    assert (failure["actor"], failure["retryable"]) == ("agent", True)
    settled = failure["cause"]
    assert settled["code"] == "cleanup_uncertain"
    assert "Operator recovery settled this run's process cleanup" in settled["remediation"]
    assert (settled["actor"], settled["retryable"]) == ("agent", True)


def test_operator_recovery_refuses_engine_lock_contention_before_signalling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, _app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-recovery-lock-contention"
    stage_dead_run(store, run_id, config, reg.id, cleanup_uncertain=True, claimed=True)
    cleanup = Mock(return_value=True)
    monkeypatch.setattr("phasesweep.mcp.recovery.kill_stale_group", cleanup)
    with _experiment_lock(reg.experiment):
        result = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert result.exit_code != 0
    assert "Another phasesweep process" in result.output
    assert "Wait for the process that holds this experiment's lock" in " ".join(
        result.output.split()
    )
    assert "only if the user wants it stopped" not in result.output
    assert "MCP cannot cancel a CLI operation" not in result.output
    assert "start a new run" not in result.output
    cleanup.assert_not_called()
    assert store.cleanup_uncertain_path(run_id).is_file()
    assert not store.cleanup_recovery_path(run_id).exists()
    assert not store.status_path(run_id).exists()


class _TrackingRun(NamedTuple):
    """A dead run whose cleanup uncertainty rests on one registered tracking operation."""

    experiment: Experiment
    state_dir: Path
    store: RunStore
    handle: RunHandle
    study: optuna.Study
    operation_id: str

    @property
    def entry_path(self) -> Path:
        """Return the operation's active-attempt registry entry."""
        return _attempts_dir(self.experiment) / f"{self.operation_id}.json"

    def receipt_path(self, generation_id: str) -> Path:
        """Return the operation's cleanup receipt under its producing generation."""
        root = tracking_root(self.experiment)
        return root / generation_id / "cleanup-receipts" / f"{self.operation_id}.json"


def _stage_tracking_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    operation_generation: str | None = None,
    uncertain_attempt_ids: list[str] | None = None,
) -> _TrackingRun:
    """Stage a dead cleanup-uncertain run plus a registered tracking operation.

    :param Path tmp_path: Test directory holding the config, catalog, and operation directory.
    :param pytest.MonkeyPatch monkeypatch: Patches the runner process-group cleanup to succeed.
    :param str | None operation_generation: Generation producing the operation; the run's own by default.
    :param list[str] | None uncertain_attempt_ids: Attempts the runner's terminal status reported.
    :return _TrackingRun: The staged run, its study, and the operation id.
    """
    config = write_srv_config(tmp_path)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    _, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS))
    run_id = "srv-tracking-worker-recovery"
    mark_current_format(experiment)
    study = new_phase_study(experiment, experiment.phases[0].name)
    stamp_artifact_root(study, experiment)
    handle = stage_dead_run(
        store, run_id, config, registry.get("srv").id, cleanup_uncertain=True, claimed=True
    )
    write_unsafe_cleanup_status(
        store,
        run_id,
        uncertain_attempt_ids=uncertain_attempt_ids or [],
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(experiment, generation_id=run_id),
    )
    operation_id = "a" * 32
    generation_id = operation_generation or run_id
    directory = tracking_root(experiment) / generation_id / "operations" / operation_id
    directory.mkdir(parents=True)
    write_attempt_lifecycle(directory, attempt_id=operation_id, state="allocated")
    _register_tracking_operation(
        experiment,
        operation_id=operation_id,
        generation_id=generation_id,
        directory=directory,
    )
    monkeypatch.setattr("phasesweep.mcp.recovery.kill_stale_group", lambda *a, **k: True)
    return _TrackingRun(experiment, registry.state_dir, store, handle, study, operation_id)


def _recovered_tracking_run(run: _TrackingRun) -> None:
    """Assert that recover-run clears the run on tracking evidence alone, inspecting first."""
    trials_before = run.study.get_trials()

    inspected = recover_run_cli(run.state_dir, run.handle.run_id)

    assert inspected.exit_code == 0, inspected.output
    assert not run.store.cleanup_recovery_path(run.handle.run_id).exists()
    confirmed = recover_run_cli(run.state_dir, run.handle.run_id, confirm=True)

    assert confirmed.exit_code == 0, confirmed.output
    recovery = json.loads(run.store.cleanup_recovery_path(run.handle.run_id).read_text())
    assert recovery["reaped_attempt_ids"] == [run.operation_id]
    assert recovery["reaped_running_trials"] == 0
    assert not run.entry_path.exists()
    observation = run.store.observe(run.handle)
    assert observation.state == "failed"
    assert not observation.recovery_required
    assert run.study.get_trials() == trials_before


@pytest.mark.parametrize("failing_pass", ["sync_preflight", "recover_run"])
def test_tracking_entry_outlives_a_failed_receipt_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_pass: str
) -> None:
    """The entry is the operation's only proof until some pass records its receipt."""
    run = _stage_tracking_run(tmp_path, monkeypatch)
    run_id = run.handle.run_id

    def read_only_receipts(path: Path, text: str, **kwargs: bool) -> None:
        if path.parent.name == "cleanup-receipts":
            raise PermissionError("tracking tree is read-only")
        private_atomic_write_text(path, text, **kwargs)

    report = _PreflightCleanupReport()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(attempts_module, "private_atomic_write_text", read_only_receipts)
        if failing_pass == "sync_preflight":
            _preflight_active_attempts(run.experiment, report, confirm=True, tracking_only=True)
        else:
            # The run's own recovery record is proof enough for the run, but
            # the entry must still wait for a receipt that any other run could use.
            recovered = recover_run_cli(run.state_dir, run_id, confirm=True)
            assert recovered.exit_code == 0, recovered.output
            record = json.loads(run.store.cleanup_recovery_path(run_id).read_text())
            assert record["reaped_attempt_ids"] == [run.operation_id]
            assert not run.store.observe(run.handle).recovery_required

    assert run.entry_path.is_file()
    assert not run.receipt_path(run_id).exists()
    if failing_pass == "sync_preflight":
        assert report.recovered_attempt_ids == {run.operation_id}
        assert report.unreceipted_attempt_ids == {run.operation_id}

    _preflight_active_attempts(
        run.experiment, _PreflightCleanupReport(), confirm=True, tracking_only=True
    )

    assert not run.entry_path.exists()
    assert run.receipt_path(run_id).is_file()
    if failing_pass == "sync_preflight":
        _recovered_tracking_run(run)


@pytest.mark.parametrize("causally_reported", [False, True])
def test_tracking_receipt_of_another_generation_is_evidence_only_when_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, causally_reported: bool
) -> None:
    """A receipt names its own generation, so a run needs its runner's report to claim it."""
    run = _stage_tracking_run(
        tmp_path,
        monkeypatch,
        operation_generation="other-generation",
        uncertain_attempt_ids=["a" * 32] if causally_reported else [],
    )
    _preflight_active_attempts(
        run.experiment, _PreflightCleanupReport(), confirm=True, tracking_only=True
    )
    assert run.receipt_path("other-generation").is_file()

    if causally_reported:
        _recovered_tracking_run(run)
        return
    refused = recover_run_cli(run.state_dir, run.handle.run_id, confirm=True)

    assert refused.exit_code != 0
    assert "found no trial-level cleanup evidence" in refused.output
    assert run.store.observe(run.handle).recovery_required


@pytest.mark.parametrize(
    "damage",
    [
        "schema_version",
        "boolean_schema_version",
        "operation_id",
        "generation_id",
        "unconfirmed",
        "truthy_not_true",
        "extra_field",
        "missing_field",
        "not_json",
        "misfiled",
        "renamed",
    ],
)
def test_damaged_tracking_receipt_is_not_cleanup_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    """Only an intact receipt filed under its own generation and operation proves cleanup."""
    run = _stage_tracking_run(tmp_path, monkeypatch)
    run_id = run.handle.run_id
    _preflight_active_attempts(
        run.experiment, _PreflightCleanupReport(), confirm=True, tracking_only=True
    )
    path = run.receipt_path(run_id)
    receipt = json.loads(path.read_text())
    assert _tracking_cleanup_receipts(run.experiment) == {run.operation_id: run_id}
    field_damage: dict[str, dict[str, object]] = {
        "schema_version": {"schema_version": 2},
        "boolean_schema_version": {"schema_version": True},
        "operation_id": {"operation_id": "b" * 32},
        "generation_id": {"generation_id": "other-generation"},
        "unconfirmed": {"cleanup_confirmed": False},
        "truthy_not_true": {"cleanup_confirmed": 1},
        "extra_field": {"note": "unexpected"},
    }
    if damage in field_damage:
        text = json.dumps({**receipt, **field_damage[damage]}) + "\n"
        private_atomic_write_text(path, text, private_dir=False)
    elif damage == "missing_field":
        del receipt["cleanup_confirmed"]
        private_atomic_write_text(path, json.dumps(receipt) + "\n", private_dir=False)
    elif damage == "not_json":
        private_atomic_write_text(path, "{", private_dir=False)
    elif damage == "misfiled":
        elsewhere = run.receipt_path("other-generation")
        elsewhere.parent.mkdir(parents=True)
        path.rename(elsewhere)
    else:
        path.rename(path.with_name(f"{'b' * 32}.json"))

    with caplog.at_level("WARNING", logger=attempts_module.log.name):
        assert _tracking_cleanup_receipts(run.experiment) == {}
    refused = recover_run_cli(run.state_dir, run_id, confirm=True)

    assert "Ignoring" in caplog.text
    assert refused.exit_code != 0
    assert "found no trial-level cleanup evidence" in refused.output
    assert run.store.observe(run.handle).recovery_required


@pytest.mark.parametrize("terminal", [False, True], ids=["running", "cleanup-uncertain-terminal"])
def test_registered_trial_recovery_counts_match_preflight_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    """Registry reconciliation contributes the same trial count preflight promised."""
    config = write_srv_config(tmp_path)
    run_id = "srv-registered-trial-count"
    trial_number = write_launched_stale_trial(config, generation_id=run_id, terminal=terminal)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    phase = experiment.phases[0]
    attempt_id = f"stale-attempt-{trial_number}"
    trial_dir = _trial_dir_for(experiment, phase.name, trial_number, attempt_id=attempt_id)
    attempt_dir = _attempt_dir(trial_dir.parent, attempt_id)
    _register_active_attempt(
        experiment,
        attempt_id=attempt_id,
        phase_name=phase.name,
        study_name=study_name(experiment, phase.name),
        trial_number=trial_number,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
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

    if terminal:
        write_attempt_lifecycle(
            attempt_dir,
            attempt_id=attempt_id,
            state="exited",
            ended_by="trainer",
            return_code=0,
            cleanup_confirmed=True,
        )

    preflight = recover_run_cli(registry.state_dir, run_id)

    assert preflight.exit_code == 0, preflight.output
    planned = "confirm 1 cleanup-uncertain trial" if terminal else "settle 1 stale trial"
    assert planned in preflight.output
    assert preflight.output.count(f"Attempt {attempt_id} phase=") == 1
    assert "training process group: the recorded process group has exited" in preflight.output
    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert confirmed.exit_code == 0, confirmed.output
    recovery = json.loads(store.cleanup_recovery_path(run_id).read_text())
    assert recovery["registered_attempts_reconciled"] == 1
    assert recovery["reaped_running_trials"] == (0 if terminal else 1)
    assert recovery["cleanup_uncertain_terminal_trials"] == (1 if terminal else 0)
    actual = "confirmed 1 cleanup-uncertain trial" if terminal else "settled 1 stale trial"
    assert actual in confirmed.output
    trial = _load_phase_trial(config, trial_number)
    assert trial.state == optuna.trial.TrialState.FAIL
    study = _load_first_phase_study(config)
    assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [trial_number]


@pytest.mark.parametrize("earlier_boot", [False, True])
@pytest.mark.integration
def test_operator_snapshot_repair_retry_reuses_cleanup_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    earlier_boot: bool,
) -> None:
    """A --confirm retry after an interrupted
    ``finalize_result_snapshot`` call reuses the cleanup-recovery evidence
    persisted by the first (failed) attempt instead of re-running runner/trial
    cleanup or re-reaping the stale trial.
    """
    run_id = "srv-retry-result-repair"
    runner_cleanup = Mock(return_value=True)
    trial_cleanup = Mock(return_value=True)

    app, store, handle, attempt_id, recover = _stage_stale_running_recovery_scaffold(
        tmp_path,
        run_id=run_id,
        error_class="UnsafeProcessCleanupError",
        include_generation_record=True,
        mark_cleanup_uncertain=False,
        snapshot_bound_to_generation=True,
        kill_stale_group_stub=runner_cleanup,
        cleanup_trial_stub=trial_cleanup,
        monkeypatch=monkeypatch,
        earlier_boot=earlier_boot,
    )
    observation = store.observe(handle)
    assert observation.state == ("failed" if earlier_boot else "running")
    assert observation.recovery_required

    snapshot = Mock(
        wraps=finalize_result_snapshot,
        side_effect=[OSError("snapshot finalization failed"), DEFAULT],
    )
    monkeypatch.setattr("phasesweep.mcp.recovery.finalize_result_snapshot", snapshot)

    first = recover()

    assert first.exit_code != 0
    assert "failed to finalize terminal result snapshot" in first.output
    assert store.cleanup_recovery_path(run_id).is_file()
    recovery = json.loads(store.cleanup_recovery_path(run_id).read_text())
    assert recovery["reaped_attempt_ids"] == [attempt_id]
    assert store.observe(handle).recovery_required
    assert json.loads(store.status_path(run_id).read_text())["result_snapshot_state"] == "complete"
    frozen_status = app.status(run_id=run_id)
    assert frozen_status["result_source"] == "frozen_run_snapshot"
    assert frozen_status["phases"][0]["trials"]["RUNNING"] == 1
    assert runner_cleanup.call_count == (0 if earlier_boot else 1)
    trial_cleanup.assert_called_once()

    retry = recover()

    assert retry.exit_code == 0, retry.output
    assert "Finalized stored terminal result snapshot" in retry.output
    assert runner_cleanup.call_count == (0 if earlier_boot else 1)
    trial_cleanup.assert_called_once()
    assert snapshot.call_count == 2
    assert [set(call.kwargs["confirmed_attempt_ids"]) for call in snapshot.call_args_list] == [
        {attempt_id},
        {attempt_id},
    ]
    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["result_snapshot_state"] == "complete"
    phase = terminal["result_snapshot"]["status"]["phases"][0]
    assert phase["trials"]["RUNNING"] == 0
    assert phase["trials"]["INTERRUPTED"] == 1
    assert phase["generation_trials"]["RUNNING"] == 0
    assert phase["generation_trials"]["INTERRUPTED"] == 1
    assert not store.observe(handle).recovery_required
    recovered_status = app.status(run_id=run_id)["phases"][0]
    # An interrupted trial is not finished, so it spends no budget: it reruns.
    assert recovered_status["finished_trials_this_run"] == 0
    assert recovered_status["finished_trials_before_run"] == 0
    assert recovered_status["target_already_satisfied"] is False

    final_status = store.status_path(run_id).read_bytes()

    def forbid_redundant_finalization(*_args: object, **_kwargs: object) -> dict:
        raise AssertionError("completed recovery must not finalize again")

    with monkeypatch.context() as patch:
        patch.setattr(
            "phasesweep.mcp.recovery.finalize_result_snapshot", forbid_redundant_finalization
        )
        repeat = recover()

    assert repeat.exit_code == 0, repeat.output
    assert "No cleanup uncertainty or terminal result repair" in repeat.output
    assert store.status_path(run_id).read_bytes() == final_status
    assert not store.observe(handle).recovery_required


@pytest.mark.parametrize(
    ("snapshot_suffix", "terminal_without_evidence", "expected_message"),
    [
        pytest.param(
            b"",
            True,
            "found no trial-level cleanup evidence",
            id="terminal-uncertainty-without-trial-evidence",
        ),
        pytest.param(
            b"\n# drifted\n",
            False,
            "run snapshot hash mismatch",
            id="snapshot-hash-mismatch",
        ),
        pytest.param(None, False, "is unusable: No such file or directory", id="snapshot-missing"),
    ],
)
def test_operator_recovery_refuses_unverifiable_run(
    tmp_path: Path,
    snapshot_suffix: bytes | None,
    terminal_without_evidence: bool,
    expected_message: str,
) -> None:
    """Recovery refuses missing cleanup evidence and altered launch snapshots."""
    config, _app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-unverifiable-recovery"
    handle = make_dead_run_handle(
        run_id=run_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        config_path=str(config),
    )
    store.create(handle)
    claim_run_generation(handle)
    if snapshot_suffix is not None:
        store.config_snapshot_path(run_id).write_bytes(config.read_bytes() + snapshot_suffix)
    if terminal_without_evidence:
        write_unsafe_cleanup_status(store, run_id)
    else:
        store.mark_cleanup_uncertain(handle)

    result = recover_run_cli(registry.state_dir, run_id, confirm=True)

    assert result.exit_code != 0
    assert expected_message in result.output
    if not terminal_without_evidence:
        assert "restore the files and permissions identified in the error" in result.output
        assert "experiment tree" not in result.output
    assert not store.cleanup_recovery_path(run_id).exists()
    assert store.observe(handle).state == "running"
    if not terminal_without_evidence:
        assert store.cleanup_uncertain_path(run_id).is_file()
