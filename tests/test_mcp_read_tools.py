"""MCP server status, winners, and snapshot reads through tools. Logic that does not need a real detached runner."""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import ExperimentLockBusyError
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import _artifact_root_binding_path, _experiment_dir
from phasesweep.engine.read import PhaseWinnerView, StatusCapture, read_result
from phasesweep.engine.run import run_experiment
from phasesweep.formats import ARTIFACT_ROOT_BINDING_SCHEMA_VERSION
from phasesweep.mcp.errors import (
    CatalogEntryInvalidError,
    CatalogError,
    McpToolError,
    NeverRunError,
    OutsideSweepCancelRefusedError,
    PermissionDeniedError,
    RunsUnderAnotherRootError,
)
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunHandle, RunStore, TerminalStatus, ends_like_minted_run_id
from phasesweep.mcp.server import (
    AwaitRunResult,
    GetLatestRunResult,
    GetRunResultsResult,
    GetRunStatusResult,
)
from phasesweep.mcp.snapshots import (
    capture_result_snapshot,
)
from phasesweep.mcp.tools import PhaseSweepMCP
from tests.conftest import (
    isolated_module_build,
    write_constant_trainer,
    write_experiment_config,
)
from tests.ledger_fixtures import readonly_tree
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
    drift_experiment,
    make_mcp_app,
    patch_popen_capture,
    runner_argv,
    runner_main,
    side_effect_app,
    stage_dead_run,
    stage_run,
    write_mcp_catalog,
    write_run_status,
    write_srv_catalog,
    write_srv_config,
)
from tests.recovery_helpers import stale_trial_rerun_config


def _publication_config(tmp_path: Path, journal: Path | None) -> tuple[Path, Experiment, Path]:
    """Write the trainer and config shared by CLI and MCP publications."""
    trainer = write_constant_trainer(tmp_path)
    experiment = drift_experiment(tmp_path, trainer)
    if journal is not None:
        experiment = experiment.model_copy(update={"storage": f"journal:///{journal}"})
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    return trainer, experiment, config


def _record_published_run_snapshot(
    tmp_path: Path, *, journal: Path | None = None
) -> tuple[str, Path, Path, Path]:
    """Publish one generation whose id also has a completed MCP run snapshot, its journal at ``journal`` when given."""
    trainer, experiment, config = _publication_config(tmp_path, journal)
    catalog = write_srv_catalog(tmp_path, config)
    _app, registry, store = make_mcp_app(catalog)
    run_id = "srv-frozen-result"
    stage_dead_run(store, run_id, config, registry.get("srv").id, cleanup_uncertain=False)
    run_experiment(experiment, generation_id=run_id)
    write_run_status(
        store,
        run_id,
        returncode=0,
        error_class=None,
        cleanup_confirmed=True,
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(experiment, generation_id=run_id),
    )
    return run_id, trainer, config, catalog


def test_run_status_and_results_count_the_results_that_reran_an_interrupted_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase whose winner reran an interrupted trial counts that rerun in the frozen status and results."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    experiment, config = stale_trial_rerun_config(tmp_path, name="srv")
    app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    run_id = "srv-rerun-winner"
    stage_dead_run(store, run_id, config, registry.get("srv").id, cleanup_uncertain=False)
    run_experiment(experiment, generation_id=run_id)
    write_run_status(
        store,
        run_id,
        returncode=0,
        error_class=None,
        cleanup_confirmed=True,
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(experiment, generation_id=run_id),
    )

    (phase,) = GetRunStatusResult.model_validate(app.status(run_id=run_id)).phases
    (winner,) = GetRunResultsResult.model_validate(app.winners(run_id=run_id)).phases

    assert (phase.interrupted_reruns, phase.interrupted_reruns_earlier_attempt) == (1, 0)
    assert winner.winner_source.trial_number == 1
    assert (
        winner.interrupted_reruns,
        winner.interrupted_reruns_earlier_attempt,
        winner.winner_interrupted_rerun,
    ) == (1, 0, True)


PublishedRunTerminal = tuple[PhaseSweepMCP, Registry, RunStore, RunHandle, TerminalStatus]


@pytest.fixture(scope="module")
def _shared_published_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Path, str, Path]]:
    """Publish the one-trial ``srv`` run once per module (per xdist worker) for tests that only read it.

    :param pytest.TempPathFactory tmp_path_factory: Source of the module's shared directory.
    :return Iterator[tuple[Path, str, Path]]: Shared tree, run id and cataloged config.
    """
    root = tmp_path_factory.mktemp("published-run")
    tree = root / "tree"
    tree.mkdir()
    with isolated_module_build(root / "env"):
        run_id, _trainer, config, _catalog = _record_published_run_snapshot(tree)
    with readonly_tree(tree):
        yield tree, run_id, config


@pytest.fixture
def published_run(
    _shared_published_run: tuple[Path, str, Path], tmp_path: Path
) -> Iterator[PublishedRunTerminal]:
    """Serve the shared published run from a private copy of its MCP state, through a restarted app.

    The test may rewrite its run's status and state files; the published tree,
    ledger and config stay shared and must stay unchanged, which the guard
    checks after every test.

    :param tuple[Path, str, Path] _shared_published_run: Shared tree, run id and cataloged config.
    :param Path tmp_path: Per-test directory receiving the state copy and catalog.
    :return Iterator[PublishedRunTerminal]: App, registry, store, run handle and terminal record.
    """
    tree, run_id, config = _shared_published_run
    reader = tmp_path / "published-run"
    reader.mkdir()
    shutil.copytree(tree / "state", reader / "state")
    with readonly_tree(tree):
        app, registry, store = make_mcp_app(write_srv_catalog(reader, config))
        handle = store.get(run_id)
        assert handle is not None
        terminal = store.recorded_terminal_status(handle)
        assert terminal is not None
        yield app, registry, store, handle, terminal


@pytest.mark.parametrize("snapshot_unavailable", [False, True], ids=["known-empty", "unavailable"])
def test_run_status_distinguishes_unknown_trial_counts_from_known_zero(
    tmp_path: Path, snapshot_unavailable: bool
) -> None:
    """Unavailable terminal results expose unknown counts; an empty live study exposes zero."""
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-count-availability"
    if snapshot_unavailable:
        stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False)
        write_run_status(
            store,
            run_id,
            returncode=1,
            error_class="RuntimeError",
            result_snapshot_state="failed",
        )
    else:
        stage_run(store, run_id, config, "srv")

    phase = GetRunStatusResult.model_validate(app.status(run_id=run_id)).phases[0]

    assert phase.target_finished_trials == registry.get("srv").experiment.phases[0].n_trials
    assert phase.trial_data_available is not snapshot_unavailable
    counts = (
        phase.finished_trials_total,
        phase.finished_trials_before_run,
        phase.attempts_this_run,
        phase.finished_trials_this_run,
    )
    if snapshot_unavailable:
        assert phase.trials is None
        assert counts == (None,) * len(counts)
        assert (phase.remaining_trials, phase.target_already_satisfied) == (None, None)
    else:
        assert phase.trials and set(phase.trials.values()) == {0}
        assert counts == (0,) * len(counts)
        assert phase.remaining_trials == phase.target_finished_trials
        assert phase.target_already_satisfied is False


def test_run_results_carry_path_free_confound_verdicts(
    published_run: PublishedRunTerminal,
) -> None:
    """Agents get every verdict and its counts; operator evidence stays in winner.yaml."""
    app, _registry, _store, handle, _terminal = published_run

    payload = app.winners(run_id=handle.run_id)
    confound = GetRunResultsResult.model_validate(payload).phases[0].confound

    assert confound.evaluation_point.verdict == "n/a"
    assert confound.survivorship.ranked >= 1
    rendered = json.dumps(payload["phases"][0]["confound"])
    assert "reason" not in rendered
    assert "detail" not in rendered


def test_run_status_says_a_phase_with_no_trials_waits_to_re_read_its_kept_evidence(
    tmp_path: Path,
) -> None:
    """After a goal flip the phase counts nothing yet, and status says how many finished trials the next run re-reads."""
    trainer = write_constant_trainer(tmp_path)
    run_experiment(drift_experiment(tmp_path, trainer))
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, drift_experiment(tmp_path, trainer, goal="maximize"))
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    stage_run(store, "srv-after-goal-flip", config, "srv")

    phase = GetRunStatusResult.model_validate(app.status(run_id="srv-after-goal-flip")).phases[0]

    assert phase.finished_trials_total == 0
    assert phase.reread_pending is not None
    assert phase.reread_pending.finished_trials == 1


def test_an_unusable_publication_is_the_failure_of_a_run_that_has_none(
    published_run: PublishedRunTerminal,
) -> None:
    """A run with no failure of its own over a damaged publication reports that publication, with winners withheld."""
    app, _registry, store, handle, complete = published_run
    snapshot = json.loads(json.dumps(complete["result_snapshot"]))
    snapshot["status"]["publication_integrity"] = "failed"
    write_run_status(store, **{**complete, "result_snapshot": snapshot})

    results = app.winners(handle.run_id)

    assert (results["winner_count"], results["phases"]) == (0, [])
    for failure in (results["failure"], app.status(handle.run_id)["run"]["failure"]):
        assert (failure["code"], failure["retryable"]) == ("publication_corrupt", False)


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["metric", "phase-name", "append"])
def test_published_results_keep_their_own_semantics_after_a_config_edit(
    tmp_path: Path, edit: str
) -> None:
    """Frozen results keep the metric and phases they were produced under, and match a config that only gained a phase after them."""
    run_id, trainer, config, catalog = _record_published_run_snapshot(tmp_path)
    if edit == "metric":
        edited = drift_experiment(tmp_path, trainer, metric_name="y", goal="maximize")
    elif edit == "phase-name":
        edited = drift_experiment(tmp_path, trainer, phase_name="q")
    else:
        edited = drift_experiment(tmp_path, trainer)
        extra = Phase(name="next", n_trials=1, gpu_policy="none")
        edited = edited.model_copy(update={"phases": [*edited.phases, extra]})
    write_experiment_config(config, edited)
    app, _registry, _store = make_mcp_app(catalog)

    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    for read in (status, results):
        assert read.result_source == "frozen_run_snapshot"
        assert (read.metric.name, read.metric.goal) == ("x", "minimize")
        assert [phase.phase for phase in read.phases] == ["p"]
        assert read.published_config_matches_current is (edit == "append")
    assert results.all_phases_have_winners is True


def test_run_scoped_read_rereads_pending_snapshot_after_runner_exit(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runner's final write during its exit probe remains readable."""
    app, _registry, store, handle, complete = published_run
    write_run_status(store, **{**complete, "result_snapshot_state": "pending"})
    finalized = False

    def finish_before_reporting_exit(_handle: RunHandle, **_view: object) -> bool:
        nonlocal finalized
        assert not finalized
        finalized = True
        write_run_status(store, **complete)
        return False

    monkeypatch.setattr(store, "runner_may_be_alive", finish_before_reporting_exit)

    payload = app.winners(handle.run_id)

    assert finalized
    assert payload["result_source"] == "frozen_run_snapshot"
    assert payload["winner_count"] == 1


@pytest.mark.parametrize("ending", ["finishes", "dies"])
def test_run_scoped_live_read_follows_a_runner_that_ends_during_it(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """Prefer a frozen result when the runner stops, or its current generation when it dies."""
    app, _registry, store, handle, complete = published_run
    if ending == "finishes":
        write_run_status(store, **{**complete, "result_snapshot_state": "pending"})
    else:
        store.status_path(handle.run_id).unlink()
    runner_live = True
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: runner_live)
    monkeypatch.setattr(
        "phasesweep.mcp.runs.is_same_live_process", lambda _pid, _starttime: runner_live
    )

    def end_during_live_read(
        experiment: Experiment, **kwargs: object
    ) -> tuple[StatusCapture, list[PhaseWinnerView]]:
        nonlocal runner_live
        result = read_result(experiment, **kwargs)
        if ending == "finishes":
            write_run_status(store, **complete)
        else:
            runner_live = False
        return result

    monkeypatch.setattr("phasesweep.mcp.tools.read_result", end_during_live_read)

    payload = app.winners(handle.run_id)

    if ending == "finishes":
        assert payload["result_source"] == "frozen_run_snapshot"
        assert payload["winner_count"] == 1
    else:
        assert payload["result_source"] == "current_shared_study"
        assert payload["winner_count"] == 1
        assert payload["failure"]["code"] == "result_snapshot_unavailable"


def test_latest_run_and_visibility_follow_the_launch_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pointing a catalog ID at another workdir transfers neither its runs nor their visible winners to the fresh experiment."""
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path)).model_copy(
        update={"storage": "auto"}
    )
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    app, _, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow={"launch": True}, visible_params="all")
    )
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    assert runner_main(runner_argv(store, run_id), cwd=tmp_path) == 0
    assert app.latest_run("srv")["run"]["run_id"] == run_id
    assert app.winners(run_id)["phases"][0]["params"]["lr"] != "<redacted>"

    write_experiment_config(
        config, experiment.model_copy(update={"workdir": str(tmp_path / "elsewhere")})
    )

    # The ID has run, so no read calls it never run; each says where its runs are.
    for read in (app.latest_run, app.status, app.winners, app.cancel):
        with pytest.raises(RunsUnderAnotherRootError) as moved:
            read("srv")
        assert repr(run_id) in str(moved.value)
        assert str(tmp_path) not in str(moved.value)
    result = GetRunResultsResult.model_validate(app.winners(run_id))
    assert result.phases[0].params == {"lr": "<redacted>"}


@pytest.mark.parametrize(
    ("launch_policy", "current_policy", "visible"),
    [
        pytest.param("none", "all", (), id="later-loosening-cannot-reveal"),
        pytest.param("all", ["lr"], ("lr",), id="current-allowlist-restricts"),
    ],
)
@pytest.mark.integration
def test_run_winner_visibility_intersects_launch_and_restarted_catalog_policy(
    tmp_path: Path, launch_policy: object, current_policy: object, visible: tuple[str, ...]
) -> None:
    """A run's winner shows only the parameters both its launch and the current catalog permit, read by run or by experiment id."""
    phase = Phase(
        name="p",
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
        search_space={
            "lr": IntParam(type="int", low=1, high=2),
            "depth": IntParam(type="int", low=3, high=4),
        },
    )
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path), phases=[phase])
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    catalog = write_srv_catalog(tmp_path, config, visible_params=launch_policy)
    launch_registry = Registry.load(catalog)
    store = RunStore(launch_registry.state_dir)
    reg = launch_registry.get("srv")
    run_id = store.new_run_id(reg.id)
    stage_run(store, run_id, config, reg.id, visible_params_at_launch=reg.visible_params)
    assert runner_main(runner_argv(store, run_id), cwd=tmp_path) == 0
    (published,) = read_result(experiment)[1]
    assert set(published.params) == {"lr", "depth"}

    write_srv_catalog(tmp_path, config, visible_params=current_policy)
    restarted = PhaseSweepMCP(Registry.load(catalog), store)

    for reference in (run_id, "srv"):
        assert restarted.winners(run_id=reference)["phases"][0]["params"] == {
            name: value if name in visible else "<redacted>"
            for name, value in published.params.items()
        }
        explicit = restarted.winners(run_id=reference, published_generation_id=run_id)
        assert explicit["phases"][0]["params"] == {
            name: value if name in visible else "<redacted>"
            for name, value in published.params.items()
        }


def test_visibility_can_change_during_a_result_read(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reload the catalog after reading a result, before projecting the visible parameters."""
    app, registry, store, handle, complete = published_run
    config = Path(handle.config_path)
    root = registry.catalog_path.parent
    write_srv_catalog(root, config, visible_params="all")
    run_id = "srv-visibility-replay"
    stage_run(store, run_id, config, handle.experiment_id, visible_params_at_launch="all")
    write_run_status(
        store,
        run_id,
        returncode=0,
        result_snapshot_state="complete",
        result_snapshot=complete["result_snapshot"],
    )
    assert (
        GetRunResultsResult.model_validate(app.winners(run_id)).phases[0].params["lr"]
        != "<redacted>"
    )

    def revoke_during_comparison(*args: object, **kwargs: object) -> bool:
        write_srv_catalog(root, config, visible_params="none")
        app.list_experiments()
        return True

    monkeypatch.setattr("phasesweep.engine.read._recorded_config_matches", revoke_during_comparison)
    winner = GetRunResultsResult.model_validate(app.winners(run_id)).phases[0]
    assert winner.params == {"lr": "<redacted>"}


@pytest.mark.integration
@pytest.mark.parametrize("alias", ["workdir", "journal"])
def test_repointed_workdir_cannot_borrow_another_id_visibility(tmp_path: Path, alias: str) -> None:
    """A running server rechecks both namespaces even when neither YAML file changed."""
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path)).model_copy(
        update={"storage": "auto"}
    )
    run_experiment(experiment)
    link = tmp_path / "other"
    target = tmp_path / "fresh"
    target.mkdir()
    link.symlink_to(target, target_is_directory=True)
    other = experiment.model_copy(update={"workdir": str(link)})
    catalog = write_mcp_catalog(
        tmp_path,
        {
            "private": write_experiment_config(tmp_path / "private.yaml", experiment),
            "public": write_experiment_config(tmp_path / "public.yaml", other),
        },
        visible_params={"private": "none", "public": "all"},
    )
    app, _, _ = make_mcp_app(catalog)
    assert app.latest_run("public")["found"] is False
    if alias == "journal":
        link = _experiment_dir(other) / "study.journal"
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(_experiment_dir(experiment) / "study.journal")
    else:
        link.unlink()
        link.symlink_to(_experiment_dir(experiment).parent, target_is_directory=True)
    with pytest.raises(CatalogEntryInvalidError):
        app.winners("public")
    private = GetRunResultsResult.model_validate(app.winners("private"))
    assert private.catalog_status.stale
    assert private.phases[0].params == {"lr": "<redacted>"}
    link.unlink()
    if alias == "workdir":
        link.symlink_to(target, target_is_directory=True)
    assert not GetLatestRunResult.model_validate(app.latest_run("public")).catalog_status.stale


def _cli_sweep(tmp_path: Path, *, journal: Path | None = None) -> tuple[PhaseSweepMCP, Experiment]:
    """Publish ``srv`` as ``phasesweep run`` does, with no MCP run record, and serve its catalog.

    :param Path tmp_path: Directory receiving the trainer, config, ledger and state.
    :param Path | None journal: Explicit journal path when testing a separate volume.
    :return tuple[PhaseSweepMCP, Experiment]: The server and the cataloged experiment.
    """
    _, experiment, config = _publication_config(tmp_path, journal)
    run_experiment(experiment)
    app, _registry, _store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    return app, experiment


def _top_up(experiment: Experiment) -> None:
    """Run ``experiment`` with one more trial than its config asks for, as a later CLI sweep does."""
    (phase,) = experiment.phases
    more = phase.model_copy(update={"n_trials": phase.n_trials + 1})
    run_experiment(experiment.model_copy(update={"phases": [more]}))


def test_a_published_cli_sweep_reads_as_its_experiment_ids_run(tmp_path: Path) -> None:
    """The newest activity is a CLI sweep, so its experiment id is the run id, and it reads as published."""
    app, experiment = _cli_sweep(tmp_path)

    latest = app.latest_run("srv")
    status = GetRunStatusResult.model_validate(app.status(run_id="srv"))
    results = GetRunResultsResult.model_validate(app.winners(run_id="srv"))

    assert latest["found"] is True
    assert latest["run"] == {
        "run_id": "srv",
        "state": "succeeded",
        "started_at": None,
        "recovery_required": False,
        "failure": None,
    }
    assert (status.run.state, status.run_wrote_generation, status.is_published) == (
        "succeeded",
        True,
        True,
    )
    assert status.phases[0].finished_trials_total == 1
    assert results.all_phases_have_winners and results.published_config_matches_current is True
    assert results.failure is None

    wider, _registry, _store = make_mcp_app(
        write_srv_catalog(tmp_path, tmp_path / "srv.yaml", visible_params="all")
    )
    (published,) = read_result(experiment)[1]
    assert wider.winners(run_id="srv")["phases"][0]["params"] == published.params


def test_experiment_id_reads_refuse_another_artifact_root_format(tmp_path: Path) -> None:
    """Every experiment-ID read refuses an unsupported tree before reading its published generation."""
    app, experiment = _cli_sweep(tmp_path)
    binding_path = _artifact_root_binding_path(experiment)
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    binding["schema_version"] = ARTIFACT_ROOT_BINDING_SCHEMA_VERSION - 1
    binding_path.write_text(json.dumps(binding) + "\n", encoding="utf-8")

    for tool, id_key in (
        ("get_latest_run", "experiment_id"),
        ("get_run_status", "run_id"),
        ("get_run_results", "run_id"),
        ("await_run", "run_id"),
    ):
        response = call_mcp_tool(app, tool, {id_key: "srv"})
        assert response.isError, tool
        assert "`phasesweep status CONFIG` says why" in str(response.content), tool
        assert str(tmp_path) not in str(response.content), tool


def _unmount_and_check_latest(app: PhaseSweepMCP, volume: Path, run_id: str) -> None:
    """Disconnect the journal volume and query the last successful run by experiment ID."""
    volume.rename(volume.with_name("unmounted"))
    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None and (latest.run_id, latest.state) == (run_id, "succeeded")


def test_experiment_id_reads_and_launch_refuse_a_journal_that_cannot_be_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweep whose explicit journal lies on a drive that is not mounted is refused by every read of its trials rather than read as holding none, and its launch is refused before spawning or creating anything there."""
    volume = tmp_path / "volume"
    app, _ = _cli_sweep(tmp_path, journal=volume / "ledgers" / "drift.journal")
    spawned = patch_popen_capture(monkeypatch)

    _unmount_and_check_latest(app, volume, "srv")
    for tool, id_key in (
        ("get_run_status", "run_id"),
        ("get_run_results", "run_id"),
        ("await_run", "run_id"),
        ("launch_run", "experiment_id"),
    ):
        response = call_mcp_tool(app, tool, {id_key: "srv"})
        assert response.isError, tool
        assert str(tmp_path) not in str(response.content), tool
    assert not spawned
    assert not volume.exists()


def test_a_finished_mcp_run_reads_by_experiment_id_from_its_snapshot_while_its_journal_is_unreachable(
    tmp_path: Path,
) -> None:
    """A finished MCP run whose journal lies on a drive that is then unplugged still answers by experiment id, from its frozen snapshot."""
    volume = tmp_path / "volume"
    run_id, _trainer, _config, catalog = _record_published_run_snapshot(
        tmp_path, journal=volume / "ledgers" / "drift.journal"
    )
    app, _registry, _store = make_mcp_app(catalog)

    _unmount_and_check_latest(app, volume, run_id)
    status = GetRunStatusResult.model_validate(app.status(run_id="srv"))
    results = GetRunResultsResult.model_validate(app.winners(run_id="srv"))

    assert (status.run.run_id, status.result_source) == (run_id, "frozen_run_snapshot")
    assert status.phases[0].finished_trials_total == 1
    assert (results.run_id, results.result_source) == (run_id, "frozen_run_snapshot")
    assert results.all_phases_have_winners
    assert not volume.exists()


def test_a_running_cli_sweep_reads_as_running_and_await_run_follows_it(tmp_path: Path) -> None:
    """A held experiment lock is a running sweep, as CLI status reads it."""
    app, experiment = _cli_sweep(tmp_path)

    with _experiment_lock(experiment):
        latest = app.latest_run("srv")
        waited = AwaitRunResult.model_validate(asyncio.run(app.await_run("srv", timeout_seconds=0)))

    assert latest["run"]["run_id"] == "srv" and latest["run"]["state"] == "running"
    assert (waited.run.state, waited.reason, waited.run.failure) == ("running", "timeout", None)


@pytest.mark.parametrize(
    ("error_class", "run_state", "code", "retryable"),
    [
        ("PhaseSweepShutdown", "cancelled", "cancelled", True),
        ("PhaseTimeoutError", "failed", "timeout", True),
        ("BudgetBelowOneTrialError", "failed", "timeout", False),
        ("PhaseTrialsFailedError", "failed", "run_stopped", False),
        (None, "failed", "run_stopped", True),
    ],
    ids=["signal", "timeout", "budget-below-one-trial", "error", "killed"],
)
def test_a_stopped_cli_sweep_says_how_it_ended(
    tmp_path: Path, error_class: str | None, run_state: str, code: str, retryable: bool
) -> None:
    """After a signal, a time limit or a kill the same launch continues the sweep; after any other error it does not."""
    app, experiment = _cli_sweep(tmp_path)
    generation = InvocationGeneration(
        experiment, requested_id=None, from_phase=None, config_file=None
    )
    generation.claim()
    if error_class is not None:
        generation.record_failure(error_class)

    run = GetRunStatusResult.model_validate(app.status(run_id="srv")).run

    assert run.state == run_state and run.failure is not None
    assert (run.failure.code, run.failure.retryable) == (code, retryable)
    if error_class == "PhaseTimeoutError":
        assert "if the trainer can resume" in run.failure.remediation
        assert "raise the limit" in run.failure.remediation


def test_a_cli_sweep_after_an_mcp_run_is_the_latest_and_the_run_keeps_its_snapshot(
    tmp_path: Path,
) -> None:
    """An experiment id names the MCP run it last had until a CLI sweep claims a later generation, and the run keeps its own snapshot."""
    run_id, trainer, _config, catalog = _record_published_run_snapshot(tmp_path)
    app, _registry, _store = make_mcp_app(catalog)

    assert app.latest_run("srv")["run"]["run_id"] == run_id
    status = app.status(run_id="srv")
    assert (status["run"]["run_id"], status["result_source"]) == (run_id, "frozen_run_snapshot")
    assert app.winners(run_id="srv")["run_id"] == run_id
    # The catalog entry allows no cancellation, which only a run's own handle is asked.
    with pytest.raises(PermissionDeniedError):
        app.cancel("srv")

    with _experiment_lock(drift_experiment(tmp_path, trainer)):
        running = app.latest_run("srv")["run"]
    assert (running["run_id"], running["state"]) == ("srv", "running")

    _top_up(drift_experiment(tmp_path, trainer))

    assert app.latest_run("srv")["run"]["run_id"] == "srv"
    assert app.status(run_id=run_id)["result_source"] == "frozen_run_snapshot"
    current = app.winners("srv")["published_generation_id"]
    assert isinstance(current, str) and current != run_id
    with pytest.raises(McpToolError, match="did not report that publication"):
        app.winners(run_id, published_generation_id=current)
    with pytest.raises(McpToolError, match="no longer the experiment"):
        app.winners("srv", published_generation_id=run_id)


def _launch_after_cli_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[PhaseSweepMCP, Experiment, RunStore, RunHandle]:
    """Publish ``srv`` with a CLI sweep, then launch it through the server with a stub spawn.

    :param Path tmp_path: Directory receiving the trainer, config, ledger and state.
    :param pytest.MonkeyPatch monkeypatch: Replaces the runner spawn for the launch alone.
    :return tuple[PhaseSweepMCP, Experiment, RunStore, RunHandle]: The server, the cataloged
        experiment, the run store and the launched run's handle.
    """
    app, experiment = _cli_sweep(tmp_path)
    store = RunStore(tmp_path / "state")
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    handle = store.get(run_id)
    assert handle is not None
    return app, experiment, store, handle


def test_an_mcp_launch_refused_before_a_generation_stays_newer_than_the_cli_sweep_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch the runner refuses before claiming a generation is the newest activity over the CLI sweep it followed, until a later CLI sweep claims one."""
    app, experiment, store, handle = _launch_after_cli_sweep(tmp_path, monkeypatch)
    with _experiment_lock(experiment), pytest.raises(ExperimentLockBusyError):
        runner_main(runner_argv(store, handle.run_id), cwd=tmp_path)

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None and latest.failure is not None
    assert (latest.run_id, latest.state, latest.failure.code, latest.failure.retryable) == (
        handle.run_id,
        "failed",
        "experiment_busy",
        True,
    )
    result = app.winners(handle.run_id)
    assert result["represented_generation_id"] is None
    published = result["published_generation_id"]
    assert isinstance(published, str)
    assert app.winners(handle.run_id, published_generation_id=published)["winner_count"] == 1

    _top_up(experiment)
    assert app.latest_run("srv")["run"]["run_id"] == "srv"


@pytest.mark.parametrize("claimed", [False, True], ids=["before-claim", "after-claim"])
def test_a_later_cli_generation_supersedes_a_killed_mcp_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claimed: bool
) -> None:
    """A killed runner can point to the standing publication until a later CLI sweep supersedes it."""
    app, experiment, store, handle = _launch_after_cli_sweep(tmp_path, monkeypatch)
    assert handle.pid_starttime is not None
    store.update(replace(handle, pid_starttime=handle.pid_starttime + 1))
    if claimed:
        InvocationGeneration(
            experiment, requested_id=handle.run_id, from_phase=None, config_file=None
        ).claim()

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None
    assert (latest.run_id, latest.state, latest.recovery_required) == (
        handle.run_id,
        "failed",
        False,
    )

    published = handle.prior_generation_id
    assert published is not None
    for reference in ("srv", handle.run_id):
        assert app.status(reference)["published_generation_id"] == published
        assert app.winners(reference)["published_generation_id"] == published
        assert app.winners(reference, published_generation_id=published)["winner_count"] == 1

    _top_up(experiment)

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None
    assert (latest.run_id, latest.state, latest.recovery_required) == ("srv", "succeeded", False)
    old = app.winners(handle.run_id)
    assert old["result_source"] == "terminal_snapshot_unavailable"
    assert old["winner_count"] == 0
    assert old["published_generation_id"] is None


def test_an_experiment_that_never_ran_has_no_run_and_no_sweep_to_read(tmp_path: Path) -> None:
    """With no MCP run and no generation, even beside a released lock, latest finds nothing and a read or cancel refuses."""
    app, registry, _store = make_mcp_app(write_srv_catalog(tmp_path, write_srv_config(tmp_path)))
    with _experiment_lock(registry.get("srv").experiment):
        pass

    assert app.latest_run("srv")["found"] is False
    for tool in (app.status, app.cancel):
        with pytest.raises(NeverRunError):
            tool("srv")


def test_cancel_refuses_a_cli_sweep_and_a_catalog_id_never_reads_as_a_run_id(
    tmp_path: Path,
) -> None:
    """The server cannot stop a sweep it did not start, and no catalog id can equal a minted run id."""
    app, experiment = _cli_sweep(tmp_path)

    with _experiment_lock(experiment), pytest.raises(OutsideSweepCancelRefusedError):
        app.cancel("srv")
    assert ends_like_minted_run_id(RunStore.new_run_id("srv"))
    lookalike = write_mcp_catalog(
        tmp_path, {f"srv-{'0' * 32}": tmp_path / "srv.yaml"}, filename="lookalike.yaml"
    )
    with pytest.raises(CatalogError, match="32 hex digits"):
        Registry.load(lookalike)
