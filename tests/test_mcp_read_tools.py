"""MCP server status, winners, and snapshot reads through tools. Logic that does not need a real detached runner."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import shutil
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep.config.common import VisibleParamsPolicy
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import ExperimentLockBusyError, PhaseTrialsFailedError
from phasesweep.engine.fingerprints import _recorded_config_matches
from phasesweep.engine.generation import InvocationGeneration, _write_generation_state
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _artifact_root_binding_path,
    _experiment_dir,
    _generation_config_snapshot_path,
    _generation_summary_path,
    _last_successful_generation_path,
)
from phasesweep.engine.read import (
    GenerationSelection,
    PhaseWinnerView,
    StatusCapture,
    _read_generation_selection,
    read_result,
    read_winners,
)
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import (
    STUDY_SCHEMA_ATTR,
)
from phasesweep.errors import PhaseSweepError
from phasesweep.formats import ARTIFACT_ROOT_BINDING_SCHEMA_VERSION, STUDY_SCHEMA_VERSION
from phasesweep.mcp.errors import (
    NEW_RUN_RESUMES,
    CatalogEntryInvalidError,
    CatalogError,
    NeverRunError,
    OutsideSweepCancelRefusedError,
    PermissionDeniedError,
    RunPersistentStateUnavailableError,
    RunSnapshotUnavailableError,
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
from phasesweep.mcp.tool_names import TOOL_LIST_EXPERIMENTS
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.json import JsonObject
from phasesweep.tracking import mlflow as worker
from phasesweep.tracking import session
from phasesweep.tracking.mlflow import OperationUnavailableError
from tests.conftest import (
    isolated_module_build,
    make_experiment,
    phase_study,
    write_constant_trainer,
    write_experiment_config,
)
from tests.ledger_fixtures import readonly_tree
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
    drift_experiment,
    earlier_boot_id,
    make_mcp_app,
    make_run_handle,
    patch_popen_capture,
    run_claimed_runner,
    runner_argv,
    runner_main,
    side_effect_app,
    stage_dead_run,
    stage_live_run,
    write_mcp_catalog,
    write_run_status,
    write_srv_catalog,
    write_srv_config,
)
from tests.recovery_helpers import stale_trial_rerun_config
from tests.tracking_helpers import remote_mlflow_example


def _record_published_run_snapshot(
    tmp_path: Path,
    *,
    extractor: object | None = None,
    journal: Path | None = None,
) -> tuple[str, Path, Path, Path]:
    """Publish one generation whose id also has a completed MCP run snapshot, its journal at ``journal`` when given."""
    trainer = write_constant_trainer(tmp_path)
    config = tmp_path / "srv.yaml"
    experiment = drift_experiment(tmp_path, trainer, extractor=extractor)
    if journal is not None:
        experiment = experiment.model_copy(update={"storage": f"journal:///{journal}"})
    write_experiment_config(config, experiment)
    catalog = write_srv_catalog(tmp_path, config)
    _app, registry, store = make_mcp_app(catalog)
    reg = registry.get("srv")
    run_id = "srv-frozen-result"
    stage_dead_run(store, run_id, config, reg.id, cleanup_uncertain=False)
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
    """A frozen run snapshot of a phase whose winner reran an interrupted trial counts that rerun in status and results, and says the winner is among them."""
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

    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert status.result_source == results.result_source == "frozen_run_snapshot"
    (phase,) = status.phases
    assert (phase.interrupted_reruns, phase.interrupted_reruns_earlier_attempt) == (1, 0)
    (winner,) = results.phases
    assert winner.winner_source.trial_number == 1
    assert (
        winner.interrupted_reruns,
        winner.interrupted_reruns_earlier_attempt,
        winner.winner_interrupted_rerun,
    ) == (1, 0, True)


PublishedRunTerminal = tuple[PhaseSweepMCP, Registry, RunStore, RunHandle, TerminalStatus]


def _restarted_terminal(catalog: Path, run_id: str) -> PublishedRunTerminal:
    """Load the completed terminal record of ``run_id`` through an app restarted on ``catalog``."""
    app, registry, store = make_mcp_app(catalog)
    handle = store.get(run_id)
    assert handle is not None
    terminal = store.recorded_terminal_status(handle)
    assert terminal is not None
    return app, registry, store, handle, terminal


def _published_run_terminal(tmp_path: Path) -> PublishedRunTerminal:
    """Publish a run of its own for a test that damages or edits the published tree, and load its terminal record."""
    run_id, _trainer, _config, catalog = _record_published_run_snapshot(tmp_path)
    return _restarted_terminal(catalog, run_id)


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
        yield _restarted_terminal(write_srv_catalog(reader, config), run_id)


def _read_run_tool(app: PhaseSweepMCP, read_tool: str, run_id: str) -> dict[str, object]:
    """Read one run, using a zero-timeout poll for the asynchronous await tool."""
    if read_tool == "await_run":
        return asyncio.run(app.await_run(run_id, timeout_seconds=0))
    return getattr(app, read_tool)(run_id=run_id)


@pytest.mark.parametrize("read_tool", ["status", "await_run"])
@pytest.mark.parametrize("snapshot_unavailable", [False, True], ids=["known-empty", "unavailable"])
def test_run_status_distinguishes_unknown_trial_counts_from_known_zero(
    tmp_path: Path,
    read_tool: str,
    snapshot_unavailable: bool,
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
        stage_live_run(store, run_id, config, "srv")

    payload = _read_run_tool(app, read_tool, run_id)

    result_type = AwaitRunResult if read_tool == "await_run" else GetRunStatusResult
    result = result_type.model_validate(payload)
    phase = result.phases[0]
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
        assert phase.remaining_trials is None
        assert phase.target_already_satisfied is None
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
    assert confound.evaluation_point.distinct_values is None
    assert confound.survivorship.ranked >= 1
    assert confound.flagged == [
        name
        for name in ("evaluation_point", "survivorship", "tie")
        if getattr(confound, name).verdict == "heterogeneous"
    ]
    rendered = json.dumps(payload["phases"][0]["confound"])
    assert "reason" not in rendered
    assert "detail" not in rendered


@pytest.mark.integration
def test_winners_by_run_id_defaults_to_redacted_params_after_decatalog(
    tmp_path: Path,
) -> None:
    trainer = write_constant_trainer(tmp_path)
    old_exp = drift_experiment(tmp_path, trainer, name="old")
    old_config = tmp_path / "old.yaml"
    write_experiment_config(old_config, old_exp)
    run_id = "old-launched"
    run_experiment(old_exp, generation_id=run_id)
    other_config = write_srv_config(tmp_path, name="other")
    app, _registry, store = make_mcp_app(
        write_mcp_catalog(tmp_path, {"other": other_config}, visible_params={"other": "all"})
    )
    stage_live_run(store, run_id, old_config, "old")

    result = app.winners(run_id=run_id)

    assert result["experiment_id"] == "old"
    assert result["phases"][0]["params"] == {"lr": "<redacted>"}


def test_run_status_says_a_phase_with_no_trials_waits_to_re_read_its_kept_evidence(
    tmp_path: Path,
) -> None:
    """After a goal flip the phase counts nothing yet, and status says the next run re-reads it."""
    trainer = write_constant_trainer(tmp_path)
    measured = drift_experiment(tmp_path, trainer)
    run_experiment(measured)
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, drift_experiment(tmp_path, trainer, goal="maximize"))
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    stage_live_run(store, "srv-after-goal-flip", config, "srv")

    phase = GetRunStatusResult.model_validate(app.status(run_id="srv-after-goal-flip")).phases[0]

    assert measured.phases[0].n_trials == 1
    assert phase.finished_trials_total == 0
    assert phase.reread_pending is not None
    assert phase.reread_pending.finished_trials == 1
    assert phase.reread_pending.statement == (
        "Phase 'p' has not started under the current reading settings (metric.goal changed); "
        "the next run reuses up to 1 finished trial."
    )


@pytest.mark.parametrize("method_name", ["status", "winners", "await_run"])
def test_run_tools_reject_config_snapshot_hash_mismatch(
    tmp_path: Path,
    method_name: str,
) -> None:
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "srv-mismatch"
    snapshot = config.read_bytes()
    store.config_snapshot_path(run_id).write_bytes(snapshot)
    store.create(
        make_run_handle(
            run_id=run_id,
            experiment_id=registry.get("srv").id,
            config_sha256=hashlib.sha256(snapshot + b"\n").hexdigest(),
        )
    )

    with pytest.raises(RunSnapshotUnavailableError, match="its saved config is missing, damaged"):
        if method_name == "await_run":
            asyncio.run(app.await_run(run_id))
        else:
            getattr(app, method_name)(run_id=run_id)


@pytest.mark.parametrize("read_method", ["status", "winners"])
@pytest.mark.parametrize("damage", ["ledger", "snapshot-missing", "snapshot-corrupt"])
@pytest.mark.integration
def test_mcp_run_reads_redact_downgraded_persistent_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_method: str,
    damage: str,
) -> None:
    """Live reads route unreadable persistent state without exposing artifact paths."""
    app, registry, store, handle, complete = _published_run_terminal(tmp_path)
    run_id = handle.run_id
    write_run_status(store, **{**complete, "result_snapshot_state": "pending"})
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: True)

    experiment = registry.get("srv").experiment
    if damage == "ledger":
        study = phase_study(experiment)
        study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION - 1)
    else:
        _last_successful_generation_path(experiment).unlink()
        snapshot = _generation_config_snapshot_path(_experiment_dir(experiment), run_id)
        if damage == "snapshot-missing":
            snapshot.unlink()
        else:
            snapshot.write_text("broken: [", encoding="utf-8")

    with pytest.raises(RunPersistentStateUnavailableError) as excinfo:
        getattr(app, read_method)(run_id)

    assert str(excinfo.value) == (
        f"run {run_id!r} cannot be read; `phasesweep status CONFIG` says why."
    )


@pytest.mark.parametrize("integrity", ["failed", "permission_denied"])
@pytest.mark.integration
def test_mcp_winners_hide_unusable_live_publications(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    integrity: str,
) -> None:
    """A live publication failure or access denial cannot expose stale winners, and a run still running reports no failure for it."""
    run_id, _trainer, write_srv_config, catalog = _record_published_run_snapshot(tmp_path)
    app, _registry, store = make_mcp_app(catalog)
    experiment = app._registry.get("srv").experiment
    store.status_path(run_id).unlink()
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: True)
    if integrity == "failed":
        _generation_summary_path(experiment, run_id).unlink()
    else:
        import phasesweep.engine.read as engine_read
        from phasesweep.engine.publication import PublicationPointer

        monkeypatch.setattr(
            engine_read,
            "_resolve_publication_pointer",
            lambda _experiment: PublicationPointer(
                state="permission_denied",
                generation_id=run_id,
                error="injected publication access denial",
            ),
        )

    results = app.winners(run_id=run_id)
    status = app.status(run_id=run_id)

    assert results["result_source"] == "current_shared_study"
    assert results["publication_integrity"] == integrity
    assert results["winner_count"] == 0
    assert results["phases"] == []
    assert status["run"]["state"] == "running"
    assert results["failure"] is status["run"]["failure"] is None


_PUBLICATION_FAILURES = {
    "failed": (
        {
            "code": "publication_corrupt",
            "stage": "preflight",
            "retryable": False,
        },
        "The experiment's published result is damaged, so no launch can start; "
        "`phasesweep status CONFIG` names the file.",
    ),
    "permission_denied": (
        {
            "code": "publication_unreadable",
            "stage": "preflight",
            "retryable": False,
        },
        "This server cannot read the experiment's published result, so no launch can start.",
    ),
}


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
@pytest.mark.parametrize("integrity", ["failed", "permission_denied"])
def test_unusable_publication_is_the_failure_of_a_run_that_has_none(
    published_run: PublishedRunTerminal,
    integrity: str,
    read_tool: str,
) -> None:
    """A run with no failure of its own over an unusable publication reports that publication, with winners withheld."""
    app, _registry, store, handle, complete = published_run
    snapshot = json.loads(json.dumps(complete["result_snapshot"]))
    snapshot["status"]["publication_integrity"] = integrity
    write_run_status(store, **{**complete, "result_snapshot": snapshot})

    payload = _read_run_tool(app, read_tool, handle.run_id)

    assert payload["publication_integrity"] == integrity
    if read_tool == "winners":
        assert (payload["winner_count"], payload["phases"]) == (0, [])
        failure = payload["failure"]
    else:
        assert payload["run"]["state"] == "succeeded"
        failure = payload["run"]["failure"]
    fields, fact = _PUBLICATION_FAILURES[integrity]
    assert failure == {**fields, "remediation": fact}
    assert app.latest_run("srv")["run"]["failure"] is None


@pytest.mark.parametrize("kind", ["wandb", "json"])
@pytest.mark.integration
def test_restored_reader_frozen_mcp_results_need_no_remote_access(
    tmp_path, monkeypatch, wandb_worker_sdk, kind
):
    from phasesweep.evidence.models import JsonExtractor, WandbExtractor

    wandb_worker_sdk("""
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                return type("Run", (), {"state": "finished", "summary_metrics": {"eval/loss": 0.25}})()
    """)
    run_id, _trainer, write_srv_config, catalog = _record_published_run_snapshot(
        tmp_path,
        extractor=WandbExtractor(
            type="wandb", entity="e", project="p", metric_key="eval/loss", timeout_seconds=5
        )
        if kind == "wandb"
        else JsonExtractor(type="json", path="r.json", key="x"),
    )
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setitem(sys.modules, "wandb.apis.public", None)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    wandb_worker_sdk("raise AssertionError('deleted remote run')")
    app, _registry, _store = make_mcp_app(catalog)
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    assert results.publication_integrity == "ok"
    assert results.winner_count == 1
    assert results.metric.objective_evidence.kind == kind
    assert status.metric == results.metric


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["metric", "append", "prepend", "phase"])
def test_published_results_keep_their_own_metric_after_a_catalog_metric_edit(
    tmp_path: Path,
    edit: str,
) -> None:
    """Frozen results keep their metric and compare the current producing phase prefix."""
    run_id, trainer, config, catalog = _record_published_run_snapshot(tmp_path)
    app, _registry, store = make_mcp_app(catalog)
    baseline_status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    baseline_results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
    assert baseline_results.published_config_matches_current is True
    assert baseline_status.published_config_matches_current is True

    comparison = drift_experiment(tmp_path, trainer)
    extra = Phase(name="next", n_trials=1, gpu_policy="none")
    if edit == "metric":
        comparison = drift_experiment(tmp_path, trainer, metric_name="y", goal="maximize")
    elif edit == "append":
        comparison = comparison.model_copy(update={"phases": [*comparison.phases, extra]})
    elif edit == "prepend":
        comparison = comparison.model_copy(update={"phases": [extra, *comparison.phases]})
    else:
        comparison = comparison.model_copy(
            update={
                "phases": [
                    comparison.phases[0].model_copy(update={"fixed_overrides": {"changed": True}})
                ]
            }
        )
    write_experiment_config(config, comparison)
    if edit == "append":
        handle = store.get(run_id)
        assert handle is not None
        complete = store.recorded_terminal_status(handle)
        assert complete is not None
        write_run_status(
            store,
            **{
                **complete,
                "result_snapshot": capture_result_snapshot(comparison, generation_id=run_id),
            },
        )
    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert (results.metric.name, results.metric.goal) == ("x", "minimize")
    assert (status.metric.name, status.metric.goal) == (results.metric.name, results.metric.goal)
    assert results.result_context == "represented_generation"
    assert results.result_source == "frozen_run_snapshot"
    assert status.result_source == "frozen_run_snapshot"
    assert results.published_config_matches_current is (edit == "append")
    assert status.published_config_matches_current is (edit == "append")
    assert results.winner_count == 1


@pytest.mark.integration
def test_frozen_run_config_matches_after_the_project_moves_away_from_its_workdir(
    tmp_path: Path,
) -> None:
    """A frozen result compares the trainer directory recorded by the generation."""
    project = tmp_path / "project"
    project.mkdir()
    write_constant_trainer(project)
    experiment = make_experiment(
        experiment="srv",
        storage="auto",
        workdir=tmp_path / "data" / "runs",
        trial_command="python trainer.py --out {trial_dir}/r.json {overrides}",
        n_trials=1,
        gpu_policy="none",
    )
    config = write_experiment_config(project / "srv.yaml", experiment)
    app, _, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    run_id = "srv-moved-project"
    assert run_claimed_runner(store, run_id, config, cwd=project) == 0

    moved = project.rename(tmp_path / "moved")
    moved_config = moved / config.name
    write_srv_catalog(tmp_path, moved_config)
    assert read_winners(load_experiment(moved_config)).publication_matches is True
    result = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert result.result_source == "frozen_run_snapshot"
    assert result.represented_generation_id == run_id
    assert result.published_config_matches_current is True

    # The frozen result survives an offline artifact volume, but its fingerprint
    # alone cannot distinguish a relocated trainer from an edited config.
    data = tmp_path / "data"
    offline = data.rename(tmp_path / "offline")
    unavailable = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
    assert unavailable.winner_count == 1
    assert unavailable.published_config_matches_current is None
    assert (
        GetRunStatusResult.model_validate(
            app.status(run_id=run_id)
        ).published_config_matches_current
        is None
    )
    offline.rename(data)
    restored = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
    assert restored.published_config_matches_current is True


@pytest.mark.integration
def test_live_run_id_reads_the_catalogs_relocated_explicit_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run-ID read uses the relocated tree and journal when the runner still holds its lease."""
    original = tmp_path / "runs"
    journal = original / "study.journal"
    run_id, _trainer, config, catalog = _record_published_run_snapshot(tmp_path, journal=journal)
    app, registry, store = make_mcp_app(catalog)
    experiment = registry.get("srv").experiment
    store.status_path(run_id).unlink()
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: True)
    moved = original.rename(tmp_path / "moved")
    write_experiment_config(
        config,
        experiment.model_copy(
            update={"workdir": str(moved), "storage": f"journal:///{moved / journal.name}"}
        ),
    )

    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))

    assert results.result_source == status.result_source == "current_shared_study"
    assert results.winner_count == 1
    assert status.phases[0].finished_trials_total == 1
    assert not original.exists()


@pytest.mark.integration
def test_a_finished_runs_status_counts_its_deliveries_where_its_moved_workdir_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a finished run's ``workdir`` moved alone and its config names the new place, a read by run ID counts the pending MLflow deliveries the moved tree holds."""
    payload, _uploads = remote_mlflow_example(tmp_path, monkeypatch)
    payload.update(storage="auto", phases=payload["phases"][:1])
    experiment = Experiment.model_validate(payload)
    run_id = "srv-finished"
    respond = session.request_operation

    def unanswered(request: JsonObject, **kwargs: object) -> JsonObject:
        if request["action"] in ("resolve", "create", "capture"):
            return respond(request, **kwargs)
        raise OperationUnavailableError("tracking server did not answer in time")

    with monkeypatch.context() as outage:
        outage.setattr(session, "request_operation", unanswered)
        outage.setattr(worker, "request_operation", unanswered)
        run_experiment(experiment, generation_id=run_id)
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    stage_dead_run(store, run_id, config, "srv", cleanup_uncertain=False)
    write_run_status(store, run_id, returncode=0)
    before = app.status(run_id)["tracking_delivery"]
    moved = (tmp_path / "runs").rename(tmp_path / "elsewhere")
    write_experiment_config(config, experiment.model_copy(update={"workdir": str(moved)}))

    after = app.status(run_id)["tracking_delivery"]

    assert before["pending"] > 0
    assert (after["pending"], after["delivered"]) == (before["pending"], before["delivered"])


@pytest.mark.parametrize("config_snapshot_damage", ["missing", "corrupt"])
@pytest.mark.integration
def test_run_scoped_snapshot_survives_artifact_tree_relocation(
    tmp_path: Path,
    config_snapshot_damage: str,
) -> None:
    """Completed run reads use frozen evidence without mutable sibling artifacts."""
    run_id, _trainer, config, catalog = _record_published_run_snapshot(tmp_path)
    app, _registry, store = make_mcp_app(catalog)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    config_snapshot = store.config_snapshot_path(run_id)
    if config_snapshot_damage == "missing":
        config_snapshot.unlink()
    else:
        config_snapshot.write_text("not: a valid experiment snapshot\n")
    source = _experiment_dir(experiment)
    relocated = tmp_path / "relocated" / source.name
    relocated.parent.mkdir()
    shutil.move(source, relocated)

    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
    awaited = AwaitRunResult.model_validate(asyncio.run(app.await_run(run_id)))

    for payload in (status, awaited):
        assert payload.result_source == "frozen_run_snapshot"
        assert payload.publication_integrity == "ok"
        assert payload.phases[0].winner_present is True
    assert results.result_source == "frozen_run_snapshot"
    assert results.publication_integrity == "ok"
    assert results.winner_count == 1
    assert results.published_config_matches_current is True


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
def test_a_stopped_run_awaiting_cleanup_recovery_gives_no_read_tool_live_results(
    tmp_path: Path, read_tool: str
) -> None:
    """A runner that exited without a result snapshot, and whose cleanup marker keeps the run ``running``, reads as an unavailable snapshot in every run-scoped tool, with no live counts or winners."""
    config, app, registry, store = side_effect_app(tmp_path)
    handle = stage_dead_run(
        store, "srv-stopped-marker", config, registry.get("srv").id, cleanup_uncertain=True
    )
    write_run_status(
        store,
        handle.run_id,
        returncode=1,
        error_class="RuntimeError",
        cleanup_confirmed=False,
        result_snapshot_state="failed",
    )
    observed = store.observe(handle)
    assert (observed.state, observed.recovery_required) == ("running", True)

    payload = _read_run_tool(app, read_tool, handle.run_id)

    assert payload["result_source"] == "terminal_snapshot_unavailable"
    if read_tool == "winners":
        assert payload["winner_count"] == 0
    else:
        assert payload["phases"][0]["trial_data_available"] is False
        assert payload["phases"][0]["winner_present"] is False


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
def test_run_scoped_read_rereads_pending_snapshot_after_runner_exit(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch, read_tool: str
) -> None:
    """A runner's final write during its exit probe remains readable."""
    app, _registry, store, handle, complete = published_run
    run_id = handle.run_id
    write_run_status(store, **{**complete, "result_snapshot_state": "pending"})
    store.config_snapshot_path(run_id).unlink()
    finalized = False

    def finish_before_reporting_exit(_handle: RunHandle, **_view: object) -> bool:
        nonlocal finalized
        assert not finalized
        finalized = True
        write_run_status(store, **complete)
        return False

    monkeypatch.setattr(store, "runner_may_be_alive", finish_before_reporting_exit)

    payload = _read_run_tool(app, read_tool, run_id)

    assert finalized
    assert payload["result_source"] == "frozen_run_snapshot"
    assert payload["represented_generation_id"] == run_id
    if read_tool == "winners":
        assert payload["winner_count"] == 1
    else:
        assert payload["run"]["state"] == "succeeded"
        if read_tool == "await_run":
            assert payload["reason"] == "terminal"


@pytest.mark.parametrize(
    ("read_tool", "transition"),
    [
        ("status", "complete"),
        ("winners", "complete"),
        ("await_run", "complete"),
        ("status", "pending_runner_exit"),
        ("winners", "pending_runner_exit"),
        ("await_run", "pending_runner_exit"),
        ("status", "no_status_runner_exit"),
        ("winners", "no_status_runner_exit"),
        ("status", "no_status_runner_exit_with_recovery_lock"),
        ("winners", "no_status_runner_exit_with_recovery_lock"),
        ("await_run", "no_status_runner_exit_with_recovery_lock"),
        ("await_run", "no_status_runner_exit"),
    ],
)
def test_run_scoped_live_read_uses_snapshot_completed_during_read(
    published_run: PublishedRunTerminal,
    monkeypatch: pytest.MonkeyPatch,
    read_tool: str,
    transition: str,
) -> None:
    """A live read follows final snapshot or recovery state recorded during it."""
    app, _registry, store, handle, complete = published_run
    run_id = handle.run_id
    if transition.startswith("no_status_runner_exit"):
        store.status_path(run_id).unlink()
    else:
        write_run_status(store, **{**complete, "result_snapshot_state": "pending"})
    runner_live = True
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: runner_live)
    monkeypatch.setattr(
        "phasesweep.mcp.runs.is_same_live_process", lambda _pid, _starttime: runner_live
    )
    finalized = False

    def finish_during_live_read(
        experiment: Experiment, **kwargs: object
    ) -> tuple[StatusCapture, list[PhaseWinnerView]]:
        nonlocal finalized, runner_live
        result = read_result(experiment, **kwargs)
        if not finalized:
            finalized = True
            if transition == "complete":
                write_run_status(store, **complete)
            else:
                runner_live = False
        return result

    monkeypatch.setattr("phasesweep.mcp.tools.read_result", finish_during_live_read)

    lock = (
        store.transition_lock(handle)
        if transition == "no_status_runner_exit_with_recovery_lock"
        else contextlib.nullcontext()
    )
    with lock:
        payload = _read_run_tool(app, read_tool, run_id)
    if transition == "no_status_runner_exit_with_recovery_lock":
        assert not store.cleanup_uncertain(handle)
        assert store.observe(handle).state == "running"

    assert finalized
    if transition == "complete":
        assert payload["result_source"] == "frozen_run_snapshot"
        assert payload["represented_generation_id"] == run_id
        if read_tool == "winners":
            assert payload["winner_count"] == 1
        else:
            assert payload["run"]["state"] == "succeeded"
            if read_tool == "await_run":
                assert payload["reason"] == "terminal"
    else:
        assert payload["result_source"] == "terminal_snapshot_unavailable"
        assert payload["publication_integrity"] == "unknown"
        assert payload["represented_generation_id"] is None
        expected_code = (
            "cleanup_uncertain"
            if transition.startswith("no_status_runner_exit")
            else "result_snapshot_unavailable"
        )
        if read_tool == "winners":
            assert payload["winner_count"] == 0
            assert payload["failure"]["code"] == expected_code
        else:
            assert payload["phases"][0]["trial_data_available"] is False
            assert payload["phases"][0]["winner_present"] is False
            assert payload["run"]["recovery_required"] is True
            assert payload["run"]["failure"]["code"] == expected_code
        assert store.observe(handle).recovery_required
        if read_tool == "await_run":
            assert payload["reason"] == "recovery_required"


@pytest.mark.parametrize("reference", ["run", "experiment"])
@pytest.mark.parametrize("change", ["restrict", "remove", "retarget"])
def test_in_flight_winners_apply_a_reloaded_visibility_policy(
    published_run: PublishedRunTerminal,
    monkeypatch: pytest.MonkeyPatch,
    reference: str,
    change: str,
) -> None:
    """A catalog revocation during either result read redacts the response."""
    app, registry, store, handle, complete = published_run
    config = Path(handle.config_path)
    catalog_dir = registry.catalog_path.parent
    write_srv_catalog(catalog_dir, config, visible_params="all")
    run_id = "srv-visibility-replay"
    stage_live_run(store, run_id, config, handle.experiment_id, visible_params_at_launch="all")
    write_run_status(
        store,
        run_id,
        returncode=0,
        result_snapshot_state="complete",
        result_snapshot=complete["result_snapshot"],
    )
    queried_id = run_id if reference == "run" else handle.experiment_id
    # An experiment id reads the sweep on disk only while that is newer than the MCP run, as
    # it is while something holds the experiment's lock.
    on_disk = reference == "experiment"
    lock = load_experiment(config)
    with _experiment_lock(lock) if on_disk else contextlib.nullcontext():
        before = GetRunResultsResult.model_validate(app.winners(queried_id))
    assert before.phases[0].params["lr"] != "<redacted>"

    def revoke_during_comparison(
        experiment: Experiment,
        fingerprint: str | None,
        *,
        phase_count: int,
        recorded_root: object = None,
    ) -> bool | None:
        if change == "restrict":
            write_srv_catalog(catalog_dir, config, visible_params="none")
        elif change == "retarget":
            replacement = load_experiment(config).model_copy(
                update={"workdir": str(catalog_dir / "other-runs")}
            )
            other = write_experiment_config(catalog_dir / "other.yaml", replacement)
            write_srv_catalog(catalog_dir, other, visible_params="all")
        else:
            write_mcp_catalog(
                catalog_dir,
                {"other": config},
                filename=registry.catalog_path.name,
                visible_params={"other": "all"},
            )
        listed = app.list_experiments()
        assert listed["catalog_status"]["stale"] is False
        return _recorded_config_matches(
            experiment, fingerprint, phase_count=phase_count, recorded_root=recorded_root
        )

    monkeypatch.setattr("phasesweep.engine.read._recorded_config_matches", revoke_during_comparison)

    with _experiment_lock(lock) if on_disk else contextlib.nullcontext():
        results = GetRunResultsResult.model_validate(app.winners(queried_id))

    assert results.result_source == (
        "frozen_run_snapshot" if reference == "run" else "current_shared_study"
    )
    assert results.phases[0].params == {"lr": "<redacted>"}
    if change == "retarget":
        # The old run's frozen snapshot is still readable after the ID has changed hands.
        frozen = GetRunResultsResult.model_validate(app.winners(run_id))
        assert frozen.phases[0].params == {"lr": "<redacted>"}


@pytest.mark.parametrize("change", ["edit", "root_link", "config_link"])
def test_latest_run_and_visibility_follow_the_launch_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """Reassigning a catalog ID cannot transfer a frozen winner to a fresh experiment."""
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path)).model_copy(
        update={"storage": "auto"}
    )
    root = _experiment_dir(experiment)
    original = tmp_path / "original"
    if change == "root_link":
        original.mkdir()
        root.parent.mkdir()
        root.symlink_to(original, target_is_directory=True)
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    if change == "config_link":
        target = config.rename(tmp_path / "original.yaml")
        config.symlink_to(target)
    catalog = write_srv_catalog(tmp_path, config, allow={"launch": True}, visible_params="all")
    app, _, store = make_mcp_app(catalog)
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    assert runner_main(runner_argv(store, run_id), cwd=tmp_path) == 0
    assert app.latest_run("srv")["run"]["run_id"] == run_id
    assert app.winners(run_id)["phases"][0]["params"]["lr"] != "<redacted>"

    if change == "root_link":
        replacement = tmp_path / "replacement"
        replacement.mkdir()
        root.unlink()
        root.symlink_to(replacement, target_is_directory=True)
        handle = store.get(run_id)
        assert handle is not None
        with pytest.raises(ValueError, match="instead of its launch artifact root") as refused:
            store.load_config_snapshot(handle)
        assert str(original) in str(refused.value) and str(replacement) in str(refused.value)
    else:
        changed = experiment.model_copy(update={"workdir": str(tmp_path / "elsewhere")})
        if change == "config_link":
            config.unlink()
            config.symlink_to(write_experiment_config(tmp_path / "replacement.yaml", changed))
        else:
            write_experiment_config(config, changed)
    restarted, _, _ = make_mcp_app(catalog)
    for server in (app, restarted):
        # The ID has run, so neither read calls it never run; each says where its runs are.
        for read in (server.latest_run, server.status, server.winners, server.cancel):
            with pytest.raises(RunsUnderAnotherRootError, match="readable by run ID") as moved:
                read("srv")
            assert repr(run_id) in str(moved.value)
            assert str(tmp_path) not in str(moved.value)
        result = GetRunResultsResult.model_validate(server.winners(run_id))
        assert result.phases[0].params == {"lr": "<redacted>"}
        assert result.published_config_matches_current is None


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
    private = app.winners("private")
    assert private["catalog_status"]["stale"] is True
    assert private["phases"][0]["params"] == {"lr": "<redacted>"}
    link.unlink()
    if alias == "workdir":
        link.symlink_to(target, target_is_directory=True)
    assert app.latest_run("public")["catalog_status"]["stale"] is False


def test_published_winner_survives_a_catalog_phase_rename(tmp_path: Path) -> None:
    """Renaming a phase must not delete the published result from the payload."""
    run_id, trainer, config, catalog = _record_published_run_snapshot(tmp_path)
    write_experiment_config(config, drift_experiment(tmp_path, trainer, phase_name="q"))
    app, _registry, _store = make_mcp_app(catalog)

    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert results.publication_integrity == "ok"
    assert [phase.phase for phase in results.phases] == ["p"]
    assert results.winner_count == 1
    assert results.declared_phase_count == 1
    assert results.missing_phases == []
    assert results.all_phases_have_winners is True
    assert results.published_config_matches_current is False

    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))

    # Run-specific status uses the phase plan captured when the run published.
    assert status.is_published is True
    assert [phase.phase for phase in status.phases] == ["p"]
    assert status.phases[0].winner_present is True
    assert status.result_phase_plan == ["p"]
    assert status.published_config_matches_current is False


@pytest.mark.parametrize(
    ("launch_policy", "current_policy", "visible", "visible_in_fresh_state"),
    [
        pytest.param("none", "all", (), (), id="later-loosening-cannot-reveal"),
        pytest.param([], "all", (), (), id="empty-launch-allowlist-remains-empty"),
        pytest.param("all", "none", (), ("lr", "depth"), id="later-tightening-redacts"),
        pytest.param(["lr"], "all", ("lr",), ("lr",), id="launch-allowlist-remains-visible"),
        pytest.param("all", ["lr"], ("lr",), ("lr", "depth"), id="current-allowlist-restricts"),
    ],
)
@pytest.mark.integration
def test_run_winner_visibility_intersects_launch_and_restarted_catalog_policy(
    tmp_path: Path,
    launch_policy: object,
    current_policy: object,
    visible: tuple[str, ...],
    visible_in_fresh_state: tuple[str, ...],
) -> None:
    """Reads of the sweep on disk keep the publication's cap while run reads use each run's policy, and an experiment id names whichever of the two is newest."""
    trainer = write_constant_trainer(tmp_path)
    phase = Phase(
        name="p",
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
        search_space={
            "lr": IntParam(type="int", low=1, high=2),
            "depth": IntParam(type="int", low=3, high=4),
        },
    )
    experiment = drift_experiment(tmp_path, trainer, phases=[phase])
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, experiment)
    catalog = write_srv_catalog(tmp_path, config, visible_params=launch_policy)
    launch_registry = Registry.load(catalog)
    store = RunStore(launch_registry.state_dir)
    reg = launch_registry.get("srv")
    run_id = store.new_run_id(reg.id)
    stage_live_run(store, run_id, config, reg.id, visible_params_at_launch=reg.visible_params)
    assert runner_main(runner_argv(store, run_id), cwd=tmp_path) == 0
    (published,) = read_result(experiment)[1]
    assert set(published.params) == {"lr", "depth"}
    expected = {
        name: value if name in visible else "<redacted>" for name, value in published.params.items()
    }

    write_srv_catalog(tmp_path, config, visible_params=current_policy)
    restarted = PhaseSweepMCP(Registry.load(catalog), store)

    assert restarted.winners(run_id=run_id)["phases"][0]["params"] == expected
    # The same generation read by the experiment ID is held to the launch policy too.
    assert restarted.winners(run_id="srv")["phases"][0]["params"] == expected

    new_catalog_dir = tmp_path / "fresh-catalog"
    new_catalog_dir.mkdir()
    fresh, fresh_registry, fresh_store = make_mcp_app(
        write_srv_catalog(new_catalog_dir, config, visible_params="all")
    )
    assert fresh_store.get(run_id) is None
    expected_fresh = {
        name: value if name in visible_in_fresh_state else "<redacted>"
        for name, value in published.params.items()
    }
    assert fresh.winners(run_id="srv")["phases"][0]["params"] == expected_fresh

    # A replay writes a frozen MCP snapshot but does not publish a new generation.
    replay_id = fresh_store.new_run_id(reg.id)
    stage_live_run(
        fresh_store,
        replay_id,
        config,
        reg.id,
        visible_params_at_launch=fresh_registry.get(reg.id).visible_params,
    )
    assert runner_main(runner_argv(fresh_store, replay_id), cwd=tmp_path) == 0
    replay = GetRunResultsResult.model_validate(fresh.winners(run_id=replay_id))
    assert replay.result_source == "frozen_run_snapshot"
    assert replay.represented_generation_id == run_id
    assert replay.run_wrote_generation is False
    assert replay.phases[0].params == published.params
    # The replay is now the experiment's newest activity, so its id reads the replay.
    assert fresh.winners(run_id="srv")["phases"][0]["params"] == published.params
    # The sweep on disk, read while a writer holds its lock, keeps the publication's cap.
    with _experiment_lock(experiment):
        assert fresh.winners(run_id="srv")["phases"][0]["params"] == expected_fresh

    fresh_store.config_snapshot_path(replay_id).unlink()
    unbound = GetRunResultsResult.model_validate(fresh.winners(run_id=replay_id))
    assert unbound.result_source == "frozen_run_snapshot"
    assert unbound.phases[0].params == dict.fromkeys(published.params, "<redacted>")


def test_list_experiments_returns_the_whole_catalog_and_takes_no_arguments(tmp_path: Path) -> None:
    configs = {f"srv{i}": write_srv_config(tmp_path, name=f"srv{i}") for i in range(3)}
    registry = Registry.load(write_mcp_catalog(tmp_path, configs))
    store = RunStore(registry.state_dir)
    app = PhaseSweepMCP(registry, store)

    result = app.list_experiments()

    assert [item["id"] for item in result["experiments"]] == ["srv0", "srv1", "srv2"]
    assert set(result) == {"experiments", "catalog_status"}
    assert call_mcp_tool(app, TOOL_LIST_EXPERIMENTS, {"limit": 1}).isError


def test_explain_config_returns_entries_and_closest(tmp_path: Path) -> None:
    """The MCP lookup accepts indexed paths, preserves variants and suggests a missing alias."""
    app, _registry, _store = make_mcp_app(write_srv_catalog(tmp_path, write_srv_config(tmp_path)))

    sampler = app.explain_config("phases.0.sampler")
    paths = [entry["path"] for entry in sampler["entries"]]
    assert paths[0] == "phases[].sampler"
    assert "phases[].sampler.type" in paths
    low = app.explain_config("phases.search_space.lr.low")["entries"]
    assert [entry["path"] for entry in low] == [
        "phases[].search_space.<key>[type=float].type",
        "phases[].search_space.<key>[type=float].low",
        "phases[].search_space.<key>[type=int].type",
        "phases[].search_space.<key>[type=int].low",
    ]
    missing = app.explain_config("inherit_env")
    assert not missing["found"]
    assert missing["closest"] == ["execution.inherit_env"]
    misplaced = app.explain_config("phases[].observations")
    assert not misplaced["found"]
    assert misplaced["closest"][0] == "observe"


def _cli_sweep(tmp_path: Path, **changes: object) -> tuple[PhaseSweepMCP, Experiment]:
    """Publish ``srv`` as ``phasesweep run`` does, with no MCP run record, and serve its catalog.

    :param Path tmp_path: Directory receiving the trainer, config, ledger and state.
    :param object changes: Fields the sweep ran with that the cataloged config lacks.
    :return tuple[PhaseSweepMCP, Experiment]: The server and the cataloged experiment.
    """
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path))
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    run_experiment(experiment.model_copy(update=changes))
    app, _registry, _store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    return app, experiment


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


def test_experiment_id_reads_the_selected_tree_after_its_saved_workdir_is_redirected(
    tmp_path: Path,
) -> None:
    """A generation is read from the tree that holds it, whatever its saved workdir now names."""
    active = tmp_path / "active"
    original = tmp_path / "runs"
    original.mkdir()
    active.symlink_to(original, target_is_directory=True)
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path)).model_copy(
        update={"storage": "auto"}
    )
    linked = experiment.model_copy(update={"workdir": str(active)})
    run_experiment(linked)
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    app, _, _ = make_mcp_app(write_srv_catalog(tmp_path, config))
    before = app.winners("srv")["phases"]
    assert before
    active.unlink()
    active.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    active.resolve().mkdir()
    run_experiment(linked)
    assert app.winners("srv")["phases"] == before


def test_experiment_id_reads_refuse_another_artifact_root_format(tmp_path: Path) -> None:
    """Every experiment-ID read refuses an unsupported tree before reading its published generation."""
    app, experiment = _cli_sweep(tmp_path)
    binding_path = _artifact_root_binding_path(experiment)
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    version = ARTIFACT_ROOT_BINDING_SCHEMA_VERSION
    binding["schema_version"] = version - 1
    binding_path.write_text(json.dumps(binding) + "\n", encoding="utf-8")

    for tool, id_key in (
        ("get_latest_run", "experiment_id"),
        ("get_run_status", "run_id"),
        ("get_run_results", "run_id"),
        ("await_run", "run_id"),
    ):
        response = call_mcp_tool(app, tool, {id_key: "srv"})
        assert response.isError, tool
        message = str(response.content)
        assert "experiment 'srv' cannot be read; `phasesweep status CONFIG` says why." in message
        assert str(tmp_path) not in message


@pytest.mark.parametrize("path", ["link", "plain"])
def test_experiment_id_reads_and_launch_refuse_a_journal_that_cannot_be_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A published CLI sweep whose explicit journal lies on a drive that is not mounted, behind a link or not, is refused by every experiment-ID read of its trials without paths rather than read as holding no trials, while ``get_latest_run`` reports its state from the pointer and ``cancel_run`` refuses it as a sweep the server did not start; its launch is refused before spawning or creating anything there, as a journal that is missing rather than one it cannot write; a live MCP run's read and its terminal snapshot refuse it too, rather than freeze no trials."""
    volume = tmp_path / "volume"
    volume.mkdir()
    if path == "link":
        (tmp_path / "ledgers").symlink_to(volume, target_is_directory=True)
        journal = tmp_path / "ledgers" / "drift.journal"
    else:
        journal = volume / "ledgers" / "drift.journal"
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path)).model_copy(
        update={"storage": f"journal:///{journal}"}
    )
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    run_experiment(experiment)
    app, _registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    spawned = patch_popen_capture(monkeypatch)
    volume.rename(tmp_path / "unmounted")

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None and (latest.run_id, latest.state) == ("srv", "succeeded")
    for tool in ("get_run_status", "get_run_results", "await_run"):
        response = call_mcp_tool(app, tool, {"run_id": "srv"})
        assert response.isError, tool
        message = str(response.content)
        refusal = "experiment 'srv' cannot be read; `phasesweep status CONFIG` says why."
        assert refusal in message, tool
        assert str(tmp_path) not in message, tool
    with pytest.raises(OutsideSweepCancelRefusedError, match="nothing to cancel"):
        app.cancel("srv")
    launched = call_mcp_tool(app, "launch_run", {"experiment_id": "srv"})
    assert launched.isError
    assert "`storage` journal is missing or behind a dangling link" in str(launched.content)
    assert str(tmp_path) not in str(launched.content)
    assert not spawned
    unreachable = "Cannot use storage ledger" if path == "link" else "Journal .* is missing"
    with pytest.raises(PhaseSweepError, match=unreachable):
        capture_result_snapshot(experiment)
    stage_live_run(store, "srv-live", config, "srv")
    with pytest.raises(RunPersistentStateUnavailableError):
        app.status(run_id="srv-live")
    assert not volume.exists()


def test_a_finished_mcp_run_reads_by_experiment_id_from_its_snapshot_while_its_journal_is_unreachable(
    tmp_path: Path,
) -> None:
    """A finished MCP run whose explicit journal lies on a drive that is then unplugged is still the experiment's newest activity: ``get_latest_run`` reports it, and ``get_run_status`` and ``get_run_results`` by experiment id answer from its frozen snapshot, which needs no journal."""
    volume = tmp_path / "volume"
    run_id, _trainer, _config, catalog = _record_published_run_snapshot(
        tmp_path, journal=volume / "ledgers" / "drift.journal"
    )
    app, _registry, _store = make_mcp_app(catalog)
    volume.rename(tmp_path / "unmounted")

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    status = GetRunStatusResult.model_validate(app.status(run_id="srv"))
    results = GetRunResultsResult.model_validate(app.winners(run_id="srv"))

    assert latest is not None and (latest.run_id, latest.state) == (run_id, "succeeded")
    assert (status.run.run_id, status.result_source, status.is_published) == (
        run_id,
        "frozen_run_snapshot",
        True,
    )
    assert status.phases[0].finished_trials_total == 1
    assert (results.run_id, results.result_source) == (run_id, "frozen_run_snapshot")
    assert results.all_phases_have_winners
    # The catalog entry allows no cancellation, which only the run's own handle is asked.
    with pytest.raises(PermissionDeniedError):
        app.cancel("srv")
    assert not volume.exists()


def test_another_roots_journal_lock_does_not_identify_a_cli_sweep(tmp_path: Path) -> None:
    """A shared journal blocks a launch without attributing another root's work to this ID."""
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path))
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    app, _, _ = make_mcp_app(write_srv_catalog(tmp_path, config))
    with _experiment_lock(experiment.model_copy(update={"workdir": str(tmp_path / "elsewhere")})):
        assert app.latest_run("srv")["found"] is False
        with pytest.raises(NeverRunError):
            app.status("srv")


def test_a_running_cli_sweep_reads_as_running_and_await_run_follows_it(tmp_path: Path) -> None:
    """A held experiment lock is a running sweep, as CLI status reads it."""
    app, experiment = _cli_sweep(tmp_path)

    with _experiment_lock(experiment):
        latest = app.latest_run("srv")
        waited = AwaitRunResult.model_validate(asyncio.run(app.await_run("srv", timeout_seconds=0)))

    assert latest["run"]["run_id"] == "srv" and latest["run"]["state"] == "running"
    assert (waited.run.state, waited.reason, waited.run.failure) == ("running", "timeout", None)


def test_await_run_observes_a_cli_sweep_that_starts_during_the_pointer_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new generation under its writer's lock is running; releasing the lock exposes its stop."""
    app, experiment = _cli_sweep(tmp_path)
    generation = InvocationGeneration(
        experiment, requested_id=None, from_phase=None, config_file=None
    )
    with contextlib.ExitStack() as writer, monkeypatch.context() as patch:

        def start_during_pointer_read(config: Experiment) -> GenerationSelection:
            writer.enter_context(_experiment_lock(experiment))
            generation.claim()
            return _read_generation_selection(config)

        patch.setattr(
            "phasesweep.mcp.outside_sweeps._read_generation_selection", start_during_pointer_read
        )
        active = AwaitRunResult.model_validate(asyncio.run(app.await_run("srv", timeout_seconds=0)))

    assert active.current_generation_id == generation.generation_id
    assert (active.run.state, active.reason, active.run.failure) == ("running", "timeout", None)
    stopped = AwaitRunResult.model_validate(asyncio.run(app.await_run("srv", timeout_seconds=0)))
    assert (stopped.run.state, stopped.reason) == ("failed", "terminal")


def test_cli_sweep_read_keeps_one_generation_when_another_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status reports the generation observed under the lock probes throughout the read."""
    from phasesweep.mcp import outside_sweeps

    app, experiment = _cli_sweep(tmp_path)
    published = _read_generation_selection(experiment).current_id
    generation = InvocationGeneration(
        experiment, requested_id=None, from_phase=None, config_file=None
    )
    load = outside_sweeps._load_generation_provenance
    with contextlib.ExitStack() as writer:

        def start_after_probe(
            root: Path, generation_id: str
        ) -> tuple[Experiment, VisibleParamsPolicy | None]:
            writer.enter_context(_experiment_lock(experiment))
            generation.claim()
            return load(root, generation_id)

        with monkeypatch.context() as patch:
            patch.setattr(outside_sweeps, "_load_generation_provenance", start_after_probe)
            status = GetRunStatusResult.model_validate(app.status("srv"))
        assert status.run.state == "succeeded"
        assert status.current_generation_id == status.represented_generation_id == published
        following = GetRunStatusResult.model_validate(app.status("srv"))
        assert following.current_generation_id == generation.generation_id
        assert following.run.state == "running"


def test_committed_cli_sweep_survives_a_stale_running_pointer(tmp_path: Path) -> None:
    """A missed lifecycle refresh after commit cannot turn a published sweep into a failure."""
    app, experiment = _cli_sweep(tmp_path)
    generation_id = app.status(run_id="srv")["current_generation_id"]
    assert isinstance(generation_id, str)
    _write_generation_state(
        experiment,
        generation_id=generation_id,
        state="running",
        from_phase=None,
        publish_current=True,
        write_record=False,
    )

    assert app.latest_run("srv")["run"]["state"] == "succeeded"
    status = GetRunStatusResult.model_validate(app.status(run_id="srv"))
    assert status.is_published and status.run.state == "succeeded"
    assert app.winners(run_id="srv")["failure"] is None
    waited = AwaitRunResult.model_validate(asyncio.run(app.await_run("srv", timeout_seconds=0)))
    assert (waited.run.state, waited.reason) == ("succeeded", "terminal")


@pytest.mark.parametrize(
    ("error_class", "run_state", "code", "retryable", "remediation"),
    [
        (
            "PhaseSweepShutdown",
            "cancelled",
            "cancelled",
            True,
            f"The sweep was stopped by a signal; {NEW_RUN_RESUMES}.",
        ),
        (
            "PhaseTimeoutError",
            "failed",
            "timeout",
            True,
            f"The sweep reached its time limit; {NEW_RUN_RESUMES}.",
        ),
        (
            "BudgetBelowOneTrialError",
            "failed",
            "timeout",
            False,
            "The sweep reached its time limit before it finished a trial. Ask the user to raise "
            "that limit.",
        ),
        (
            "PhaseTrialsFailedError",
            "failed",
            "run_stopped",
            False,
            "The sweep stopped on an error; its finished trials are kept. "
            "`phasesweep status CONFIG` or `run.log` in its artifact tree says why.",
        ),
        (
            None,
            "failed",
            "run_stopped",
            True,
            "The sweep ended without recording an outcome, as when its process is killed; "
            f"{NEW_RUN_RESUMES} and stops a trainer still running. Waiting for a trainer to "
            "finish can keep its result.",
        ),
    ],
    ids=["signal", "timeout", "budget-below-one-trial", "error", "killed"],
)
def test_a_stopped_cli_sweep_says_how_it_ended(
    tmp_path: Path,
    error_class: str | None,
    run_state: str,
    code: str,
    retryable: bool,
    remediation: str,
) -> None:
    """A signal, a time limit and a kill each say that the same launch continues the sweep; any other error names the log that explains it."""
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
    assert run.failure.remediation == remediation


def test_a_cli_sweep_with_overrides_reports_its_own_results_as_historical(tmp_path: Path) -> None:
    """A sweep run with a setting the catalog lacks reads its own study, labeled as not matching."""
    app, _experiment = _cli_sweep(tmp_path, env={"EXTRA": "1"})

    results = GetRunResultsResult.model_validate(app.winners(run_id="srv"))

    assert results.all_phases_have_winners
    assert results.published_config_matches_current is False


def test_a_cli_sweep_after_an_mcp_run_is_the_latest_and_the_run_keeps_its_snapshot(
    tmp_path: Path,
) -> None:
    """Once a CLI sweep claims a generation after an MCP run ended, the experiment id is the newest."""
    run_id, trainer, _config, catalog = _record_published_run_snapshot(tmp_path)
    more = drift_experiment(tmp_path, trainer)
    run_experiment(
        more.model_copy(update={"phases": [more.phases[0].model_copy(update={"n_trials": 2})]})
    )
    app, _registry, _store = make_mcp_app(catalog)

    assert app.latest_run("srv")["run"]["run_id"] == "srv"
    assert app.status(run_id=run_id)["result_source"] == "frozen_run_snapshot"


def test_an_experiment_id_names_the_newest_mcp_run_when_no_cli_sweep_is_newer(
    tmp_path: Path,
) -> None:
    """An experiment id reads and cancels what get_latest_run reports, so a run this server launched is never described as a sweep the operator started."""
    run_id, _trainer, _config, catalog = _record_published_run_snapshot(tmp_path)
    app, _registry, _store = make_mcp_app(catalog)

    assert app.latest_run("srv")["run"]["run_id"] == run_id
    status = app.status(run_id="srv")
    assert (status["run"]["run_id"], status["result_source"]) == (run_id, "frozen_run_snapshot")
    assert app.winners(run_id="srv")["run_id"] == run_id
    # The catalog entry allows no cancellation, which only a run's own handle is asked.
    with pytest.raises(PermissionDeniedError):
        app.cancel("srv")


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
    cli_generation = app.status(run_id="srv")["current_generation_id"]
    store = RunStore(tmp_path / "state")
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    handle = store.get(run_id)
    assert handle is not None and handle.prior_generation_id == cli_generation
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
    assert (latest.run_id, latest.state, latest.failure.code) == (
        handle.run_id,
        "failed",
        "experiment_busy",
    )

    more = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    run_experiment(more)
    assert app.latest_run("srv")["run"]["run_id"] == "srv"


def test_an_mcp_run_lost_with_no_status_stays_newer_than_the_cli_sweep_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose host rebooted before it wrote a terminal status is the newest activity over the CLI sweep it followed."""
    app, _experiment, store, handle = _launch_after_cli_sweep(tmp_path, monkeypatch)
    store.update(replace(handle, boot_id=earlier_boot_id()))

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None
    assert (latest.run_id, latest.state) == (handle.run_id, "failed")


def test_a_later_cli_generation_supersedes_an_mcp_run_awaiting_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report newer CLI work while retaining the dead MCP runner's reservation on its own ID."""
    app, experiment, store, handle = _launch_after_cli_sweep(tmp_path, monkeypatch)
    assert handle.pid_starttime is not None
    store.update(replace(handle, pid_starttime=handle.pid_starttime + 1))
    generation = InvocationGeneration(
        experiment, requested_id=handle.run_id, from_phase=None, config_file=None
    )
    generation.claim()

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None
    assert (latest.run_id, latest.state, latest.recovery_required) == (
        handle.run_id,
        "running",
        True,
    )

    # A replay back to the launch-time pointer gives no ordering evidence without closeout.
    run_experiment(experiment)
    assert app.latest_run("srv")["run"]["run_id"] == handle.run_id

    more = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    run_experiment(more)

    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None
    assert (latest.run_id, latest.state, latest.recovery_required) == ("srv", "succeeded", False)
    awaiting_cleanup = GetRunStatusResult.model_validate(app.status(handle.run_id)).run
    assert (awaiting_cleanup.state, awaiting_cleanup.recovery_required) == ("running", True)


def test_a_cli_sweep_supersedes_an_abandoned_launch(tmp_path: Path) -> None:
    """An active preparation takes precedence only while the launcher holds its lease."""
    app, experiment = _cli_sweep(tmp_path)
    store = RunStore(tmp_path / "state")
    config = tmp_path / "srv.yaml"
    data = config.read_bytes()
    pending = make_run_handle(
        run_id=store.new_run_id("srv"),
        experiment_id="srv",
        config_path=str(config),
        config_sha256=hashlib.sha256(data).hexdigest(),
        launch_state="launching",
    )
    previous = app.status("srv")["current_generation_id"]
    assert isinstance(previous, str)
    pending = replace(pending, prior_generation_id=previous)
    preparation = store.prepare_launch(pending, data)
    try:
        with _experiment_lock(experiment):
            assert app.latest_run("srv")["run"]["run_id"] == pending.run_id
    finally:
        preparation.close()
    assert app.latest_run("srv")["run"]["run_id"] == pending.run_id

    more = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    run_experiment(more)
    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None and (latest.run_id, latest.state) == ("srv", "succeeded")
    assert store.is_pre_spawn_orphan(pending.run_id)


def test_a_cli_replay_that_restores_an_earlier_mcp_publication_is_the_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restored publication supersedes the failed run that replaced its current pointer."""
    published_id, _trainer, config, _catalog = _record_published_run_snapshot(tmp_path)
    original = load_experiment(config)
    broken = original.model_copy(
        update={
            "trial_command": f'{sys.executable} -c "raise SystemExit(17)" {{overrides}}',
            "phases": [original.phases[0].model_copy(update={"name": "other_phase"})],
        }
    )
    write_experiment_config(config, broken)
    app, _registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        failed_id = app.launch("srv")["run_id"]
    assert isinstance(failed_id, str)
    handle = store.get(failed_id)
    assert handle is not None and handle.prior_generation_id == published_id

    with pytest.raises(PhaseTrialsFailedError):
        runner_main(runner_argv(store, failed_id), cwd=tmp_path)
    assert app.latest_run("srv")["run"]["run_id"] == failed_id
    assert app.status("srv")["current_generation_id"] == failed_id

    write_experiment_config(config, original)
    run_experiment(original)

    assert app.status("srv")["current_generation_id"] == published_id
    latest = GetLatestRunResult.model_validate(app.latest_run("srv")).run
    assert latest is not None
    assert (latest.run_id, latest.state) == ("srv", "succeeded")
    assert GetRunStatusResult.model_validate(app.status(failed_id)).run.state == "failed"


def test_an_experiment_that_never_ran_has_no_run_and_no_sweep_to_read(tmp_path: Path) -> None:
    """With no MCP run, no held lock and no generation, latest finds nothing and a read or cancel refuses.

    An artifact root that holds only the experiment's released lock reads the same.
    """
    app, registry, _store = make_mcp_app(write_srv_catalog(tmp_path, write_srv_config(tmp_path)))

    for lock_left in (False, True):
        if lock_left:
            with _experiment_lock(registry.get("srv").experiment):
                pass
        assert app.latest_run("srv")["found"] is False
        with pytest.raises(NeverRunError, match="has never run"):
            app.status(run_id="srv")
        with pytest.raises(NeverRunError, match="has never run"):
            app.cancel("srv")


def test_cancel_refuses_a_cli_sweep_and_a_catalog_id_never_reads_as_a_run_id(
    tmp_path: Path,
) -> None:
    """The server cannot stop a sweep it did not start, and no catalog id can equal a minted run id."""
    app, experiment = _cli_sweep(tmp_path)

    with pytest.raises(OutsideSweepCancelRefusedError, match="nothing to cancel"):
        app.cancel("srv")
    with (
        _experiment_lock(experiment),
        pytest.raises(OutsideSweepCancelRefusedError, match="this server, which cannot stop it"),
    ):
        app.cancel("srv")
    assert ends_like_minted_run_id(RunStore.new_run_id("srv"))
    lookalike = write_mcp_catalog(
        tmp_path, {f"srv-{'0' * 32}": tmp_path / "srv.yaml"}, filename="lookalike.yaml"
    )
    with pytest.raises(CatalogError, match="32 hex digits"):
        Registry.load(lookalike)
