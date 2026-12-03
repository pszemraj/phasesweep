"""MCP server status, winners, and snapshot reads through tools. Logic that does not need a real detached runner."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.reference import reference_notes
from phasesweep.engine.fingerprints import _recorded_config_matches
from phasesweep.engine.generation import (
    _write_generation_state,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_config_snapshot_path,
    _generation_summary_path,
    _generation_winner_path,
    _last_successful_generation_path,
)
from phasesweep.engine.read import EngineStatus, PhaseWinnerView, read_result
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import (
    STUDY_SCHEMA_ATTR,
)
from phasesweep.evidence.models import JsonEnvelopeExtractor
from phasesweep.formats import STUDY_SCHEMA_VERSION
from phasesweep.mcp.errors import (
    McpToolError,
    RunPersistentStateUnavailableError,
    RunSnapshotUnavailableError,
    UnknownRunError,
)
from phasesweep.mcp.failures import FailurePayload, cleanup_uncertain_payload
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunHandle, RunStore, TerminalStatus
from phasesweep.mcp.server import (
    AwaitRunResult,
    GetRunResultsResult,
    GetRunStatusResult,
)
from phasesweep.mcp.snapshots import (
    RunResultSnapshot,
    capture_result_snapshot,
)
from phasesweep.mcp.tool_names import TOOL_LIST_EXPERIMENTS
from phasesweep.mcp.tools import PhaseSweepMCP
from tests.conftest import (
    isolated_module_build,
    phase_study,
    write_constant_trainer,
    write_experiment_config,
)
from tests.ledger_fixtures import readonly_tree, tree_snapshot
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
    drift_experiment,
    make_mcp_app,
    make_run_handle,
    record_confirmed_recovery,
    side_effect_app,
    stage_dead_run,
    stage_live_run,
    write_mcp_catalog,
    write_run_status,
    write_srv_catalog,
    write_srv_config,
    write_unsafe_cleanup_status,
)
from tests.recovery_helpers import stale_trial_rerun_config


def _record_published_run_snapshot(
    tmp_path: Path,
    *,
    extractor: object | None = None,
) -> tuple[str, Path, Path, Path]:
    """Publish one generation whose id also has a completed MCP run snapshot."""
    trainer = write_constant_trainer(tmp_path)
    config = tmp_path / "srv.yaml"
    experiment = drift_experiment(tmp_path, trainer, extractor=extractor)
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
    monkeypatch: pytest.MonkeyPatch,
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
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)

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


@pytest.mark.parametrize(
    "method_name",
    ["status", pytest.param("winners", marks=pytest.mark.integration)],
)
def test_run_tools_read_launched_config_snapshot_after_catalog_edit(
    tmp_path: Path,
    method_name: str,
) -> None:
    trainer = write_constant_trainer(tmp_path)
    experiment = drift_experiment(tmp_path, trainer)
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, experiment)
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    _app, registry, store = make_mcp_app(catalog)
    reg = registry.get("srv")
    run_id = "srv-launched"
    stage_live_run(store, run_id, config, reg.id)
    if method_name == "winners":
        run_experiment(experiment, generation_id=run_id)
    write_experiment_config(config, drift_experiment(tmp_path, trainer, phase_name="edited"))

    restarted_registry = Registry.load(catalog)
    restarted_app = PhaseSweepMCP(restarted_registry, store)

    by_run = getattr(restarted_app, method_name)(run_id=run_id)
    assert [phase["phase"] for phase in by_run["phases"]] == ["p"]
    if method_name == "status":
        assert by_run["run"]["state"] == "running"
    else:
        assert by_run["phases"][0]["metric"] == 0.5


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


@pytest.mark.integration
def test_decataloged_live_run_leaves_config_drift_unknown(tmp_path: Path) -> None:
    trainer = write_constant_trainer(tmp_path)
    old_exp = drift_experiment(tmp_path, trainer, name="old")
    old_config = tmp_path / "old.yaml"
    write_experiment_config(old_config, old_exp)
    run_id = "old-live-published"
    # The published summary carries the launched config's own fingerprint, so
    # only the missing catalog entry can leave the drift unknown.
    run_experiment(old_exp, generation_id=run_id)

    other_config = write_srv_config(tmp_path, name="other")
    app, _registry, store = make_mcp_app(write_mcp_catalog(tmp_path, {"other": other_config}))
    stage_live_run(store, run_id, old_config, "old")

    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert status.result_source == "current_shared_study"
    assert results.result_source == "current_shared_study"
    assert status.represented_generation_id == run_id
    assert results.represented_generation_id == run_id
    assert status.published_config_matches_current is None
    assert results.published_config_matches_current is None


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
        "the next run reuses 1 finished trial without retraining them."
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

    with pytest.raises(RunSnapshotUnavailableError, match="saved config snapshot"):
        if method_name == "await_run":
            asyncio.run(app.await_run(run_id))
        else:
            getattr(app, method_name)(run_id=run_id)


@pytest.mark.parametrize("run_id", ["nope-123", "a" * 300, "../escape"])
@pytest.mark.parametrize("method_name", ["status", "winners", "await_run"])
def test_read_tools_require_a_known_run_id(tmp_path: Path, method_name: str, run_id: str) -> None:
    """An absent, over-long or unsafe run id is an unknown run, not a server error."""
    config = write_srv_config(tmp_path)
    app, _registry, _store = make_mcp_app(write_srv_catalog(tmp_path, config))
    method = getattr(app, method_name)

    with pytest.raises(UnknownRunError, match="unknown run id"):
        outcome = method(run_id)
        # ``await_run`` is a coroutine function: the lookup runs once it is awaited.
        if inspect.iscoroutine(outcome):
            asyncio.run(outcome)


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

    message = str(excinfo.value)
    assert run_id in message
    assert "persistent study state" in message
    assert str(tmp_path) not in message


@pytest.mark.parametrize("integrity", ["failed", "permission_denied"])
def test_mcp_winners_hide_unusable_frozen_publications_before_and_after_live_read(
    published_run: PublishedRunTerminal,
    monkeypatch: pytest.MonkeyPatch,
    integrity: str,
) -> None:
    """A frozen publication verdict suppresses winners across both snapshot paths."""
    app, _registry, store, handle, complete = published_run
    run_id = handle.run_id
    snapshot = json.loads(json.dumps(complete["result_snapshot"]))
    snapshot["status"]["publication_integrity"] = integrity
    unusable = {**complete, "result_snapshot": snapshot}

    write_run_status(store, **unusable)
    frozen = app.winners(run_id=run_id)

    assert frozen["publication_integrity"] == integrity
    assert frozen["winner_count"] == 0
    assert frozen["phases"] == []

    # The runner can finish its snapshot while a live storage read is in
    # progress. The second branch must apply the same winner suppression to
    # the snapshot that replaced that temporary live view.
    write_run_status(store, **{**unusable, "result_snapshot_state": "pending"})
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: True)
    finalized = False

    def finalize_during_live_read(
        experiment: Experiment, **kwargs: object
    ) -> tuple[EngineStatus, list[PhaseWinnerView]]:
        nonlocal finalized
        result = read_result(experiment, **kwargs)
        assert not finalized
        finalized = True
        write_run_status(store, **unusable)
        return result

    monkeypatch.setattr("phasesweep.mcp.tools.read_result", finalize_during_live_read)
    completed_during_read = app.winners(run_id=run_id)

    assert finalized
    assert completed_during_read["publication_integrity"] == integrity
    assert completed_during_read["winner_count"] == 0
    assert completed_during_read["phases"] == []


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
    "failed": {
        "code": "publication_corrupt",
        "stage": "preflight",
        "retryable": False,
        "actor": "operator",
        "remediation": (
            "The experiment's last published result no longer validates. Ask the operator to "
            "inspect it with `phasesweep status CONFIG` and restore it."
        ),
    },
    "permission_denied": {
        "code": "publication_unreadable",
        "stage": "preflight",
        "retryable": False,
        "actor": "operator",
        "remediation": (
            "This server cannot read the experiment's published result (not necessarily "
            "corrupt). Ask the operator to read it as the publishing user or restore the "
            "server's read permission."
        ),
    },
}


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
@pytest.mark.parametrize("integrity", ["failed", "permission_denied"])
def test_unusable_publication_carries_the_operators_step(
    published_run: PublishedRunTerminal,
    monkeypatch: pytest.MonkeyPatch,
    integrity: str,
    read_tool: str,
) -> None:
    """A run with no failure of its own over an unusable publication reports that publication's step, with winners withheld."""
    app, _registry, store, handle, complete = published_run
    snapshot = json.loads(json.dumps(complete["result_snapshot"]))
    snapshot["status"]["publication_integrity"] = integrity
    write_run_status(store, **{**complete, "result_snapshot": snapshot})
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)

    payload = _read_run_tool(app, read_tool, handle.run_id)

    assert payload["publication_integrity"] == integrity
    if read_tool == "winners":
        assert (payload["winner_count"], payload["phases"]) == (0, [])
        failure = payload["failure"]
    else:
        assert payload["run"]["state"] == "succeeded"
        failure = payload["run"]["failure"]
    assert failure == _PUBLICATION_FAILURES[integrity]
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


def _overwrite_the_winner(experiment: Experiment, run_id: str) -> None:
    """Replace the live winner artifact of ``run_id`` with unreadable content."""
    _generation_winner_path(experiment, run_id, "p").write_text("broken: true\n")


def _remove_the_publication_pointer(experiment: Experiment, run_id: str) -> None:
    """Delete the live last-successful-generation pointer (``run_id`` is unused)."""
    _last_successful_generation_path(experiment).unlink()


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_overwrite_the_winner, id="later_artifact_corruption"),
        pytest.param(_remove_the_publication_pointer, id="publication_pointer_removal"),
    ],
)
@pytest.mark.integration
def test_run_scoped_snapshot_survives_live_publication_damage(
    tmp_path: Path,
    damage: Callable[[Experiment, str], None],
) -> None:
    """Frozen run reads stay ok after the live winner or publication pointer is damaged."""
    run_id, _trainer, write_srv_config, catalog = _record_published_run_snapshot(tmp_path)
    app, _registry, _store = make_mcp_app(catalog)
    experiment = app._registry.get("srv").experiment
    damage(experiment, run_id)

    status = GetRunStatusResult.model_validate(app.status(run_id=run_id))
    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert status.publication_integrity == "ok"
    assert status.is_published is True
    assert status.phases[0].winner_present is True
    assert results.publication_integrity == "ok"
    assert results.winner_count == 1


@pytest.mark.integration
def test_run_scoped_snapshot_keeps_captured_generation_pointers(tmp_path: Path) -> None:
    run_id, _trainer, config, catalog = _record_published_run_snapshot(tmp_path)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    later_failed_id = "srv-later-failed"
    _write_generation_state(
        experiment,
        generation_id=later_failed_id,
        state="failed",
        from_phase=None,
        publish_current=True,
        error_class="RuntimeError",
    )
    app, _registry, _store = make_mcp_app(catalog)

    after_failure = GetRunStatusResult.model_validate(app.status(run_id=run_id))

    assert after_failure.current_generation_id == run_id
    assert after_failure.published_generation_id == run_id
    assert after_failure.represented_generation_id == run_id
    assert after_failure.is_published is True

    later_published_id = "srv-later-published"
    run_experiment(experiment, generation_id=later_published_id)

    after_publication = GetRunStatusResult.model_validate(app.status(run_id=run_id))

    assert after_publication.current_generation_id == run_id
    assert after_publication.published_generation_id == run_id
    assert after_publication.represented_generation_id == run_id
    assert after_publication.is_published is True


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


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
def test_run_scoped_read_keeps_complete_snapshot_under_cleanup_reservation(
    published_run: PublishedRunTerminal,
    read_tool: str,
) -> None:
    """Cleanup uncertainty reserves the run without erasing its frozen result."""
    app, _registry, store, handle, terminal = published_run
    run_id = handle.run_id
    store.config_snapshot_path(run_id).unlink()
    write_run_status(store, **{**terminal, "cleanup_confirmed": False})
    store.mark_cleanup_uncertain(handle)
    logs_before = tree_snapshot(store.log_path(run_id).parent)

    payload: GetRunResultsResult | GetRunStatusResult | AwaitRunResult
    if read_tool == "winners":
        results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))
        assert results.winner_count == 1
        payload = results
    else:
        payload = (
            AwaitRunResult.model_validate(asyncio.run(app.await_run(run_id)))
            if read_tool == "await_run"
            else GetRunStatusResult.model_validate(app.status(run_id=run_id))
        )
        assert payload.phases[0].winner_present is True
        assert payload.run is not None
        assert payload.run.state == "running"
        assert payload.run.recovery_required is True
    assert payload.result_source == "frozen_run_snapshot"
    assert payload.publication_integrity == "ok"
    assert payload.represented_generation_id == run_id
    assert tree_snapshot(store.log_path(run_id).parent) == logs_before


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
def test_run_whose_upload_cleanup_is_unconfirmed_names_the_operator_steps(
    published_run: PublishedRunTerminal,
    read_tool: str,
) -> None:
    """A succeeded run with no recorded failure and unconfirmed cleanup reads sync-tracking then recover-run, with winners readable until recovery is confirmed.

    The step is unscoped: the worker may have been sending an earlier generation's recovered
    outcome, whose record a sync scoped to this run's generation leaves pending.
    """
    app, _registry, store, handle, terminal = published_run
    run_id = handle.run_id
    assert terminal.get("failure") is None
    write_run_status(store, **{**terminal, "cleanup_confirmed": False})
    stored_status = store.status_path(run_id).read_bytes()

    payload = _read_run_tool(app, read_tool, run_id)

    if read_tool == "winners":
        assert payload["winner_count"] == 1
        failure = payload["failure"]
    else:
        assert payload["run"]["state"] == "running"
        assert payload["run"]["recovery_required"] is True
        assert payload["phases"][0]["winner_present"] is True
        failure = payload["run"]["failure"]
    assert payload["result_source"] == "frozen_run_snapshot"
    assert payload["publication_integrity"] == "ok"
    assert payload["represented_generation_id"] == run_id
    assert failure is not None
    assert failure["code"] == "cleanup_uncertain"
    assert failure["actor"] == "operator"
    assert failure["retryable"] is False
    remediation = failure["remediation"]
    assert "`phasesweep sync-tracking CONFIG`" in remediation
    assert "--generation" not in remediation
    assert remediation.index("sync-tracking") < remediation.index("phasesweep mcp recover-run")
    assert store.status_path(run_id).read_bytes() == stored_status

    record_confirmed_recovery(store, handle)

    settled = _read_run_tool(app, read_tool, run_id)
    if read_tool == "winners":
        assert settled["winner_count"] == 1
        assert settled["failure"] is None
    else:
        assert settled["run"]["state"] == "succeeded"
        assert settled["run"]["recovery_required"] is False
        assert settled["run"]["failure"] is None


@pytest.mark.parametrize("snapshot", ["frozen", "unavailable"])
def test_recorded_cleanup_failure_stops_asking_for_recovery_once_recovery_is_confirmed(
    tmp_path: Path,
    published_run: PublishedRunTerminal,
    snapshot: str,
) -> None:
    """A recorded cleanup_uncertain failure asks for recover-run until recovery is confirmed, then says cleanup is settled, in the failure or beneath its snapshot refusal."""
    if snapshot == "frozen":
        app, _registry, store, handle, terminal = published_run
        failure = cleanup_uncertain_payload([], run_id=handle.run_id)
        write_run_status(
            store,
            **{
                **terminal,
                "returncode": 1,
                "error_class": "UnsafeProcessCleanupError",
                "cleanup_confirmed": False,
                "failure": failure,
            },
        )
    else:
        config, app, registry, store = side_effect_app(tmp_path)
        handle = stage_dead_run(
            store, "srv-recorded-cleanup", config, registry.get("srv").id, cleanup_uncertain=False
        )
        failure = cleanup_uncertain_payload([], run_id=handle.run_id)
        write_unsafe_cleanup_status(store, handle.run_id, failure=failure)
    run_id = handle.run_id
    stored_status = store.status_path(run_id).read_bytes()

    before = app.status(run_id=run_id)["run"]

    assert before["recovery_required"] is True
    assert before["failure"] == failure
    assert f"recover-run --state-dir STATE_DIR --run-id {run_id}`" in failure["remediation"]
    assert "`--confirm` before another launch" in before["failure"]["remediation"]

    record_confirmed_recovery(store, handle)

    after = app.status(run_id=run_id)["run"]

    assert after["state"] == "failed"
    assert after["recovery_required"] is False
    recorded = after["failure"] if snapshot == "frozen" else after["failure"]["cause"]
    assert recorded["code"] == "cleanup_uncertain"
    assert recorded["remediation"] != failure["remediation"]
    assert "settled this run's process cleanup" in recorded["remediation"]
    assert "before another launch" not in recorded["remediation"]
    if snapshot == "unavailable":
        assert after["failure"]["code"] == "result_snapshot_unavailable"
    assert store.status_path(run_id).read_bytes() == stored_status


@pytest.mark.parametrize("read_tool", ["status", "winners", "await_run"])
def test_a_stopped_run_awaiting_cleanup_recovery_gives_no_read_tool_live_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_tool: str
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
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)
    observed = store.observe(handle)
    assert (observed.state, observed.recovery_required) == ("running", True)

    payload = _read_run_tool(app, read_tool, handle.run_id)

    assert payload["result_source"] == "terminal_snapshot_unavailable"
    if read_tool == "winners":
        assert payload["winner_count"] == 0
    else:
        assert payload["phases"][0]["trial_data_available"] is False
        assert payload["phases"][0]["winner_present"] is False


@pytest.mark.parametrize("read_tool", ["status", "await_run"])
def test_run_scoped_status_refreshes_state_when_snapshot_finishes(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch, read_tool: str
) -> None:
    """A pending-to-complete write cannot pair terminal facts with running state."""
    app, _registry, store, handle, complete = published_run
    run_id = handle.run_id
    write_run_status(store, **{**complete, "result_snapshot_state": "pending"})
    monkeypatch.setattr(store, "runner_may_be_alive", lambda _handle, **_view: True)
    original_load_config = app._load_run_experiment
    finalized = False

    def finish_after_config_snapshot(saved: RunHandle) -> Experiment:
        nonlocal finalized
        experiment = original_load_config(saved)
        if not finalized:
            assert store.observe(saved).state == "running"
            finalized = True
            write_run_status(store, **complete)
        return experiment

    monkeypatch.setattr(app, "_load_run_experiment", finish_after_config_snapshot)
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)

    payload = _read_run_tool(app, read_tool, run_id)

    assert finalized
    assert payload["result_source"] == "frozen_run_snapshot"
    assert payload["run"]["state"] == "succeeded"
    assert payload["run"]["recovery_required"] is False
    if read_tool != "status":
        assert payload["reason"] == "terminal"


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
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)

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
    ) -> tuple[EngineStatus, list[PhaseWinnerView]]:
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
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)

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


@pytest.mark.parametrize("read_tool", ["status", "await_run"])
def test_run_scoped_status_refreshes_cleanup_added_after_frozen_snapshot(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch, read_tool: str
) -> None:
    """A frozen result can coexist with cleanup uncertainty added during the read."""
    app, _registry, store, handle, complete = published_run
    run_id = handle.run_id
    marked = False

    def reserve_after_drift_check(
        experiment: Experiment, fingerprint: str | None, *, phase_count: int
    ) -> bool | None:
        nonlocal marked
        matches = _recorded_config_matches(experiment, fingerprint, phase_count=phase_count)
        if not marked:
            assert store.observe(handle).state == "succeeded"
            marked = True
            write_run_status(store, **{**complete, "cleanup_confirmed": False})
            store.mark_cleanup_uncertain(handle)
        return matches

    monkeypatch.setattr("phasesweep.mcp.tools._recorded_config_matches", reserve_after_drift_check)
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)

    payload = _read_run_tool(app, read_tool, run_id)

    assert marked
    assert payload["result_source"] == "frozen_run_snapshot"
    assert payload["run"]["state"] == "running"
    assert payload["run"]["recovery_required"] is True
    if read_tool == "await_run":
        assert payload["reason"] == "recovery_required"


def test_in_flight_winners_apply_a_reloaded_visibility_policy(
    published_run: PublishedRunTerminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog revocation during a frozen result read redacts the response."""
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
    before = GetRunResultsResult.model_validate(app.winners(run_id))
    assert before.phases[0].params["lr"] != "<redacted>"

    def revoke_during_comparison(
        experiment: Experiment, fingerprint: str | None, *, phase_count: int
    ) -> bool | None:
        write_srv_catalog(catalog_dir, config, visible_params="none")
        listed = app.list_experiments()
        assert listed["catalog_status"]["stale"] is False
        return _recorded_config_matches(experiment, fingerprint, phase_count=phase_count)

    monkeypatch.setattr("phasesweep.mcp.tools._recorded_config_matches", revoke_during_comparison)

    results = GetRunResultsResult.model_validate(app.winners(run_id))

    assert results.result_source == "frozen_run_snapshot"
    assert results.phases[0].params == {"lr": "<redacted>"}


@pytest.mark.integration
def test_published_results_keep_their_objective_evidence_after_an_extractor_swap(
    tmp_path: Path,
) -> None:
    """A published result reports the extractor kind it was produced with, not the current one.

    A log-scraped winner labeled json_envelope after a config swap would claim a
    reader that run never used.
    """
    run_id, trainer, config, catalog = _record_published_run_snapshot(tmp_path)
    assert drift_experiment(tmp_path, trainer).metric.extractor.type == "log_regex"

    write_experiment_config(
        config,
        drift_experiment(
            tmp_path,
            trainer,
            extractor=JsonEnvelopeExtractor(
                type="json_envelope",
                path="r.json",
                objective_name="x",
                split="test",
                policy="test",
            ),
        ),
    )
    app, _registry, _store = make_mcp_app(catalog)

    results = GetRunResultsResult.model_validate(app.winners(run_id=run_id))

    assert results.metric.objective_evidence.model_dump() == {"kind": "log_regex"}
    assert results.published_config_matches_current is False


@pytest.mark.integration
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
    ("launch_policy", "current_policy", "visible"),
    [
        pytest.param("none", "all", False, id="later-loosening-cannot-reveal"),
        pytest.param("all", "none", False, id="later-tightening-redacts"),
        pytest.param(["lr"], "all", True, id="launch-allowlist-remains-visible"),
        pytest.param("all", ["lr"], True, id="current-allowlist-restricts"),
    ],
)
@pytest.mark.integration
def test_run_winner_visibility_intersects_launch_and_restarted_catalog_policy(
    tmp_path: Path,
    launch_policy: object,
    current_policy: object,
    visible: bool,
) -> None:
    trainer = write_constant_trainer(tmp_path)
    experiment = drift_experiment(tmp_path, trainer)
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, experiment)
    catalog = write_srv_catalog(tmp_path, config, visible_params=launch_policy)
    launch_registry = Registry.load(catalog)
    store = RunStore(launch_registry.state_dir)
    reg = launch_registry.get("srv")
    run_id = "srv-historical"
    stage_live_run(store, run_id, config, reg.id, visible_params_at_launch=reg.visible_params)
    run_experiment(experiment, generation_id=run_id)
    (published,) = read_result(experiment)[1]
    expected = published.params["lr"] if visible else "<redacted>"

    write_srv_catalog(tmp_path, config, visible_params=current_policy)
    restarted = PhaseSweepMCP(Registry.load(catalog), store)

    assert restarted.winners(run_id=run_id)["phases"][0]["params"]["lr"] == expected


def test_list_experiments_pages_catalog(tmp_path: Path) -> None:
    configs = {f"srv{i}": write_srv_config(tmp_path, name=f"srv{i}") for i in range(3)}
    registry = Registry.load(write_mcp_catalog(tmp_path, configs))
    store = RunStore(registry.state_dir)
    app = PhaseSweepMCP(registry, store)

    first = app.list_experiments(limit=2)
    assert [item["id"] for item in first["experiments"]] == ["srv0", "srv1"]
    assert first["total_count"] == 3
    assert first["next_cursor"] == "2"

    second = app.list_experiments(limit=2, cursor=first["next_cursor"])
    assert [item["id"] for item in second["experiments"]] == ["srv2"]
    assert second["total_count"] == 3
    assert second["next_cursor"] is None

    with pytest.raises(McpToolError, match="invalid cursor"):
        app.list_experiments(cursor="not-a-cursor")
    with pytest.raises(McpToolError, match="invalid cursor"):
        app.list_experiments(cursor="-1")
    refused = call_mcp_tool(app, TOOL_LIST_EXPERIMENTS, {"limit": 0})
    assert refused.isError


def test_explain_config_returns_entries_and_closest(tmp_path: Path) -> None:
    """A known key returns its subtree, an unknown one the nearest keys, and neither touches the catalog."""
    app, _registry, _store = make_mcp_app(write_srv_catalog(tmp_path, write_srv_config(tmp_path)))

    sampler = app.explain_config("phases[].sampler")
    assert sampler["found"] is True
    assert sampler["closest"] == []
    paths = [entry["path"] for entry in sampler["entries"]]
    assert paths[0] == "phases[].sampler"
    assert "phases[].sampler.type" in paths
    assert app.explain_config("phases.0.sampler") == {**sampler, "key": "phases.0.sampler"}
    first = sampler["entries"][0]
    assert set(first) == {"path", "signature", "section", "description"}
    assert first["section"] == "Phases"
    assert "\n" in sampler["entries"][1]["description"]
    assert [(group["kind"], group["name"]) for group in sampler["rules"]] == [("section", "Phases")]

    variants = app.explain_config("metric.extractor.path")
    assert {"metric.extractor[type=json].path", "metric.extractor[type=json_envelope].path"} <= {
        entry["path"] for entry in variants["entries"]
    }

    missing = app.explain_config("inherit_env")
    assert missing == {
        "key": "inherit_env",
        "found": False,
        "rules": [],
        "entries": [],
        "closest": ["execution.inherit_env"],
        "notes": "",
    }
    assert sampler["notes"] == ""
    assert app.explain_config("zzzzzz")["closest"] == []
    assert app.explain_config(".")["found"] is False

    # No path or catalog value reaches the agent.
    assert str(tmp_path) not in json.dumps([sampler, variants, missing])


def test_explain_config_without_a_key_lists_top_level_keys_and_needs_no_catalog() -> None:
    """The index returns each top-level key once with one sentence, from the class alone."""
    index = PhaseSweepMCP.explain_config(None)
    assert index["found"] is True
    assert index["key"] is None
    paths = [entry["path"] for entry in index["entries"]]
    assert paths[:4] == ["experiment", "trial_command", "metric", "phases"]
    assert len(paths) == len(set(paths))
    assert all("." not in path for path in paths)
    assert all("\n" not in entry["description"] for entry in index["entries"])
    assert PhaseSweepMCP.explain_config("  ")["entries"] == index["entries"]
    assert index["notes"] == "\n".join(reference_notes())
    assert "Paths: a relative workdir" in index["notes"]
    assert PhaseSweepMCP.explain_config("  ")["notes"] == index["notes"]


def test_latest_run_returns_one_computed_reattachment_handle(tmp_path: Path) -> None:
    config = write_srv_config(tmp_path)
    app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))

    assert app.latest_run("srv") == {
        "experiment_id": "srv",
        "found": False,
        "run": None,
        "catalog_status": {"stale": False, "reload_refusal": None, "remediation": None},
    }

    handle = make_run_handle(
        run_id="srv-current",
        experiment_id=registry.get("srv").id,
        config_sha256=registry.get("srv").config_sha256,
    )
    store.create(handle)

    result = app.latest_run("srv")
    assert result["found"] is True
    assert result["run"] == {
        "run_id": handle.run_id,
        "state": "running",
        "started_at": handle.started_at,
        "recovery_required": False,
        "runner_observable": True,
        "failure": None,
    }


def test_read_tools_use_live_view_while_result_snapshot_is_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, app, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    run_id = "srv-live-pending-finalization"
    stage_live_run(store, run_id, config, reg.id)
    write_run_status(
        store,
        run_id,
        returncode=0,
        error_class=None,
        cleanup_confirmed=True,
        result_snapshot_state="pending",
    )

    status = app.status(run_id=run_id)
    winners = app.winners(run_id=run_id)
    monkeypatch.setattr("phasesweep.mcp.tools.AWAIT_MIN_TIMEOUT_SECONDS", 0)
    awaited = asyncio.run(app.await_run(run_id, timeout_seconds=0))

    for payload in (status, awaited):
        assert payload["result_source"] == "current_shared_study"
        assert payload["run"]["state"] == "running"
        assert payload["run"]["recovery_required"] is False
    assert winners["result_source"] == "current_shared_study"
    assert winners["represented_generation_id"] == run_id
    assert awaited["reason"] == "timeout"


@pytest.mark.parametrize("failed", [False, True], ids=["live", "aborted"])
@pytest.mark.integration
def test_unpublished_winner_reads_keep_failure_without_duplicate_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    """Run reads expose state and failure without a redundant continuation field."""
    app, registry, store, handle, terminal = _published_run_terminal(tmp_path)
    _remove_the_publication_pointer(registry.get("srv").experiment, handle.run_id)
    snapshot = RunResultSnapshot.model_validate(terminal["result_snapshot"])
    snapshot.status.is_published = False
    snapshot.status.published_generation_id = None
    snapshot.status.publication_integrity = "absent"
    failure = FailurePayload(
        code="trials_failed",
        stage="execution",
        retryable=True,
        actor="agent",
        remediation="Fix the trainer, then raise phases.b.n_trials before rerunning.",
    ).model_dump(mode="json", exclude_none=True)
    write_run_status(
        store,
        handle.run_id,
        returncode=1 if failed else 0,
        cleanup_confirmed=True,
        failure=failure if failed else None,
        result_snapshot_state="complete" if failed else "pending",
        result_snapshot=snapshot.model_dump(mode="json"),
    )
    if not failed:
        monkeypatch.setattr(store, "runner_may_be_alive", lambda *_args, **_kwargs: True)

    for tool in ("get_run_status", "get_run_results"):
        result = call_mcp_tool(app, tool, {"run_id": handle.run_id})
        assert not result.isError, result
        assert "continuation" not in result.structuredContent
        payload = result.structuredContent
        recorded = payload["run"]["failure"] if tool == "get_run_status" else payload["failure"]
        if failed:
            assert recorded["code"] == failure["code"]
            assert recorded["remediation"] == failure["remediation"]
        else:
            assert recorded is None
