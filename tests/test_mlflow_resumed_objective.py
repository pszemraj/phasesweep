"""An MLflow rerun in its trial's directory is scored from the evidence any of the trial's runs hold."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from phasesweep.evidence.baseline import EvidenceBaseline
from phasesweep.evidence.evaluation import (
    ExtractorError,
    NothingToScoreError,
    TrialContext,
    run_extractor,
)
from phasesweep.evidence.mlflow import observation_id
from phasesweep.evidence.models import MlflowExtractor, MlflowRequiredGate
from phasesweep.runtime.json import JsonObject
from phasesweep.tracking import session
from phasesweep.tracking.mlflow import _capture
from tests.tracking_helpers import (
    bind_mlflow_attempt,
    mlflow_binding,
    mlflow_run,
    run_mlflow_worker_in_process,
)

_OBJECTIVE = MlflowExtractor(type="mlflow", metric_key="eval/loss", select="step", step=100)


def _rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    earlier_steps: list[tuple[int, float]],
    run_mode: str = "managed",
    gate: MlflowRequiredGate | None = None,
    own_metrics: dict[str, float] | None = None,
    earlier_status: str = "FINISHED",
    empty_newer: bool = False,
) -> tuple[dict[str, str | int], TrialContext]:
    """Bind a rerun in a reused directory whose own run logged ``own_metrics``, over one earlier run.

    The earlier run logged ``eval/loss`` at ``earlier_steps``, ``n_params``, the param ``lr``
    and the tag ``dataset``; the fake MLflow serves the runs to an in-process worker. With
    ``empty_newer``, a newer earlier attempt bound run ``empty``, which logged nothing.

    :param Path tmp_path: The attempt directory.
    :param pytest.MonkeyPatch monkeypatch: Replaces the MLflow client and worker launch.
    :param list[tuple[int, float]] earlier_steps: The earlier run's objective history.
    :param str run_mode: Ownership of both runs, defaults to ``managed``.
    :param MlflowRequiredGate | None gate: Optional gate in the query, defaults to None.
    :param dict[str, float] | None own_metrics: What the rerun's own run logged, defaults to
        nothing.
    :param str earlier_status: The earlier run's MLflow status, defaults to ``FINISHED``.
    :param bool empty_newer: Add a newer earlier attempt whose run logged nothing, defaults to
        False.
    :return tuple[dict[str, str | int], TrialContext]: The earlier binding and the rerun's context.
    """
    import mlflow

    binding, ctx = bind_mlflow_attempt(tmp_path)
    binding = {**binding, "run_mode": run_mode}
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    session.write_record(
        directory / session.EXPECTED_BINDING_FILE,
        {k: v for k, v in binding.items() if k != "run_id"},
    )
    session.write_record(directory / session.BINDING_FILE, binding)
    prior = {**binding, "run_id": "stopped", "generation_id": "d" * 32, "attempt_id": "e" * 32}
    session.write_record(
        session.attempt_tracking_dir(tmp_path, "d" * 32, "e" * 32) / session.BINDING_FILE, prior
    )
    attempts = [("d" * 32, "e" * 32)]
    newer = {**binding, "run_id": "empty", "generation_id": "f" * 32, "attempt_id": "a" * 32}
    if empty_newer:
        attempts.append(("f" * 32, "a" * 32))
        session.write_record(
            session.attempt_tracking_dir(tmp_path, "f" * 32, "a" * 32) / session.BINDING_FILE,
            newer,
        )
    selections = [_OBJECTIVE]
    if gate is not None:
        selections += [
            MlflowExtractor(type="mlflow", metric_key=k, select="last") for k in gate.metrics
        ]
    ctx = dataclasses.replace(
        ctx,
        baseline=EvidenceBaseline(True, {}, 1.0),
        earlier_attempts=tuple(attempts),
        mlflow_query={
            "revision": 1,
            "objective": _OBJECTIVE.model_dump(),
            "constraints": {},
            "gates": [] if gate is None else [gate.model_dump()],
            "selections": {observation_id(s): s.model_dump() for s in selections},
        },
    )
    own = mlflow_run(binding)
    own.data.metrics = dict(own_metrics or {})
    earlier = mlflow_run(
        prior, status=earlier_status, metrics={"eval/loss": earlier_steps[-1][1], "n_params": 42.0}
    )
    earlier.data.params = {"lr": "0.1"}
    earlier.data.tags = {**earlier.data.tags, "dataset": "v2"}
    histories = {
        ("native-id", "eval/loss"): [],
        ("empty", "eval/loss"): [],
        ("stopped", "eval/loss"): [
            SimpleNamespace(value=v, step=s, timestamp=s) for s, v in earlier_steps
        ],
        ("stopped", "n_params"): [SimpleNamespace(value=42.0, step=0, timestamp=1)],
    }
    empty = mlflow_run(newer)
    empty.data.metrics = {}
    client = SimpleNamespace(
        get_run={"native-id": own, "stopped": earlier, "empty": empty}.__getitem__,
        get_metric_history=lambda run_id, key: histories[run_id, key],
    )
    monkeypatch.setattr(mlflow, "MlflowClient", lambda tracking_uri: client)
    run_mlflow_worker_in_process(monkeypatch)
    return prior, ctx


@pytest.mark.parametrize("earlier_reaches_the_step", [True, False], ids=["held", "absent"])
def test_an_empty_managed_rerun_scores_the_selected_point_its_earlier_run_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier_reaches_the_step: bool
) -> None:
    """A managed rerun in its trial's directory whose own run logged nothing is scored from the selected point in its earlier attempt's run, names that run as the source, marks the result as an earlier attempt's and keeps its own run as the capture's binding; when the merged history lacks the point, the attempt leaves nothing to score."""
    steps = [(50, 0.5), (100, 0.25)] if earlier_reaches_the_step else [(50, 0.5)]
    prior, ctx = _rerun(tmp_path, monkeypatch, earlier_steps=steps)
    provenance: JsonObject = {}
    if not earlier_reaches_the_step:
        with pytest.raises(NothingToScoreError, match="step 100"):
            run_extractor(ctx, _OBJECTIVE, provenance=provenance)
        assert ctx.earlier_files == []
        return
    assert run_extractor(ctx, _OBJECTIVE, provenance=provenance) == 0.25
    source = provenance["source"]
    assert isinstance(source, dict) and source["run_id"] == "stopped"
    assert source["evaluation"] == {"progress": {"axis": "step", "value": 100}, "timestamp": 100}
    assert ctx.earlier_files == ["mlflow:stopped"]
    capture = provenance["remote_capture"]
    assert isinstance(capture, dict) and capture["binding"]["run_id"] == "native-id"
    assert capture["earlier_bindings"] == [prior]
    assert "objective_run_id" not in capture


@pytest.mark.parametrize("run_mode", ["managed", "trainer"])
def test_a_rerun_that_logged_other_metrics_but_not_the_objective_is_not_scored_from_an_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_mode: str
) -> None:
    """A rerun whose own run logged a metric but not the objective ran without reporting it, so the point its earlier attempt's run holds is not its result: it leaves nothing to score, and a metric PhaseSweep delivered to the run does not count as the trainer's."""
    logged = {"train/loss": 0.4, "phasesweep.objective": 0.9}
    _, ctx = _rerun(
        tmp_path, monkeypatch, earlier_steps=[(100, 0.25)], run_mode=run_mode, own_metrics=logged
    )
    with pytest.raises(NothingToScoreError, match="though its trainer logged train/loss,"):
        run_extractor(ctx, _OBJECTIVE)
    assert ctx.earlier_files == []


def test_a_rerun_holding_only_delivered_metrics_is_scored_from_its_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun's run that holds only the ``phasesweep.*`` metrics an earlier reading delivered logged nothing of its trainer's, so a later reading still scores it from its earlier attempt's run."""
    _, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        own_metrics={"phasesweep.objective": 0.25},
    )
    assert run_extractor(ctx, _OBJECTIVE) == 0.25
    assert ctx.earlier_files == ["mlflow:stopped"]


def test_an_empty_rerun_meets_its_gate_from_the_earlier_runs_metric_param_and_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun whose own run logged nothing passes an ``mlflow_required`` gate on the metric, param and tag its trial's earlier run logged, and the capture keeps those values."""
    gate = MlflowRequiredGate(
        type="mlflow_required", metrics=["n_params"], params=["lr"], tags=["dataset"]
    )
    _, ctx = _rerun(tmp_path, monkeypatch, earlier_steps=[(100, 0.25)], gate=gate)
    provenance: JsonObject = {}
    assert run_extractor(ctx, _OBJECTIVE, provenance=provenance) == 0.25
    capture = provenance["remote_capture"]
    assert isinstance(capture, dict)
    assert (capture["params"], capture["tags"]) == ({"lr": "0.1"}, {"dataset": "v2"})
    n_params = MlflowExtractor(type="mlflow", metric_key="n_params", select="last")
    assert capture["observations"][observation_id(n_params)]["value"] == 42.0


def test_an_unbound_rerun_keeps_required_metadata_from_the_newest_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer run's required metadata wins even when an older run supplies the score."""
    import mlflow

    gate = MlflowRequiredGate(type="mlflow_required", params=["lr"], tags=["dataset"])
    prior, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        run_mode="trainer",
        gate=gate,
        empty_newer=True,
    )
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    (directory / session.BINDING_FILE).unlink()
    client = mlflow.MlflowClient(tracking_uri="http://localhost:5000")
    newer = client.get_run("empty")
    newer.data.params["lr"] = "0.2"
    newer.data.tags["dataset"] = "v3"

    assert run_extractor(ctx, _OBJECTIVE) == 0.25
    assert ctx.mlflow_capture["binding"] == prior
    assert (ctx.mlflow_capture["params"], ctx.mlflow_capture["tags"]) == (
        {"lr": "0.2"},
        {"dataset": "v3"},
    )


def test_an_unbound_rerun_is_not_scored_past_a_newer_run_that_trained_without_the_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer-owned rerun that bound no run stands on its trial's newest earlier run with trainer metrics; when that run trained without reporting the objective, the point an older run holds is not the trial's result and the rerun leaves nothing to score."""
    import mlflow

    _, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        run_mode="trainer",
        empty_newer=True,
    )
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    (directory / session.BINDING_FILE).unlink()
    client = mlflow.MlflowClient(tracking_uri="http://localhost:5000")
    client.get_run("empty").data.metrics["train/loss"] = 0.4

    expected = (
        "The rerun bound no MLflow run, and its trial's newest earlier run is without metric "
        "'eval/loss' though its trainer logged train/loss,"
    )
    with pytest.raises(NothingToScoreError, match=expected):
        run_extractor(ctx, _OBJECTIVE)
    assert ctx.earlier_files == []


def test_a_trainer_owned_rerun_without_the_point_anywhere_leaves_nothing_to_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer-owned rerun in its trial's directory whose run and earlier run both lack the selected point leaves nothing to score; the same read outside a reused directory fails as an ordinary extractor error."""
    _, ctx = _rerun(tmp_path, monkeypatch, earlier_steps=[(50, 0.5)], run_mode="trainer")
    with pytest.raises(NothingToScoreError, match="step 100"):
        run_extractor(ctx, _OBJECTIVE)
    fresh = dataclasses.replace(ctx, baseline=EvidenceBaseline(False, {}), earlier_files=[])
    with pytest.raises(ExtractorError, match="step 100") as raised:
        run_extractor(fresh, _OBJECTIVE)
    assert type(raised.value) is ExtractorError


def test_a_rerun_that_bound_no_run_says_so_when_its_earlier_runs_lack_a_required_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer-owned rerun that bound no run, read from an earlier run without a gate's metric, fails naming the rerun and its earlier runs, not a finished run of its own."""
    gate = MlflowRequiredGate(type="mlflow_required", metrics=["absent"])
    _, ctx = _rerun(
        tmp_path, monkeypatch, earlier_steps=[(100, 0.25)], run_mode="trainer", gate=gate
    )
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    (directory / session.BINDING_FILE).unlink()
    expected = (
        "The rerun bound no MLflow run, and its trial's earlier runs are without metric 'absent'"
    )
    with pytest.raises(ExtractorError, match=expected):
        run_extractor(ctx, _OBJECTIVE)


@pytest.mark.parametrize("empty_newer", [False, True], ids=["one_run", "newer_empty_run"])
def test_a_trainer_owned_rerun_that_never_bound_a_run_is_scored_from_its_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_newer: bool
) -> None:
    """A trainer-owned rerun in its trial's directory that exits without binding a run is scored from its trial's newest earlier run its trainer logged to, passing over a newer run that logged nothing, and the capture names that run as its binding and the objective's source; outside a reused directory it fails."""
    prior, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        run_mode="trainer",
        empty_newer=empty_newer,
    )
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    (directory / session.BINDING_FILE).unlink()
    fresh = dataclasses.replace(
        ctx, baseline=EvidenceBaseline(False, {}), mlflow_capture={}, earlier_files=[]
    )
    provenance: JsonObject = {}
    assert run_extractor(ctx, _OBJECTIVE, provenance=provenance) == 0.25
    capture = provenance["remote_capture"]
    assert isinstance(capture, dict)
    assert capture["binding"] == prior
    assert [b["run_id"] for b in capture["earlier_bindings"]] == (["empty"] if empty_newer else [])
    assert ctx.earlier_files == ["mlflow:stopped"]
    with pytest.raises(ExtractorError, match="never bound") as raised:
        run_extractor(fresh, _OBJECTIVE)
    assert type(raised.value) is ExtractorError


@pytest.mark.parametrize("bound", [True, False], ids=["empty_run", "no_run"])
def test_a_trainer_owned_rerun_is_scored_from_an_earlier_run_its_trainer_never_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    """A trainer-owned rerun that logged nothing, or bound no run, is scored from the selected point an earlier run its interruption left RUNNING holds: the rerun's exit 0 says the training is complete, and the run's MLflow status is not consulted."""
    _, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        run_mode="trainer",
        earlier_status="RUNNING",
    )
    if not bound:
        directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
        (directory / session.BINDING_FILE).unlink()
    provenance: JsonObject = {}
    assert run_extractor(ctx, _OBJECTIVE, provenance=provenance) == 0.25
    assert ctx.earlier_files == ["mlflow:stopped"]
    capture = provenance["remote_capture"]
    assert isinstance(capture, dict)
    assert capture["binding"]["run_id"] == ("native-id" if bound else "stopped")


def test_a_stand_in_that_logs_and_finishes_during_capture_is_read_again() -> None:
    """When the run standing in for an unbound rerun logs a point and finishes while its history is read, the capture reads it again, so the frozen observation and the status come from one reading."""
    binding = {**mlflow_binding(), "run_mode": "trainer"}
    run = mlflow_run(binding, status="RUNNING", metrics={"loss": 0.5})
    spec = MlflowExtractor(type="mlflow", metric_key="loss", select="last")
    points = [SimpleNamespace(value=0.5, step=1, timestamp=1)]

    def history(_run_id: str, metric: str) -> list[SimpleNamespace]:
        served = list(points)
        if len(points) == 1:
            points.append(SimpleNamespace(value=0.25, step=2, timestamp=2))
            run.info.status = "FINISHED"
            run.data.metrics[metric] = 0.25
        return served

    capture = _capture(
        SimpleNamespace(get_run=lambda _run_id: run, get_metric_history=history),
        {
            "binding": None,
            "earlier": [binding],
            "query": {
                "gates": [],
                "selections": {observation_id(spec): spec.model_dump()},
                "objective": spec.model_dump(),
            },
            "settings": {"timeout_seconds": 10},
            # Already inside the reporting reserve: the second reading still happens.
            "timeout_at": time.monotonic(),
        },
    )

    assert capture["run_state"] == "FINISHED"
    assert capture["observations"][observation_id(spec)]["value"] == 0.25


def test_an_unbound_rerun_reads_an_earlier_run_that_finishes_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A borrowed run's transition to FINISHED leaves its retry's evidence readable."""
    import mlflow

    _, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        run_mode="trainer",
        earlier_status="RUNNING",
    )
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    (directory / session.BINDING_FILE).unlink()
    client = mlflow.MlflowClient(tracking_uri="http://localhost:5000")
    earlier = client.get_run("stopped")
    get_history = client.get_metric_history

    def history(run_id: str, key: str):
        earlier.info.status = "FINISHED"
        return get_history(run_id, key)

    monkeypatch.setattr(client, "get_metric_history", history)
    assert run_extractor(ctx, _OBJECTIVE) == 0.25
    assert ctx.mlflow_capture["run_state"] == "FINISHED"
