"""An MLflow rerun in its trial's directory is scored from the evidence any of the trial's runs hold."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from phasesweep.evidence.baseline import EvidenceBaseline
from phasesweep.evidence.evaluation import (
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


@pytest.mark.parametrize("run_mode", ["managed", "trainer"])
def test_a_rerun_that_logged_other_metrics_but_not_the_objective_is_not_scored_from_an_earlier_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_mode: str
) -> None:
    """A rerun whose own run logged a metric but not the objective ran without reporting it, so the point its earlier attempt's run holds is not its result: it leaves nothing to score, and a metric PhaseSweep delivered to the run does not count as the trainer's."""
    logged = {"train/loss": 0.4, "phasesweep.objective": 0.9}
    _, ctx = _rerun(
        tmp_path, monkeypatch, earlier_steps=[(100, 0.25)], run_mode=run_mode, own_metrics=logged
    )
    with pytest.raises(NothingToScoreError, match=r"; its trainer logged train/loss\."):
        run_extractor(ctx, _OBJECTIVE)
    assert ctx.earlier_files == []


@pytest.mark.parametrize("unbound", [False, True], ids=["bound-managed", "unbound-trainer"])
def test_an_empty_rerun_meets_its_gate_from_the_earlier_runs_metric_param_and_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unbound: bool
) -> None:
    """A rerun can borrow an earlier score and the newest required metadata, when MLflow sampled system metrics in it too."""
    import mlflow

    gate = MlflowRequiredGate(
        type="mlflow_required",
        metrics=[] if unbound else ["n_params"],
        params=["lr"],
        tags=["dataset"],
    )
    prior, ctx = _rerun(
        tmp_path,
        monkeypatch,
        earlier_steps=[(100, 0.25)],
        run_mode="trainer" if unbound else "managed",
        own_metrics={"system/cpu_utilization_percentage": 3.0},
        gate=gate,
        empty_newer=unbound,
    )
    if unbound:
        directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
        (directory / session.BINDING_FILE).unlink()
        newer = mlflow.MlflowClient(tracking_uri="http://localhost:5000").get_run("empty")
        newer.data.params["lr"] = "0.2"
        newer.data.tags["dataset"] = "v3"

    provenance: JsonObject = {}
    assert run_extractor(ctx, _OBJECTIVE, provenance=provenance) == 0.25
    capture = provenance["remote_capture"]
    assert isinstance(capture, dict)
    if unbound:
        capture = ctx.remote_capture()
        assert capture is not None
        assert capture["binding"] == prior
        assert (capture["params"], capture["tags"]) == (
            {"lr": "0.2"},
            {"dataset": "v3"},
        )
    else:
        assert (capture["params"], capture["tags"]) == ({"lr": "0.1"}, {"dataset": "v2"})
        n_params = MlflowExtractor(type="mlflow", metric_key="n_params", select="last")
        assert capture["observations"][observation_id(n_params)]["value"] == 42.0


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
        "This attempt bound no MLflow run, and the trial's earlier run empty has no metric "
        r"'eval/loss'; its trainer logged train/loss\."
    )
    with pytest.raises(NothingToScoreError, match=expected):
        run_extractor(ctx, _OBJECTIVE)
    assert ctx.earlier_files == []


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


@pytest.mark.parametrize(
    ("codes", "expected"),
    [(("same", "same"), 0.01), (("old", "new"), 0.5)],
    ids=["same", "edited"],
)
def test_a_minimum_covers_only_the_runs_that_ran_the_same_code(
    codes: tuple[str, str], expected: float
) -> None:
    """``min`` selects over the bound run and the earlier runs that ran its code, while an exact step is read from whichever run logged it."""
    own = mlflow_binding()
    prior = {**own, "run_id": "stopped", "attempt_id": "e" * 32}
    histories = {"stopped": (1, 0.01), own["run_id"]: (2, 0.5)}
    runs = {
        "stopped": mlflow_run(prior, status="KILLED", metrics={"loss": 0.01}),
        own["run_id"]: mlflow_run(own, metrics={"loss": 0.5}),
    }
    best = MlflowExtractor(type="mlflow", metric_key="loss", select="min")
    first = MlflowExtractor(type="mlflow", metric_key="loss", select="step", step=1)

    def history(run_id: str, _metric: str) -> list[SimpleNamespace]:
        step, value = histories[run_id]
        return [SimpleNamespace(value=value, step=step, timestamp=step)]

    capture = _capture(
        SimpleNamespace(get_run=runs.__getitem__, get_metric_history=history),
        {
            "binding": own,
            "earlier": [prior],
            "code": dict(zip((prior["attempt_id"], own["attempt_id"]), codes, strict=True)),
            "query": {
                "gates": [],
                "selections": {observation_id(s): s.model_dump() for s in (best, first)},
                "objective": best.model_dump(),
            },
            "settings": {"timeout_seconds": 10},
            "timeout_at": time.monotonic() + 10,
        },
    )

    values = {s.select: capture["observations"][observation_id(s)]["value"] for s in (best, first)}
    assert values == {"min": expected, "step": 0.01}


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
            "code": {},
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
