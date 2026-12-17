"""Every published generation delivers its own reading of the attempts it published."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import TrackingTargetUnavailableError
from phasesweep.engine.read import read_status
from phasesweep.engine.run import TerminalReport, run_experiment
from phasesweep.runtime.json import JsonObject
from phasesweep.tracking import mlflow as worker
from phasesweep.tracking import publication, session
from phasesweep.tracking.mlflow import OperationRejectedError, OperationUnavailableError, _publish
from phasesweep.tracking.session import summary_binding_path
from tests.conftest import write_experiment_config
from tests.mcp_helpers import make_mcp_app, stage_dead_run, write_run_status, write_srv_catalog
from tests.tracking_helpers import mlflow_run, remote_mlflow_example


def _reread_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, object], list[JsonObject], str]:
    """Publish one trial read as ``eval/loss`` and return a config that rereads it as ``cost``.

    :return tuple[dict[str, object], list[JsonObject], str]: The rereading config, the uploads
        list and the published attempt's ID.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config.update(storage="auto", phases=config["phases"][:1])
    respond = worker.request_operation

    def capture_cost(request: JsonObject, **kwargs: object) -> JsonObject:
        result = respond(request, **kwargs)
        if request["action"] == "capture":
            for key, observation in result["observations"].items():
                if "cost" in key:
                    observation["value"] = 3.0
        return result

    monkeypatch.setattr(worker, "request_operation", capture_cost)
    monkeypatch.setattr(session, "request_operation", capture_cost)
    winner = run_experiment(Experiment.model_validate(config))["depth"]
    assert winner.attempt_id is not None and winner.metric == 1.0
    reread = deepcopy(config)
    reread["metric"]["extractor"]["metric_key"] = "cost"
    return reread, uploads, winner.attempt_id


def _run_shows(uploads: list[JsonObject], attempt: str) -> tuple[object, object, object]:
    """Fold the uploads to one attempt's run as MLflow keeps them.

    :return tuple[object, object, object]: The last status set, the objective point with the
        newest timestamp, and the metric of the attempt artifact uploaded last.
    """
    sent = [upload for upload in uploads if upload["binding"]["attempt_id"] == attempt]
    readings = [upload for upload in sent if upload["name"] == f"attempt-{attempt}"]
    # A historical upload adds metric points only; status and artifact stay the newest reading's.
    current = [upload for upload in readings if not upload.get("historical")]
    status = [upload["finish"] for upload in current if upload["finish"]][-1]
    newest = max(readings, key=lambda upload: upload["projection"]["timestamp"])
    objective = newest["projection"]["metrics"]["phasesweep.objective"]
    return status, objective, current[-1]["projection"]["summary"]["metric"]


def _silent_tracker(outage: pytest.MonkeyPatch) -> None:
    """Make every MLflow request but a capture go unanswered."""
    respond = session.request_operation

    def silent(request: JsonObject, **kwargs: object) -> JsonObject:
        if request["action"] == "capture":
            return respond(request, **kwargs)
        raise OperationUnavailableError("tracking server did not answer in time")

    outage.setattr(session, "request_operation", silent)
    outage.setattr(worker, "request_operation", silent)


@pytest.mark.integration
def test_scoped_sync_delivers_an_equivalent_older_pending_attempt(tmp_path, monkeypatch):
    """The newest scope, in its sync and its MCP status, includes the pending upload it shares."""
    config, uploads, attempt = _reread_setup(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    newer_config = deepcopy(config)
    newer_config["metric"]["goal"] = "maximize"
    newest = Experiment.model_validate(newer_config)
    older, newer = "f" * 32, "0" * 32
    with monkeypatch.context() as outage:
        _silent_tracker(outage)
        assert run_experiment(experiment, generation_id=older)["depth"].metric == 3.0
        assert run_experiment(newest, generation_id=newer)["depth"].metric == 3.0
    name = f"attempt-{attempt}"
    earlier_path = session.delivery_record_path(experiment, older, name)
    later_path = session.delivery_record_path(experiment, newer, name)
    before = session.read_record(earlier_path)
    assert before["state"] == "pending"
    assert session.read_record(later_path)["state"] == "delivered"
    assert _run_shows(uploads, attempt) == ("FINISHED", 1.0, 1.0)
    scoped = publication.delivery_counts(newest, newer, shared=True)
    assert scoped.records == 3
    path = write_experiment_config(tmp_path / "newest.yaml", newest)
    app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, path))
    stage_dead_run(store, newer, path, registry.get("srv").id, cleanup_uncertain=False)
    write_run_status(store, newer, returncode=0)
    delivery = app.status(newer)["tracking_delivery"]
    assert (delivery["pending"], delivery["delivered"]) == (scoped.pending, scoped.delivered)
    assert f"--generation {newer}" in delivery["remedy"]

    assert publication.sync_tracking(newest, newer)["pending"] == 0
    assert _run_shows(uploads, attempt) == ("FINISHED", 3.0, 3.0)
    assert session.read_record(earlier_path) == {**before, "state": "delivered"}
    attempts_sent = sum(request["name"] == name for request in uploads)
    assert publication.sync_tracking(newest)["pending"] == 0
    assert sum(request["name"] == name for request in uploads) == attempts_sent


@pytest.mark.integration
@pytest.mark.parametrize(
    "newest_first, same_values",
    [(False, False), (True, False), (True, True)],
    ids=["in-order", "scoped-newest-first", "scoped-coalesced"],
)
def test_the_winner_tag_moves_with_the_newest_reading(
    tmp_path, monkeypatch, newest_first, same_values
):
    """The latest reading owns the winner tag and artifact even when an older upload retries."""
    pytest.importorskip("mlflow")
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config.update(storage="auto", phases=config["phases"][:1])
    respond = worker.request_operation
    readings = iter([(1.0, 1.0), (2.0, 2.0)] if same_values else [(1.0, 3.0), (2.0, 2.0)])
    values: dict[str, tuple[float, float]] = {}
    runs: dict[str, SimpleNamespace] = {}
    artifacts: dict[tuple[str, str], object] = {}

    def client(binding: JsonObject) -> SimpleNamespace:
        run = runs.setdefault(binding["run_id"], mlflow_run(binding))
        return SimpleNamespace(
            get_run=lambda _: run,
            log_batch=lambda _, *, tags, **kwargs: run.data.tags.update(
                {tag.key: tag.value for tag in tags}
            ),
            log_artifact=lambda run_id, path, **kwargs: artifacts.__setitem__(
                (run_id, Path(path).name), json.loads(Path(path).read_text())
            ),
            set_terminated=lambda _, status: setattr(run.info, "status", status),
            delete_tag=lambda _, key: run.data.tags.pop(key),
        )

    def tracker(request: JsonObject, **kwargs: object) -> JsonObject:
        if request["action"] == "publish":
            uploads.append(request)
            return _publish(client(request["binding"]), request)
        result = respond(request, **kwargs)
        if request["action"] == "capture":
            attempt = request["binding"]["attempt_id"]
            loss, cost = values.setdefault(attempt, next(readings, (5.0, 5.0)))
            for key, observation in result["observations"].items():
                observation["value"] = cost if "cost" in key else loss
        return result

    monkeypatch.setattr(worker, "request_operation", tracker)
    monkeypatch.setattr(session, "request_operation", tracker)
    reports: list[TerminalReport] = []
    original = Experiment.model_validate(config)
    first = run_experiment(original, terminal_callback=reports.append)
    config["metric"]["extractor"]["metric_key"] = "cost"
    if same_values:
        config["metric"]["goal"] = "maximize"
    changed = Experiment.model_validate(config)
    if newest_first:
        with monkeypatch.context() as outage:
            _silent_tracker(outage)
            second = run_experiment(changed, terminal_callback=reports.append)
            run_experiment(original, terminal_callback=reports.append)
        if same_values:
            first_name = f"attempt-{first['depth'].attempt_id}"
            older_path = session.delivery_record_path(
                original, reports[1].generation_id, first_name
            )
            newer_path = session.delivery_record_path(
                original, reports[2].generation_id, first_name
            )
            older_record = session.read_record(older_path)
            assert older_record["state"] == "pending"
            assert session.read_record(newer_path)["state"] == "delivered"
        assert publication.sync_tracking(original, reports[2].generation_id)["pending"] == 0
        newest_artifacts = dict(artifacts)
        assert publication.sync_tracking(original)["pending"] == 0
        # The older generation owes its own summary. The shared attempt runs keep their artifacts.
        summary = artifacts.pop((f"run-{reports[1].generation_id}", "generation.json"))
        assert summary["generation_id"] == reports[1].generation_id
        assert artifacts == newest_artifacts
        if same_values:
            assert session.read_record(older_path) == {**older_record, "state": "delivered"}
    else:
        second = run_experiment(changed, terminal_callback=reports.append)
    earlier, later = first["depth"].attempt_id, second["depth"].attempt_id
    assert earlier is not None and later is not None and earlier != later

    tags = {attempt: runs[f"run-{attempt}"].data.tags for attempt in (earlier, later)}
    winner, loser = (earlier, later) if newest_first else (later, earlier)
    assert "phasesweep.winner" not in tags[loser]
    assert tags[winner]["phasesweep.winner"] == "true"
    assert tags[earlier][f"phasesweep.winner_generation.{reports[0].generation_id}"] == "depth"
    assert tags[later][f"phasesweep.winner_generation.{reports[1].generation_id}"] == "depth"


@pytest.mark.integration
@pytest.mark.parametrize("expired", [False, True])
def test_a_generation_that_launched_nothing_delivers_its_reading(tmp_path, monkeypatch, expired):
    """A reread sends its objective, its winner tag and its own summary run without a launch."""
    config, uploads, attempt = _reread_setup(tmp_path, monkeypatch)
    uploads.clear()
    reports: list[TerminalReport] = []
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    actions: list[str] = []

    def timeout_then_miss(request: JsonObject, **kwargs: object) -> JsonObject:
        if request["action"] in ("create", "find"):
            actions.append(str(request["action"]))
            if actions == ["create"]:
                raise TimeoutError("summary creation timed out")
            if request["action"] == "find":
                return {"found": False}
        return respond(request, **kwargs)

    if expired:
        monkeypatch.setattr(session, "request_operation", timeout_then_miss)
    assert run_experiment(experiment, terminal_callback=reports.append)["depth"].metric == 3.0
    generation = reports[0].generation_id
    if expired:
        [intent] = session.pending_creation_records(experiment, generation)
        os.utime(intent, (0, 0))
        assert publication.sync_tracking(experiment, generation)["pending"] == 0
        assert not intent.exists()
        assert actions.count("create") == 2
        assert actions[-2:] == ["find", "create"]

    sent = {upload["name"]: upload for upload in uploads}
    assert sent[f"attempt-{attempt}"]["projection"]["metrics"]["phasesweep.objective"] == 3.0
    winner_tags = sent["winner-depth"]["projection"]["tags"]
    assert winner_tags[f"phasesweep.winner_generation.{generation}"] == "depth"
    assert sent["generation"]["binding"]["generation_id"] == generation
    assert summary_binding_path(experiment, generation).is_file()
    assert publication.delivery_counts(experiment).pending == 0


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["missing-selector", "different-experiment", "no-answer"])
def test_sync_checks_the_target_before_binding_a_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A refused summary target blocks the entire send and a silent target leaves it pending."""
    config, uploads, attempt = _reread_setup(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    generation = "a" * 32
    with monkeypatch.context() as stopped:
        stopped.setattr(publication, "deliver_closeout", lambda *args, **kwargs: None)
        assert run_experiment(experiment, generation_id=generation)["depth"].attempt_id == attempt
    assert not summary_binding_path(experiment, generation).exists()

    assert experiment.mlflow is not None
    other = experiment.model_copy(
        update={"mlflow": experiment.mlflow.model_copy(update={"experiment_name": "other"})}
    )
    uploads.clear()
    actions: list[str] = []
    respond = session.request_operation

    def check_target(request: JsonObject, **kwargs: object) -> JsonObject:
        actions.append(str(request["action"]))
        if request["action"] != "resolve":
            return respond(request, **kwargs)
        if failure == "missing-selector":
            raise OperationRejectedError("MLflow experiment is missing or deleted.")
        if failure == "no-answer":
            raise OperationUnavailableError("MLflow did not answer.")
        return {"experiment_id": "2", "witness_found": True}

    with monkeypatch.context() as target:
        target.setattr(session, "request_operation", check_target)
        tally = session.DeliveryTally()
        if failure == "no-answer":
            counts = publication.sync_tracking(experiment, generation, tally=tally)
            assert counts["pending"] > 0 and counts["delivered"] == 0
            assert tally.unanswered is not None and "MLflow did not answer" in tally.unanswered
        else:
            match = (
                "experiment is missing or deleted"
                if failure == "missing-selector"
                else "resolves to experiment 2"
            )
            with pytest.raises(TrackingTargetUnavailableError, match=match) as refused:
                publication.sync_tracking(other, generation, tally=tally)
            assert refused.value.remediation is not None
            assert "mlflow.experiment_id: '1'" in refused.value.remediation

    assert actions == ["resolve"]
    assert uploads == []
    assert not summary_binding_path(experiment, generation).exists()

    assert publication.sync_tracking(experiment, generation)["pending"] == 0
    assert any(record["name"] == f"attempt-{attempt}" for record in uploads)
    assert summary_binding_path(experiment, generation).is_file()


@pytest.mark.integration
@pytest.mark.parametrize("scoped", [False, True], ids=["experiment", "generation"])
def test_sync_discovers_a_superseded_publication_with_no_tracking_directory(
    tmp_path, monkeypatch, scoped
):
    """A superseded MLflow publication can recover all delivery work from its lifecycle record."""
    config, uploads, attempt = _reread_setup(tmp_path, monkeypatch)
    reread = Experiment.model_validate(config)
    original = deepcopy(config)
    original["metric"]["extractor"]["metric_key"] = "eval/loss"
    restored = Experiment.model_validate(original)
    # A return to either initialized reading needs neither training nor capture workers.
    run_experiment(reread)
    run_experiment(restored)
    earlier, later = "a" * 32, "b" * 32
    earlier_tracking = session.tracking_root(reread) / earlier
    with monkeypatch.context() as without_mirror:
        without_mirror.setattr(publication, "deliver_closeout", lambda *args, **kwargs: None)
        assert run_experiment(reread, generation_id=earlier)["depth"].attempt_id == attempt
        assert read_status(reread)["published_generation_id"] == earlier
        assert not earlier_tracking.exists()
        assert run_experiment(restored, generation_id=later)["depth"].metric == 1.0
    assert read_status(restored)["published_generation_id"] == later
    assert publication._published(reread, earlier)
    assert not earlier_tracking.exists()

    uploads.clear()
    assert publication.sync_tracking(restored, earlier if scoped else None)["pending"] == 0
    delivery = earlier_tracking / "delivery"
    reading = session.read_record(delivery / f"attempt-{attempt}.json")
    assert reading["projection"]["metrics"]["phasesweep.objective"] == 3.0
    [summary] = [
        upload
        for upload in uploads
        if upload["name"] == "generation" and upload["binding"]["generation_id"] == earlier
    ]
    assert summary["finish"] == "FINISHED"
    assert summary_binding_path(reread, earlier).is_file()
    assert session.read_record(delivery / "winner-depth.json")["state"] == "delivered"


@pytest.mark.integration
def test_an_older_distinct_reading_lost_to_a_kill_reaches_the_runs_metric_history(
    tmp_path, monkeypatch
):
    """Sync sends an older reading with another objective as history; a second sync sends nothing."""
    config, uploads, attempt = _reread_setup(tmp_path, monkeypatch)
    original = deepcopy(config)
    original["metric"]["extractor"]["metric_key"] = "eval/loss"
    reread, restored = Experiment.model_validate(config), Experiment.model_validate(original)
    older, newer = "f" * 32, "0" * 32  # sync saves the newer generation's records first
    with monkeypatch.context() as killed:
        killed.setattr(publication, "deliver_closeout", lambda *args, **kwargs: None)
        assert run_experiment(reread, generation_id=older)["depth"].metric == 3.0
        assert run_experiment(restored, generation_id=newer)["depth"].metric == 1.0
    uploads.clear()

    assert publication.sync_tracking(restored)["pending"] == 0
    record = session.read_record(session.delivery_record_path(reread, older, f"attempt-{attempt}"))
    history = [
        (upload["historical"], upload["projection"]["metrics"]["phasesweep.objective"])
        for upload in uploads
        if upload["name"] == f"attempt-{attempt}"
    ]
    assert (record["state"], history) == ("delivered", [(True, 3.0)])
    sent = len(uploads)
    assert publication.sync_tracking(restored)["pending"] == 0
    assert len(uploads) == sent


@pytest.mark.integration
def test_a_generation_published_from_a_later_phase_delivers_its_winners(tmp_path, monkeypatch):
    """A phase skipped for want of a published winner owes no winner record and blocks no other."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config.update(storage="auto")
    config["phases"][1]["inherits"] = []
    experiment = Experiment.model_validate(config)
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, from_phase="rate", terminal_callback=reports.append)
    assert list(winners) == ["rate"]
    sent = {upload["name"] for upload in uploads}
    assert "winner-rate" in sent and "generation" in sent and "winner-depth" not in sent
    assert publication.delivery_counts(experiment, reports[0].generation_id).pending == 0


@pytest.mark.integration
def test_a_repeats_winner_reference_names_its_reducer_and_member_runs(tmp_path, monkeypatch):
    """The reduced metric of a repeat group is sent with its reducer and every member's run."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["trainer_config"]["seed"] = 0
    config.update(storage="auto", phases=config["phases"][:1])
    config["phases"][0].update(
        search_space={}, n_trials=2, repeats={"key": "seed", "values": [0, 1], "reduce": "mean"}
    )
    experiment = Experiment.model_validate(config)
    assert run_experiment(experiment)["depth"].metric == 1.0
    sent = {upload["name"]: upload["projection"]["summary"] for upload in uploads}
    members = sorted(
        upload["binding"]["run_id"] for upload in uploads if upload["name"].startswith("attempt-")
    )
    assert len(members) == 2
    reference = sent["winner-depth"]
    assert (reference["reduce"], sorted(reference["member_run_ids"])) == ("mean", members)
    assert sent["generation"]["phases"]["depth"] == {
        key: value for key, value in reference.items() if key != "phase"
    }
