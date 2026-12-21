"""Qualification against a temporary HTTP MLflow server."""

from __future__ import annotations

import builtins
import contextlib
import http.client
import http.server
import json
import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import optuna
import pytest
import yaml

from phasesweep.config.models import Experiment
from phasesweep.engine.read import read_result, read_status
from phasesweep.engine.run import run_experiment
from phasesweep.runtime.json import JsonObject
from phasesweep.tracking.publication import delivery_counts, sync_tracking
from tests.conftest import console_script
from tests.tracking_helpers import migrated_mlflow_store, mlflow_http_server

pytestmark = pytest.mark.integration

# Trainers inherit no ambient variable, so the suite's MLflow telemetry opt-out passes through.
_TRAINER_PASSTHROUGH = ["MLFLOW_DISABLE_TELEMETRY"]


@pytest.fixture(scope="session")
def migrated_store(tmp_path_factory):
    """Return the session's migrated SQLite store, for each server to copy."""
    return migrated_mlflow_store(tmp_path_factory)


@pytest.fixture(scope="module")
def shared_server(tmp_path_factory, migrated_store):
    """Keep one HTTP server per xdist worker for cases that leave its process running.

    Each case gets its own experiment on it, and its own workdir, state and cache under its
    ``tmp_path``. Module scope frees the server's 0.7 GB once a worker moves on; a worker that
    comes back to this module pays three seconds for a new one.
    """
    with mlflow_http_server(tmp_path_factory.mktemp("mlflow-server"), migrated_store) as server:
        yield server


@pytest.fixture
def local_server(shared_server, tmp_path):
    """Give each case a fresh explicit experiment on the shared server."""
    uri, client, process = shared_server
    return uri, client, client.create_experiment(tmp_path.name), process


@pytest.fixture
def offline_server(tmp_path, migrated_store):
    """Give an offline replay its own server process to terminate."""
    with mlflow_http_server(tmp_path, migrated_store) as (uri, client, process):
        yield uri, client, client.create_experiment("phasesweep-native"), process


@pytest.fixture
def held_create(local_server, monkeypatch):
    """Front the real server with a proxy that holds its first run-creation POST.

    The held POST reaches the server only after the client timed out, so it
    commits late, as a request still executing server-side would. It is
    released after ``release_after_searches`` run searches, or by ``release``.
    """
    uri, client, experiment_id, _process = local_server
    upstream = urlsplit(uri)
    state = SimpleNamespace(
        lock=threading.Lock(),
        creates=0,
        searches=0,
        release_after_searches=None,
        release=threading.Event(),
        committed=threading.Event(),
        client=client,
        experiment_id=experiment_id,
    )

    class Proxy(http.server.BaseHTTPRequestHandler):
        def forward(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            creating = self.command == "POST" and self.path.endswith("/runs/create")
            searching = self.command == "POST" and self.path.endswith("/runs/search")
            held = False
            if creating:
                with state.lock:
                    state.creates += 1
                    held = state.creates == 1
            if held:
                assert state.release.wait(60), "The held creation was never released."
            connection = http.client.HTTPConnection(upstream.hostname, upstream.port, timeout=30)
            hop_by_hop = {"host", "connection"}
            connection.request(
                self.command,
                self.path,
                body=body,
                headers={k: v for k, v in self.headers.items() if k.lower() not in hop_by_hop},
            )
            reply = connection.getresponse()
            payload = reply.read()
            connection.close()
            if held:
                state.committed.set()
            try:
                self.send_response(reply.status)
                for key, value in reply.getheaders():
                    if key.lower() not in {"transfer-encoding", "connection", "content-length"}:
                        self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except OSError:
                pass  # The client gave up on the held request.
            if searching:
                with state.lock:
                    state.searches += 1
                    due = state.release_after_searches
                    if due is not None and state.searches >= due:
                        state.release.set()

        do_GET = do_POST = do_PUT = do_DELETE = forward

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.uri = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "1")
    try:
        yield state
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _late_creation(server, tmp_path, monkeypatch, *, timeout_seconds):
    """Prepare one attempt's creation through the proxy, with the worker run in-process.

    The stand-in reports outcomes to ``_create_bound`` as ``request_operation``
    does, but runs the worker's actions against the real SDK without a subprocess.
    """
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from phasesweep.runtime.json import json_object
    from phasesweep.tracking import mlflow as worker
    from phasesweep.tracking import session
    from tests.tracking_helpers import attempt_identity, mlflow_binder, native_experiment

    calls = []

    def request_operation(request, **kwargs):
        calls.append(request["action"])
        client = MlflowClient(tracking_uri=request["settings"]["tracking_uri"])
        try:
            if request["action"] == "create":
                return json_object(worker._create(client, request))
            return json_object(worker._find(client, request))
        except MlflowException as exc:
            # The worker reports a server rejection as status "error".
            raise RuntimeError(str(exc)) from exc

    monkeypatch.setattr(session, "request_operation", request_operation)
    experiment = native_experiment(tmp_path)
    experiment = experiment.model_copy(
        update={
            "mlflow": experiment.mlflow.model_copy(
                update={
                    "tracking_uri": server.uri,
                    "experiment_id": server.experiment_id,
                    "experiment_name": None,
                    "timeout_seconds": timeout_seconds,
                    "poll_seconds": 0.05,
                }
            )
        }
    )
    identity = {
        **attempt_identity(),
        "tracking_uri": server.uri,
        "experiment": experiment.experiment,
        "experiment_id": server.experiment_id,
    }
    bind, path = mlflow_binder(tmp_path, "attempt", experiment=experiment, identity=identity)
    return bind, path, calls, experiment


@pytest.mark.parametrize("recovery", ["restart", "sync"])
def test_create_committing_after_the_controller_gave_up_is_bound_later(
    held_create, tmp_path, monkeypatch, recovery
):
    """An unresolved creation keeps its record, and its late run is bound without a new POST."""
    from phasesweep.tracking import session

    bind, path, calls, experiment = _late_creation(
        held_create, tmp_path, monkeypatch, timeout_seconds=2
    )
    pending = path.with_name("mlflow-binding.pending.json")
    with pytest.raises(RuntimeError, match="unresolved"):
        bind()
    assert pending.exists() and not path.exists()
    assert held_create.client.search_runs([held_create.experiment_id]) == []
    held_create.release.set()
    assert held_create.committed.wait(10)
    if recovery == "restart":
        bound = bind()
    else:
        from tests.tracking_helpers import resolve_creations

        generation_id = "a" * 32
        resolve_creations(experiment, generation_id)
        bound = session.read_binding(path.parent)
    runs = held_create.client.search_runs([held_create.experiment_id])
    assert [run.info.run_id for run in runs] == [bound["run_id"]]
    assert held_create.creates == 1
    assert "create" not in calls[1:]
    assert not pending.exists()


@pytest.mark.parametrize("mode", ["managed", "trainer"])
def test_two_phases_native_http_then_offline(offline_server, tmp_path, monkeypatch, mode):
    """Both ownership modes publish through local HTTP and replay after the server stops."""
    from phasesweep.tracking.session import tracking_root

    uri, client, experiment_id, process = offline_server
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "src/phasesweep/templates/mlflow.yaml").read_text()
    )
    config.update(
        workdir=str(tmp_path / "work"), storage=f"journal:///{tmp_path / 'study.journal'}"
    )
    config["execution"]["passthrough_env"] = _TRAINER_PASSTHROUGH
    config["trial_command"] = (
        f"{console_script('phasesweep-mlflow-train')} --config {{config_path}}"
    )
    config["mlflow"].update(tracking_uri=uri, run_mode=mode, timeout_seconds=15, poll_seconds=0.05)
    parent_id = None
    if mode == "trainer":
        parent_id = client.create_run(experiment_id).info.run_id
        source = Path(__file__).parents[1] / "src/phasesweep/examples/mlflow_train.py"
        trainer = tmp_path / "trainer.py"
        trainer.write_text(
            source.read_text().replace(
                'mlflow.start_run(run_id=os.environ.get("MLFLOW_RUN_ID"))',
                f'mlflow.start_run(tags={{"mlflow.parentRunId": "{parent_id}"}})',
            )
        )
        config["trial_command"] = f"{sys.executable} {trainer} --config {{config_path}}"
    experiment = Experiment.model_validate(config)

    winners = run_experiment(experiment)

    assert winners["depth"].params["model.depth"] == 2
    assert winners["rate"].effective_overrides == {"model.depth": 2, "optimizer.rate": 3}
    attempts = client.search_runs(
        [experiment_id], filter_string="tags.`phasesweep.phase` != 'generation'"
    )
    (summary,) = client.search_runs(
        [experiment_id], filter_string="tags.`phasesweep.phase` = 'generation'"
    )
    # Two depths and one rate: the rate grid takes depth's winner at its base rate.
    assert len(attempts) == 3 and summary.info.status == "FINISHED"
    for run in attempts:
        assert run.info.status == "FINISHED"
        assert run.data.metrics["phasesweep.objective"] == run.data.metrics["eval/loss"]
        assert run.data.tags["mlflow.parentRunId"] == (parent_id or summary.info.run_id)
    assert [entry.path for entry in client.list_artifacts(summary.info.run_id, "phasesweep")] == [
        "phasesweep/generation.json"
    ]
    assert delivery_counts(experiment).pending == 0
    before = set(tracking_root(experiment).rglob("*.json"))

    process.terminate()
    process.wait(timeout=15)
    original_import = builtins.__import__

    def no_sdk(name, *args, **kwargs):
        assert name != "mlflow" and not name.startswith("mlflow.")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sdk)

    def no_worker(*args, **kwargs):
        pytest.fail("Offline replay contacted MLflow")

    monkeypatch.setattr("phasesweep.tracking.mlflow.request_operation", no_worker)
    replayed = run_experiment(experiment)
    assert {phase: (w.attempt_id, w.metric) for phase, w in replayed.items()} == {
        phase: (w.attempt_id, w.metric) for phase, w in winners.items()
    }
    assert set(tracking_root(experiment).rglob("*.json")) == before
    assert all(p["trials"]["COMPLETE"] == 2 for p in read_status(experiment)["phases"])


def test_blocked_tracking_worker_is_cleaned(tmp_path, monkeypatch):
    """A blocked SDK worker leaves confirmed process cleanup and no active entry."""
    from phasesweep.engine.paths import _attempts_dir
    from phasesweep.runtime.process import read_attempt_lifecycle
    from phasesweep.tracking.session import call_tracking, tracking_root
    from tests.tracking_helpers import native_experiment

    sdk = tmp_path / "sdk/mlflow"
    sdk.mkdir(parents=True)
    (sdk / "__init__.py").write_text(
        "import time\nclass MlflowClient:\n    def __init__(self, **kwargs): pass\n    def get_experiment_by_name(self, name): time.sleep(30)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(sdk.parent))
    experiment = native_experiment(tmp_path).model_copy(
        update={
            "mlflow": native_experiment(tmp_path).mlflow.model_copy(update={"timeout_seconds": 1.0})
        }
    )
    with pytest.raises(TimeoutError):
        call_tracking(experiment, "a" * 32, {"action": "resolve"}, {})
    directories = list((tracking_root(experiment) / ("a" * 32) / "operations").iterdir())
    assert len(directories) == 1
    lifecycle = read_attempt_lifecycle(directories[0], expected_attempt_id=directories[0].name)
    assert lifecycle.state == "exited" and lifecycle.cleanup_confirmed
    assert not list(_attempts_dir(experiment).glob("*.json"))


@pytest.mark.parametrize("outage", ["none", "before_upload", "lost_ack"])
def test_failed_trainer_http_summary_delivery_and_sync(local_server, tmp_path, monkeypatch, outage):
    """A real failed trainer leaves no score and a retryable failed summary projection."""
    from phasesweep.engine.errors import NoFeasibleTrialError
    from phasesweep.engine.paths import _attempts_dir
    from phasesweep.runtime.process import read_attempt_lifecycle
    from phasesweep.tracking import publication
    from phasesweep.tracking.session import read_record, tracking_root

    uri, client, experiment_id, _process = local_server
    trainer = tmp_path / "failed_trainer.py"
    trainer.write_text(
        "import os\nimport mlflow\n"
        "with mlflow.start_run(run_id=os.environ['MLFLOW_RUN_ID']):\n"
        "    mlflow.log_metric('eval/loss', 0.01, step=500)\n"
        "    raise RuntimeError('failure after logging a tempting score')\n"
    )
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "src/phasesweep/templates/mlflow.yaml").read_text()
    )
    config.update(
        workdir=str(tmp_path / "work"), storage=f"journal:///{tmp_path / 'study.journal'}"
    )
    config["execution"]["passthrough_env"] = _TRAINER_PASSTHROUGH
    config["trial_command"] = f"{sys.executable} {trainer} --config {{config_path}}"
    config["mlflow"].update(
        tracking_uri=uri,
        experiment_id=experiment_id,
        experiment_name=None,
        timeout_seconds=15,
        poll_seconds=0.05,
    )
    config["phases"][0].update(max_consecutive_failures=1)
    experiment = Experiment.model_validate(config)
    actual_call = publication.call_tracking

    def disconnected(*args, **kwargs):
        if outage == "lost_ack":
            actual_call(*args, **kwargs)
        raise RuntimeError("Simulated summary-upload outage")

    if outage != "none":
        monkeypatch.setattr(publication, "call_tracking", disconnected)
    reports = []
    with pytest.raises(NoFeasibleTrialError) as caught:
        run_experiment(experiment, terminal_callback=reports.append)
    assert reports[0].primary_error is caught.value
    assert reports[0].cleanup_confirmed
    generation = reports[0].generation_id
    status = read_status(experiment)
    assert status["published_generation_id"] is None
    assert status["phases"][0]["trials"]["FAIL"] == 1
    assert status["phases"][0]["trials"].get("COMPLETE", 0) == 0
    assert not list(_attempts_dir(experiment).glob("*.json"))
    # No tracker worker runs in a failed trainer's slot, so its record keeps the guardian's verdict.
    (attempt_dir,) = (tmp_path / "work").glob("*/depth/attempts/*")
    lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_dir.name)
    assert lifecycle is not None and (lifecycle.ended_by, lifecycle.return_code) == ("trainer", 1)
    summaries = client.search_runs(
        [experiment_id], filter_string="tags.`phasesweep.phase` = 'generation'"
    )
    attempts = client.search_runs(
        [experiment_id], filter_string="tags.`phasesweep.phase` != 'generation'"
    )
    assert len(summaries) == len(attempts) == 1
    assert attempts[0].info.status == "FAILED"
    assert attempts[0].data.metrics["eval/loss"] == 0.01
    assert "phasesweep.objective" not in attempts[0].data.metrics
    assert summaries[0].info.status == ("RUNNING" if outage == "before_upload" else "FAILED")
    record_path = tracking_root(experiment) / generation / "delivery/generation.json"
    before = read_record(record_path)
    assert before["finish"] == "FAILED"
    assert before["state"] == ("delivered" if outage == "none" else "pending")
    monkeypatch.setattr(publication, "call_tracking", actual_call)
    assert sync_tracking(experiment, generation) == {"pending": 0, "delivered": 2}
    assert read_record(record_path)["projection"] == before["projection"]
    assert client.get_run(summaries[0].info.run_id).info.status == "FAILED"
    attempt = client.get_run(attempts[0].info.run_id)
    assert (attempt.info.status, attempt.data.tags["phasesweep.outcome"]) == ("FAILED", "FAILED")
    assert "phasesweep/generation.json" in [
        a.path for a in client.list_artifacts(summaries[0].info.run_id, "phasesweep")
    ]
    assert read_status(experiment)["phases"] == status["phases"]


_OBJECTIVE_HINT = "run finished without the objective metric"


def _managed_loss_experiment(
    tmp_path: Path, uri: str, experiment_id: str, trainer: Path, *, n_trials: int
) -> Experiment:
    """Return a one-phase managed-MLflow experiment whose objective is the run's last ``loss``."""
    return Experiment.model_validate(
        {
            "experiment": "managed-contract",
            "workdir": str(tmp_path / "runs"),
            "storage": "auto",
            "provenance": {"revision": "test-contract"},
            "trial_command": f"{sys.executable} {trainer} {{overrides}}",
            "override_format": "argparse",
            "execution": {"passthrough_env": _TRAINER_PASSTHROUGH},
            "mlflow": {
                "tracking_uri": uri,
                "experiment_id": experiment_id,
                "run_mode": "managed",
                "timeout_seconds": 15,
                "poll_seconds": 0.05,
            },
            "metric": {
                "name": "loss",
                "goal": "minimize",
                "extractor": {"type": "mlflow", "metric_key": "loss", "select": "last"},
            },
            "phases": [
                {
                    "name": "p",
                    "n_trials": n_trials,
                    "gpu_policy": "none",
                    "max_consecutive_failures": n_trials,
                    "sampler": {"type": "random", "seed": 0},
                    "search_space": {"x": {"type": "int", "low": 0, "high": 1}},
                }
            ],
        }
    )


def test_trainer_owned_failed_reread_clears_the_previous_winner(local_server, tmp_path: Path):
    """A published reading owns the outcome and winner while the trainer owns run status."""
    from phasesweep.tracking.records import OUTCOME_TAG, WINNER_TAG

    uri, client, experiment_id, _process = local_server
    trainer = tmp_path / "trainer.py"
    trainer.write_text(
        """import argparse
import mlflow
from phasesweep.tracking import bind_mlflow_run

parser = argparse.ArgumentParser()
parser.add_argument("--x", type=int)
x = parser.parse_args().x
with mlflow.start_run() as run:
    bind_mlflow_run(run.info.run_id)
    mlflow.log_metric("loss", x, step=1)
    if x == 1:
        mlflow.log_metric("corrected_loss", 2, step=1)
""",
        encoding="utf-8",
    )
    config = _managed_loss_experiment(tmp_path, uri, experiment_id, trainer, n_trials=2).model_dump(
        mode="json"
    )
    config["mlflow"]["run_mode"] = "trainer"
    config["phases"][0]["sampler"] = {"type": "grid"}
    original = Experiment.model_validate(config)
    first = run_experiment(original)["p"]
    first_run = first.objective_provenance["remote_capture"]["binding"]["run_id"]
    initial_native = client.get_run(first_run)
    assert initial_native.data.tags[WINNER_TAG] == "true"

    config["metric"]["extractor"]["metric_key"] = "corrected_loss"
    changed = Experiment.model_validate(config)
    second = run_experiment(changed)["p"]
    second_run = second.objective_provenance["remote_capture"]["binding"]["run_id"]
    assert second_run != first_run
    assert second.metric == 2
    rejected = client.get_run(first_run)
    assert rejected.info.status == initial_native.info.status == "FINISHED"
    assert rejected.info.end_time == initial_native.info.end_time
    assert rejected.data.tags[OUTCOME_TAG] == "FAILED"
    assert rejected.data.metrics["phasesweep.objective"] == first.metric
    assert WINNER_TAG not in rejected.data.tags
    assert client.get_run(second_run).data.tags[WINNER_TAG] == "true"

    assert run_experiment(original)["p"].attempt_id == first.attempt_id
    accepted = client.get_run(first_run)
    assert accepted.info.status == "FINISHED"
    assert accepted.info.end_time == initial_native.info.end_time
    assert OUTCOME_TAG not in accepted.data.tags
    assert accepted.data.tags[WINNER_TAG] == "true"
    assert WINNER_TAG not in client.get_run(second_run).data.tags
    attempts = client.search_runs([experiment_id], filter_string="tags.`phasesweep.phase` = 'p'")
    assert {run.info.run_id for run in attempts} == {first_run, second_run}
    assert delivery_counts(original).pending == 0


@pytest.mark.parametrize(
    "stopped", ["after_its_run_ended", "inside_its_run", "before_its_final_evaluation"]
)
def test_a_trainer_owned_rerun_that_binds_no_run_is_scored_from_its_earlier_run(
    local_server, harness, tmp_path: Path, stopped: str
) -> None:
    """A trainer-owned rerun that finds its training finished and exits 0 without a run is scored from the selected point in the earlier attempt's run, whatever MLflow status the interruption left that run in, so nothing trains twice; only an earlier run without the selected point leaves nothing to score, and the trial trains once more from step 0 in a fresh directory."""
    from phasesweep.tracking.records import OUTCOME_TAG, WINNER_TAG

    uri, client, experiment_id, _process = local_server
    gate = harness.gate
    trainer = tmp_path / "resuming_trainer.py"
    trainer.write_text(
        f"""import argparse, os, time
from pathlib import Path
import mlflow
from phasesweep.tracking import bind_mlflow_run

gate = Path({str(gate)!r})
stopped = {stopped!r}
parser = argparse.ArgumentParser()
parser.add_argument("--x", type=int)
x = parser.parse_args().x
done = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "trained"
if done.exists():
    raise SystemExit(0)
log = gate / "trainings"
first = not log.exists()
with log.open("a") as handle:
    handle.write("trained\\n")


def hold():
    if (gate / "hold-0").exists():
        (gate / "reached-0").touch()
        while (gate / "hold-0").exists():
            time.sleep(0.05)


with mlflow.start_run() as run:
    bind_mlflow_run(run.info.run_id)
    mlflow.log_metric("loss", x + 6, step=1)
    # The final checkpoint goes before the final evaluation in the last case's first training.
    if not (first and stopped == "before_its_final_evaluation"):
        mlflow.log_metric("loss", x + 5, step=2)
    done.touch()
    if stopped == "inside_its_run":
        hold()
hold()
""",
        encoding="utf-8",
    )
    config = _managed_loss_experiment(tmp_path, uri, experiment_id, trainer, n_trials=1).model_dump(
        mode="json"
    )
    config["mlflow"]["run_mode"] = "trainer"
    config["metric"]["extractor"].update(select="step", step=2)
    config["storage"] = f"journal:///{tmp_path / 'study.journal'}"
    experiment = Experiment.model_validate(config)
    path = harness.config(experiment)

    attempts = "tags.`phasesweep.phase` = 'p'"
    harness.interrupt(path, 0, signal.SIGINT)
    (first,) = client.search_runs([experiment_id], filter_string=attempts)
    assert first.info.status == ("RUNNING" if stopped == "inside_its_run" else "FINISHED")
    harness.release()
    harness.complete(path)

    _, (winner,) = read_result(experiment)
    assert winner is not None and winner.metric in (5, 6)
    trained = 2 if stopped == "before_its_final_evaluation" else 1
    assert len((gate / "trainings").read_text().splitlines()) == trained
    assert len(client.search_runs([experiment_id], filter_string=attempts)) == trained
    if trained == 2:
        return
    scored = client.get_run(first.info.run_id)
    # The run keeps its own attempt's interruption beside the trial's winner tag.
    assert (scored.data.tags[WINNER_TAG], scored.data.tags[OUTCOME_TAG]) == ("true", "KILLED")
    # Replaying the published winner verifies the earlier run it was scored from.
    replayed = run_experiment(experiment)["p"]
    assert replayed.metric == winner.metric
    capture = replayed.objective_provenance["remote_capture"]
    assert capture["binding"]["run_id"] == first.info.run_id


@pytest.mark.parametrize(
    "trainer_outcome", ["bare_crash", "ended_crash", "no_objective", "ended_then_logged"]
)
def test_managed_failed_trial_overrides_the_trainer_run_status(
    local_server,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    trainer_outcome: str,
) -> None:
    """A failed managed trial closes its bound run as FAILED, including a trainer's FINISHED run."""
    import csv

    from phasesweep.engine.errors import NoFeasibleTrialError
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.state import FAILURE_REASON_ATTR
    from phasesweep.tracking.session import BINDING_FILE, attempt_tracking_records, read_binding
    from tests.conftest import invoke_cli, phase_trials, write_experiment_config

    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    uri, client, experiment_id, _process = local_server
    programs = {
        "bare_crash": "mlflow.log_metric('loss', 0.01)\nraise RuntimeError('trainer failed')\n",
        "ended_crash": "mlflow.log_metric('loss', 0.01)\nmlflow.end_run()\nraise RuntimeError('trainer failed')\n",
        "no_objective": "with mlflow.start_run():\n    mlflow.log_metric('other', 1.0)\n",
        "ended_then_logged": "with mlflow.start_run():\n    mlflow.log_metric('other', 1.0)\nmlflow.log_metric('loss', 0.01)\n",
    }
    trainer = tmp_path / "trainer.py"
    trainer.write_text("import mlflow\n" + programs[trainer_outcome], encoding="utf-8")
    experiment = _managed_loss_experiment(tmp_path, uri, experiment_id, trainer, n_trials=1)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)

    (binding_path,) = attempt_tracking_records(experiment, BINDING_FILE, None)
    binding = read_binding(binding_path.parent)
    remote = client.get_run(binding["run_id"])
    assert (remote.info.status, remote.data.tags["phasesweep.outcome"]) == ("FAILED", "FAILED")
    assert "phasesweep.objective" not in remote.data.metrics
    assert read_status(experiment)["phases"][0]["trials"]["FAIL"] == 1
    if trainer_outcome in {"no_objective", "ended_then_logged"}:
        assert caplog.text.count(_OBJECTIVE_HINT) == 1
        assert "run PhaseSweep supplies (MLFLOW_RUN_ID)" in caplog.text
        assert "loss" not in remote.data.metrics
    else:
        assert remote.data.metrics["loss"] == 0.01
    reason = phase_trials(experiment, "p")[0].user_attrs[FAILURE_REASON_ATTR]
    assert isinstance(reason, str) and len(reason.splitlines()) == 1
    with (_experiment_dir(experiment) / "p" / "trials.csv").open() as handle:
        (row,) = csv.DictReader(handle)
    assert row[f"user_attr:{FAILURE_REASON_ATTR}"] == reason
    config = tmp_path / "sweep.yaml"
    write_experiment_config(config, experiment)
    shown = invoke_cli(["status", str(config), "--trials"], env={"COLUMNS": "80"})
    lines = shown.output.splitlines()
    assert " ".join(shown.output.split()).count(reason) == 1
    assert any(line.lstrip().startswith("reason: ") for line in lines)
    assert max(map(len, lines)) <= 80


def test_corrected_key_reads_the_managed_run_after_failed_delivery(local_server, tmp_path):
    """A corrected key reads the original successful trainer, and its publication finishes the run PhaseSweep had failed."""
    from phasesweep.engine.errors import NoFeasibleTrialError
    from phasesweep.evidence.models import MlflowExtractor
    from phasesweep.tracking.session import BINDING_FILE, attempt_tracking_records, read_binding

    uri, client, experiment_id, _process = local_server
    trainer = tmp_path / "trainer.py"
    trainer.write_text(
        "import mlflow\nwith mlflow.start_run():\n    mlflow.log_metric('loss', 0.25)\n",
        encoding="utf-8",
    )
    corrected = _managed_loss_experiment(tmp_path, uri, experiment_id, trainer, n_trials=1)
    typo = corrected.metric.model_copy(
        update={"extractor": MlflowExtractor(type="mlflow", metric_key="typo", select="last")}
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(corrected.model_copy(update={"metric": typo}))
    (record,) = attempt_tracking_records(corrected, BINDING_FILE, None)
    binding = read_binding(record.parent)
    assert client.get_run(binding["run_id"]).info.status == "FAILED"

    winner = run_experiment(corrected)["p"]
    assert (winner.metric, winner.attempt_id) == (0.25, binding["attempt_id"])
    assert winner.objective_provenance is not None
    capture = winner.objective_provenance["remote_capture"]
    assert capture["run_state"] == "FAILED"
    assert capture["tags"]["phasesweep.status_before_delivery"] == "FINISHED"
    assert list(attempt_tracking_records(corrected, BINDING_FILE, None)) == [record]
    run = client.get_run(binding["run_id"])
    assert run.info.status == "FINISHED"
    assert run.data.metrics["phasesweep.objective"] == 0.25
    assert {"phasesweep.outcome", "phasesweep.status_before_delivery"}.isdisjoint(run.data.tags)
    assert run.data.tags["phasesweep.winner"] == "true"


@pytest.mark.parametrize("tracker", ["answers", "silent"])
def test_a_config_without_mlflow_settles_a_killed_runs_finished_trial_from_its_tracker(
    local_server, harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracker: str
) -> None:
    """A run whose config names no MLflow tracker reads a killed run's finished MLflow trial where it was recorded: an answer settles it with its logged metric and the original config selects it, and no answer leaves it RUNNING behind the tracker-unreadable refusal, so a missing ``mlflow`` block never fails finished training."""
    from phasesweep.engine.errors import TRACKER_UNREADABLE_STEP, TrackingTargetUnavailableError
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.state import TRIAL_OUTCOME_ATTR, _trial_lifecycle
    from phasesweep.tracking import mlflow as worker
    from phasesweep.tracking.mlflow import OperationUnavailableError
    from tests.conftest import addressed_phase_study

    uri, _client, experiment_id, _process = local_server
    gate = harness.gate
    (gate / "hold").touch()
    trainer = tmp_path / "trainer.py"
    # The depth-2 trial is the best and is held until its controller is killed; every trial
    # also prints its loss, which the config without a tracker reads.
    trainer.write_text(
        f"""import sys, time
from pathlib import Path
import yaml
from phasesweep.examples.mlflow_train import main
gate = Path({str(gate)!r})
depth = yaml.safe_load(Path(sys.argv[2]).read_text())["model"]["depth"]
if depth == 2 and (gate / "hold").exists():
    (gate / "reached").touch()
    while (gate / "hold").exists():
        time.sleep(0.05)
trained = main(sys.argv[1:])
print(f"eval_loss={{(depth - 2) ** 2 + 9}}", flush=True)
sys.exit(trained)
""",
        encoding="utf-8",
    )
    config: JsonObject = {
        "experiment": "orphan",
        "workdir": str(tmp_path / "runs"),
        "storage": f"journal:///{tmp_path / 'study.journal'}",
        "provenance": {"revision": "test-contract"},
        "trial_command": f"{sys.executable} {trainer} --config {{config_path}}",
        "trainer_config": {"model": {"depth": 1}, "optimizer": {"rate": 0}},
        "execution": {"passthrough_env": _TRAINER_PASSTHROUGH},
        "mlflow": {
            "tracking_uri": uri,
            "experiment_id": experiment_id,
            "timeout_seconds": 15,
            "poll_seconds": 0.05,
        },
        "metric": {
            "name": "eval_loss",
            "goal": "minimize",
            "extractor": {"type": "mlflow", "metric_key": "eval/loss", "select": "last"},
        },
        "phases": [
            {
                "name": "depth",
                "n_trials": 2,
                "gpu_policy": "none",
                "sampler": {"type": "grid"},
                "search_space": {"model.depth": {"type": "categorical", "choices": [2, 0]}},
            }
        ],
    }
    original = Experiment.model_validate(config)
    no_tracker = Experiment.model_validate(
        config
        | {
            "mlflow": None,
            "metric": {
                "name": "eval_loss",
                "goal": "minimize",
                "extractor": {"type": "log_regex", "pattern": r"eval_loss=(?P<value>\S+)"},
            },
        }
    )
    root = _experiment_dir(original)

    def held() -> list[optuna.trial.FrozenTrial]:
        return [
            trial
            for trial in addressed_phase_study(original, "depth").get_trials(deepcopy=False)
            if trial.params == {"model.depth": 2}
        ]

    harness.interrupt_when(
        harness.config(original),
        (gate / "reached").exists,
        signal.SIGKILL,
        waiting_for="the depth-2 trial to start training",
    )
    (gate / "hold").unlink()
    deadline = time.monotonic() + 30
    while (lifecycle := _trial_lifecycle(held()[0], root)) is None or lifecycle.state != "exited":
        assert time.monotonic() < deadline, "the guardian never recorded the trainer's exit"
        time.sleep(0.05)
    assert lifecycle.return_code == 0
    [orphan] = held()
    assert orphan.state.name == "RUNNING" and TRIAL_OUTCOME_ATTR not in orphan.user_attrs

    if tracker == "answers":
        assert run_experiment(no_tracker)["depth"].params == {"model.depth": 2}
        [settled] = held()
        assert (settled.state.name, settled.value) == ("COMPLETE", 9.0)
    else:
        with monkeypatch.context() as patch:

            def silent(*args: object, **kwargs: object) -> JsonObject:
                raise OperationUnavailableError("tracking server unreachable")

            patch.setattr(worker, "request_operation", silent)
            with pytest.raises(TrackingTargetUnavailableError) as refused:
                run_experiment(no_tracker)
        assert str(refused.value).startswith(
            "1 completed trial(s) finished training, but the tracker could not be read: "
        )
        assert refused.value.remediation == TRACKER_UNREADABLE_STEP
        [pending] = held()
        assert pending.state.name == "RUNNING" and TRIAL_OUTCOME_ATTR not in pending.user_attrs

    winner = run_experiment(original)["depth"]
    assert (winner.trial_number, winner.metric) == (orphan.number, 9.0)


def _addressed_experiment(tmp_path: Path, n_trials: int, **mlflow: object) -> Experiment:
    """Return the packaged MLflow template as one random phase of ``n_trials`` at ``mlflow``."""
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "src/phasesweep/templates/mlflow.yaml").read_text()
    )
    config.update(
        workdir=str(tmp_path / "work"), storage=f"journal:///{tmp_path / 'study.journal'}"
    )
    config["execution"]["passthrough_env"] = _TRAINER_PASSTHROUGH
    config["trial_command"] = (
        f"{console_script('phasesweep-mlflow-train')} --config {{config_path}}"
    )
    config["mlflow"].update(timeout_seconds=15, poll_seconds=0.05, **mlflow)
    config["phases"] = config["phases"][:1]
    config["phases"][0].update(
        n_trials=n_trials,
        sampler={"type": "random", "seed": 0},
        search_space={"model.depth": {"type": "int", "low": 0, "high": 4}},
    )
    return Experiment.model_validate(config)


def _attempt_runs(experiment: Experiment) -> list[JsonObject]:
    """Return the experiment's attempt bindings in the order they were written."""
    from phasesweep.tracking.session import BINDING_FILE, attempt_tracking_records, read_record

    records = attempt_tracking_records(experiment, BINDING_FILE, None)
    return [read_record(path) for path in sorted(records, key=lambda path: path.stat().st_mtime)]


def test_the_experiment_selector_spelling_does_not_split_a_study(local_server, tmp_path):
    """Switching between experiment_name and the matching experiment_id continues the study."""
    uri, client, experiment_id, _process = local_server
    name = client.get_experiment(experiment_id).name
    run_experiment(_addressed_experiment(tmp_path, 1, tracking_uri=uri, experiment_name=name))
    by_id = _addressed_experiment(
        tmp_path, 2, tracking_uri=uri, experiment_name=None, experiment_id=experiment_id
    )
    run_experiment(by_id)
    run_experiment(_addressed_experiment(tmp_path, 3, tracking_uri=uri, experiment_name=name))

    assert [run["experiment_id"] for run in _attempt_runs(by_id)] == [experiment_id] * 3
    assert read_status(by_id)["phases"][0]["trials"]["COMPLETE"] == 3
    assert sync_tracking(by_id)["pending"] == 0


def test_a_renamed_experiment_continues_when_env_repeats_the_target(local_server, tmp_path):
    """The printed selector fix works even when env repeated the original experiment name."""
    from phasesweep.engine.errors import TrackingTargetUnavailableError

    uri, client, experiment_id, _process = local_server
    name = client.get_experiment(experiment_id).name
    config = _addressed_experiment(tmp_path, 1, tracking_uri=uri, experiment_name=name).model_dump()
    config["env"] = {"MLFLOW_EXPERIMENT_NAME": name, "MLFLOW_TRACKING_URI": uri}
    original = Experiment.model_validate(config)
    run_experiment(original)
    [first] = _attempt_runs(original)
    client.rename_experiment(experiment_id, name + "-renamed")
    config["phases"][0]["n_trials"] = 2
    with pytest.raises(TrackingTargetUnavailableError) as refused:
        run_experiment(Experiment.model_validate(config))
    assert f"mlflow.experiment_id: '{experiment_id}'" in refused.value.remediation

    config["mlflow"].update(experiment_name=None, experiment_id=experiment_id)
    config["env"] = {"MLFLOW_EXPERIMENT_ID": experiment_id}
    corrected = Experiment.model_validate(config)
    run_experiment(corrected)
    assert read_status(original)["published_config_matches_current"] is True
    runs = _attempt_runs(corrected)
    assert len(runs) == 2 and runs[0] == first
    assert read_status(corrected)["phases"][0]["trials"]["COMPLETE"] == 2


def test_a_study_continues_across_a_run_mode_change(local_server, tmp_path):
    """Recorded runs keep the mode they were bound with, and new attempts use the configured one."""
    uri, client, experiment_id, _process = local_server
    target = {"tracking_uri": uri, "experiment_name": None, "experiment_id": experiment_id}
    managed = _addressed_experiment(tmp_path, 2, **target)
    run_experiment(managed)
    winner = run_experiment(_addressed_experiment(tmp_path, 4, run_mode="trainer", **target))
    replayed = run_experiment(_addressed_experiment(tmp_path, 4, **target))

    runs = _attempt_runs(managed)
    assert [run["run_mode"] for run in runs] == ["managed", "managed", "trainer", "trainer"]
    assert (replayed["depth"].attempt_id, replayed["depth"].metric) == (
        winner["depth"].attempt_id,
        winner["depth"].metric,
    )
    assert {client.get_run(run["run_id"]).info.status for run in runs} == {"FINISHED"}


def test_another_address_of_the_same_server_continues_and_another_server_is_refused(
    local_server, migrated_store, tmp_path
):
    """The recorded runs, not the address spelling, decide whether a study continues."""
    from phasesweep.engine.errors import TrackingTargetUnavailableError

    uri, client, experiment_id, _process = local_server
    name = client.get_experiment(experiment_id).name
    run_experiment(_addressed_experiment(tmp_path, 1, tracking_uri=uri, experiment_name=name))
    alias = uri.replace("127.0.0.1", "localhost")
    run_experiment(_addressed_experiment(tmp_path, 2, tracking_uri=alias, experiment_name=name))
    first, second = _attempt_runs(_addressed_experiment(tmp_path, 2, tracking_uri=alias))
    assert (first["tracking_uri"], second["tracking_uri"]) == (uri, alias)
    assert client.get_run(str(second["run_id"])).info.experiment_id == experiment_id

    (tmp_path / "other").mkdir()
    with mlflow_http_server(tmp_path / "other", migrated_store) as (other, other_client, _):
        other_id = other_client.create_experiment(name)
        moved = _addressed_experiment(tmp_path, 3, tracking_uri=other, experiment_name=name)
        with pytest.raises(TrackingTargetUnavailableError) as refused:
            run_experiment(moved)
        assert other_client.search_runs([other_id]) == []
    message = str(refused.value)
    assert f"MLflow at {other!r} does not hold run " in message
    assert f"which this experiment recorded at {alias!r}" in message
    assert refused.value.remediation == (
        f"Set `mlflow.tracking_uri` back to {alias!r}, or serve the store that holds this "
        "experiment's runs at the new address. If that store is gone for good, run "
        "`phasesweep sync-tracking CONFIG --new-store` to continue in the store served now; "
        "finished trials keep their recorded results."
    )
    assert read_status(moved)["phases"][0]["trials"]["COMPLETE"] == 2


def test_a_restart_on_the_same_port_with_another_store_preserves_finished_trials(
    offline_server, migrated_store, tmp_path
):
    """A second store without the experiment cannot take a top-up, and none can fail a re-read."""
    from phasesweep.engine.errors import TrackingTargetUnavailableError

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    first = _addressed_experiment(tmp_path, 1, tracking_uri=uri, experiment_name=name)
    winner = run_experiment(first)["depth"]
    more = _addressed_experiment(tmp_path, 2, tracking_uri=uri, experiment_name=name)
    config = first.model_dump(mode="json")
    config["metric"]["extractor"]["select"] = "min"
    reread = Experiment.model_validate(config)
    process.terminate()
    process.wait(timeout=15)

    port = urlsplit(uri).port
    other = tmp_path / "other"
    other.mkdir()
    with mlflow_http_server(other, migrated_store, port=port) as (_, empty, _):
        with pytest.raises(
            TrackingTargetUnavailableError, match="no longer holds recorded run"
        ) as refused:
            run_experiment(more)
        assert refused.value.remediation == (
            "Serve the MLflow store that holds this experiment's runs and retry. If that store "
            "is gone for good, create the experiment in the store served now, then run "
            "`phasesweep sync-tracking CONFIG --new-store` to continue there; finished trials "
            "keep their recorded results."
        )
        # MLflow assigns the ID of an experiment it creates, so an ID selector is pointed instead.
        by_id = {"experiment_name": None, "experiment_id": experiment_id}
        with pytest.raises(TrackingTargetUnavailableError) as refused:
            run_experiment(_addressed_experiment(tmp_path, 2, tracking_uri=uri, **by_id))
        assert (
            "gone for good, set `mlflow.experiment_id` to an experiment of the store served now, "
            "or select one by `mlflow.experiment_name`, then run "
            "`phasesweep sync-tracking CONFIG --new-store`" in str(refused.value.remediation)
        )
        assert empty.create_experiment(name) == experiment_id
        with pytest.raises(TrackingTargetUnavailableError, match="serve the MLflow store"):
            run_experiment(reread)
        assert empty.search_runs([experiment_id]) == []

    restored = tmp_path / "restored"
    restored.mkdir()
    with mlflow_http_server(restored, tmp_path / "mlflow.db", port=port):
        selected = run_experiment(reread)["depth"]
        assert (selected.attempt_id, selected.metric) == (winner.attempt_id, winner.metric)
        assert len(_attempt_runs(first)) == 1


def _depth_trials(experiment: Experiment) -> list[tuple[int, dict[str, object], float | None]]:
    """Return each trial of the ``depth`` phase as its number, parameters and value."""
    from tests.conftest import addressed_phase_study

    study = addressed_phase_study(experiment, "depth")
    return [(t.number, t.params, t.value) for t in study.get_trials(deepcopy=False)]


@pytest.mark.parametrize("same_id", [True, False])
def test_a_lost_store_takes_a_top_up_only_after_sync_tracking_gives_it_up(
    offline_server, migrated_store, tmp_path, caplog, same_id
):
    """A recreated experiment in a new store takes new runs only after ``--new-store``.

    Finished trials keep their recorded results and nothing retrains, whatever ID the recreated
    experiment got; once a summary run is bound in the new store, the give-up record is dropped.
    """
    from phasesweep.engine.errors import TrackingTargetUnavailableError
    from phasesweep.tracking.session import SOURCE_FILE, read_record, tracking_root

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    target = {"tracking_uri": uri, "experiment_name": name}
    first = _addressed_experiment(tmp_path, 2, **target)
    run_experiment(first)
    finished, earlier = _depth_trials(first), _attempt_runs(first)
    process.terminate()
    process.wait(timeout=15)

    lost = tmp_path / "lost"
    lost.mkdir()
    with mlflow_http_server(lost, migrated_store, port=urlsplit(uri).port) as (_, served, _):
        if not same_id:
            served.create_experiment("unrelated")
        recreated = served.create_experiment(name)
        assert (recreated == experiment_id) is same_id
        with pytest.raises(TrackingTargetUnavailableError) as refused:
            run_experiment(_addressed_experiment(tmp_path, 3, **target))
        assert "sync-tracking CONFIG --new-store" in str(refused.value.remediation)
        assert served.search_runs([recreated]) == []

        with caplog.at_level("INFO", logger="phasesweep"):
            sync_tracking(first, new_store=True)
        assert (
            f"new runs of this experiment go to experiment {recreated} at {uri!r}; the trials "
            "already finished keep their recorded results" in caplog.text
        )
        for n_trials in (3, 4):
            run_experiment(_addressed_experiment(tmp_path, n_trials, **target))
        new_runs = served.search_runs([recreated])

    assert _depth_trials(first)[:2] == finished and len(_depth_trials(first)) == 4
    runs = _attempt_runs(first)
    assert runs[:2] == earlier and len(runs) == 4
    assert {run["experiment_id"] for run in runs[2:]} == {recreated}
    assert sorted(run.data.tags["phasesweep.phase"] for run in new_runs) == [
        "depth",
        "depth",
        "generation",
        "generation",
    ]
    source = read_record(tracking_root(first) / SOURCE_FILE)
    assert source["experiment_id"] == recreated and "given_up_run_id" not in source


def test_another_store_with_the_experiment_at_the_recorded_address_takes_no_runs(
    offline_server, migrated_store, tmp_path
):
    """A store served by mistake at the recorded address, holding the configured experiment, launches nothing; the original store continues."""
    from phasesweep.engine.errors import TrackingTargetUnavailableError

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    target = {"tracking_uri": uri, "experiment_name": name}
    first = _addressed_experiment(tmp_path, 1, **target)
    run_experiment(first)
    process.terminate()
    process.wait(timeout=15)

    port = urlsplit(uri).port
    other = tmp_path / "other"
    other.mkdir()
    with mlflow_http_server(other, migrated_store, port=port) as (_, served, _):
        assert served.create_experiment(name) == experiment_id
        with pytest.raises(TrackingTargetUnavailableError, match="no longer holds recorded run"):
            run_experiment(_addressed_experiment(tmp_path, 2, **target))
        assert served.search_runs([experiment_id]) == []
    assert len(_depth_trials(first)) == 1

    restored = tmp_path / "restored"
    restored.mkdir()
    with mlflow_http_server(restored, tmp_path / "mlflow.db", port=port):
        run_experiment(_addressed_experiment(tmp_path, 2, **target))
    assert len(_depth_trials(first)) == 2 and len(_attempt_runs(first)) == 2


def test_new_store_changes_nothing_while_the_store_holds_the_runs(local_server, tmp_path, caplog):
    """``sync-tracking --new-store`` against the store that holds the newest summary run leaves ``source.json`` as it was."""
    from phasesweep.tracking.session import SOURCE_FILE, tracking_root

    uri, client, experiment_id, _process = local_server
    name = client.get_experiment(experiment_id).name
    experiment = _addressed_experiment(tmp_path, 1, tracking_uri=uri, experiment_name=name)
    run_experiment(experiment)
    source = tracking_root(experiment) / SOURCE_FILE
    recorded = source.read_bytes()

    with caplog.at_level("INFO", logger="phasesweep"):
        sync_tracking(experiment, new_store=True)

    assert source.read_bytes() == recorded
    assert "so --new-store gives nothing up" in caplog.text


def test_a_mistaken_new_store_is_withdrawn_once_the_original_store_is_served_again(
    offline_server, migrated_store, tmp_path
):
    """A give-up made against a wrong store whose experiment has another ID does not hold once the store with the runs is back: it continues there, keeps every trial and drops ``given_up_run_id``."""
    from phasesweep.tracking.session import SOURCE_FILE, read_record, tracking_root

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    target = {"tracking_uri": uri, "experiment_name": name}
    first = _addressed_experiment(tmp_path, 1, **target)
    run_experiment(first)
    finished = _depth_trials(first)
    process.terminate()
    process.wait(timeout=15)

    port = urlsplit(uri).port
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    with mlflow_http_server(wrong, migrated_store, port=port) as (_, served, _):
        served.create_experiment("unrelated")
        assert served.create_experiment(name) != experiment_id
        sync_tracking(first, new_store=True)
    assert "given_up_run_id" in read_record(tracking_root(first) / SOURCE_FILE)

    restored = tmp_path / "restored"
    restored.mkdir()
    with mlflow_http_server(restored, tmp_path / "mlflow.db", port=port):
        run_experiment(_addressed_experiment(tmp_path, 2, **target))

    assert _depth_trials(first)[:1] == finished and len(_depth_trials(first)) == 2
    assert {run["experiment_id"] for run in _attempt_runs(first)} == {experiment_id}
    source = read_record(tracking_root(first) / SOURCE_FILE)
    assert source["experiment_id"] == experiment_id and "given_up_run_id" not in source


def test_records_for_runs_a_lost_store_held_are_dropped_once_it_is_given_up(
    offline_server, migrated_store, tmp_path, monkeypatch
):
    """Records still owed to runs of a store gone for good are dropped after ``--new-store``: the sync ends with nothing pending, and so does a top-up whose winner ran in the lost store."""
    from phasesweep.tracking import publication
    from phasesweep.tracking.session import DELIVERY_DIR, read_record, tracking_root

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    target = {"tracking_uri": uri, "experiment_name": name}
    first = _addressed_experiment(tmp_path, 2, **target)
    closeout = publication.deliver_closeout

    def server_gone(*args, **kwargs):
        process.terminate()
        process.wait(timeout=15)
        return closeout(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(publication, "deliver_closeout", server_gone)
        winner = run_experiment(first)["depth"]
    assert delivery_counts(first).pending > 0

    lost = tmp_path / "lost"
    lost.mkdir()
    with mlflow_http_server(lost, migrated_store, port=urlsplit(uri).port) as (_, served, _):
        served.create_experiment(name)
        assert sync_tracking(first, new_store=True)["pending"] == 0
        topped_up = run_experiment(_addressed_experiment(tmp_path, 3, **target))["depth"]

    assert topped_up.attempt_id == winner.attempt_id
    assert delivery_counts(first).pending == 0
    dropped = [
        path.parent.parent.name
        for path in tracking_root(first).glob(f"*/{DELIVERY_DIR}/winner-*.json")
        if read_record(path)["state"] == "dropped"
    ]
    assert len(set(dropped)) == 2


def test_a_store_given_up_at_another_address_drops_the_records_of_its_runs(
    offline_server, migrated_store, tmp_path
):
    """After ``--new-store`` with the replacement server at another address, a top-up's records for runs of the lost store are dropped, so the top-up's summary run finishes and nothing stays pending."""
    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    run_experiment(_addressed_experiment(tmp_path, 2, tracking_uri=uri, experiment_name=name))
    process.terminate()
    process.wait(timeout=15)

    lost = tmp_path / "lost"
    lost.mkdir()
    with mlflow_http_server(lost, migrated_store) as (moved, served, _):
        recreated = served.create_experiment(name)
        target = {"tracking_uri": moved, "experiment_name": name}
        sync_tracking(_addressed_experiment(tmp_path, 2, **target), new_store=True)
        topped_up = _addressed_experiment(tmp_path, 3, **target)
        run_experiment(topped_up)
        [summary] = [
            run
            for run in served.search_runs([recreated])
            if run.data.tags["phasesweep.phase"] == "generation"
        ]

    assert summary.info.status == "FINISHED"
    assert delivery_counts(topped_up).pending == 0


def test_a_creation_left_pending_in_a_store_given_up_is_retired_without_a_search(
    offline_server, migrated_store, tmp_path, monkeypatch
):
    """A run creation that got no answer before the store was lost is retired without a search once ``--new-store`` moves the study to an experiment with another ID, so a plain sync then ends with nothing pending."""
    from phasesweep.tracking import mlflow as worker
    from phasesweep.tracking import session
    from phasesweep.tracking.session import creation_window_end, pending_creation_records

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name

    def addressed(n_trials: int) -> Experiment:
        # A short request window lets the unanswered creation expire within the test.
        experiment = _addressed_experiment(
            tmp_path, n_trials, tracking_uri=uri, experiment_name=name
        )
        assert experiment.mlflow is not None
        return experiment.model_copy(
            update={"mlflow": experiment.mlflow.model_copy(update={"timeout_seconds": 3})}
        )

    run_experiment(addressed(1))
    respond = session.request_operation

    def attempt_creation_unanswered(request, **kwargs):
        if request["action"] == "create" and request["binding"]["phase"] != "generation":
            raise TimeoutError("MLflow operation exceeded its deadline.")
        return respond(request, **kwargs)

    topped_up = addressed(2)
    with monkeypatch.context() as patch:
        patch.setattr(session, "request_operation", attempt_creation_unanswered)
        patch.setattr(worker, "request_operation", attempt_creation_unanswered)
        run_experiment(topped_up)
    [intent] = pending_creation_records(topped_up)
    window = creation_window_end(topped_up, intent)
    process.terminate()
    process.wait(timeout=15)

    lost = tmp_path / "lost"
    lost.mkdir()
    with mlflow_http_server(lost, migrated_store, port=urlsplit(uri).port) as (_, served, _):
        served.create_experiment("unrelated")
        assert served.create_experiment(name) != experiment_id
        time.sleep(max(0.0, window - time.time()))
        sync_tracking(topped_up, new_store=True)
        assert sync_tracking(topped_up)["pending"] == 0

    assert pending_creation_records(topped_up) == []
    assert not list(Path(topped_up.workdir or "").rglob("*.pending.json"))


def test_a_trial_interrupted_before_its_store_was_lost_reruns_in_a_fresh_directory(
    offline_server, migrated_store, harness, tmp_path
):
    """A reboot that ends a run, its trainer and the MLflow store leaves a trial whose earlier run is gone; after ``--new-store`` its rerun starts at step 0 in a fresh directory, completes, and the old directory is left alone."""
    from phasesweep.engine.errors import TrackingTargetUnavailableError
    from phasesweep.engine.state import RERUN_OF_ATTR, TRIAL_DIR_ATTR
    from tests.conftest import addressed_phase_study

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    gate = harness.gate
    (gate / "hold").touch()
    trainer = tmp_path / "trainer.py"
    trainer.write_text(
        f"""import sys, time
from pathlib import Path
from phasesweep.examples.mlflow_train import main
gate = Path({str(gate)!r})
if (gate / "hold").exists():
    (gate / "reached").touch()
    while (gate / "hold").exists():
        time.sleep(0.05)
sys.exit(main(sys.argv[1:]))
""",
        encoding="utf-8",
    )
    from phasesweep.config.io import load_experiment

    config = _addressed_experiment(tmp_path, 1, tracking_uri=uri, experiment_name=name)
    path = harness.config(
        Experiment.model_validate(
            config.model_dump(mode="json")
            | {"trial_command": f"{sys.executable} {trainer} --config {{config_path}}"}
        )
    )
    # The run and the steps after it read one config, as the operator's commands do.
    experiment = load_experiment(path)
    run = harness.spawn(path)
    deadline = time.monotonic() + 60
    while not (gate / "reached").exists():
        assert run.poll() is None and time.monotonic() < deadline, harness.log.read_text()
        time.sleep(0.05)
    identities = [
        json.loads(path.read_text())
        for path in Path(experiment.workdir or "").rglob("process_identity.json")
    ]
    # A reboot ends the controller and every process it started at once, so none records the
    # trainer's end.
    for stop in (signal.SIGSTOP, signal.SIGKILL):
        for send, target in [
            *((os.killpg, identity["pgid"]) for identity in identities),
            *((os.kill, identity["guardian_pid"]) for identity in identities),
            (os.killpg, run.pid),
        ]:
            with contextlib.suppress(ProcessLookupError):
                send(target, stop)
    run.wait(timeout=15)
    (gate / "hold").unlink()
    process.terminate()
    process.wait(timeout=15)

    lost = tmp_path / "lost"
    lost.mkdir()
    with mlflow_http_server(lost, migrated_store, port=urlsplit(uri).port) as (_, served, _):
        served.create_experiment(name)
        with pytest.raises(TrackingTargetUnavailableError, match="no longer holds recorded run"):
            run_experiment(experiment)
        sync_tracking(experiment, new_store=True)
        run_experiment(experiment)

    interrupted, rerun = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert rerun.state.name == "COMPLETE" and rerun.user_attrs[RERUN_OF_ATTR] == interrupted.number
    earlier = Path(interrupted.user_attrs[TRIAL_DIR_ATTR])
    assert Path(rerun.user_attrs[TRIAL_DIR_ATTR]) != earlier and earlier.is_dir()
    assert delivery_counts(experiment).pending == 0


@pytest.mark.parametrize(
    ("mode", "provisioned"), [("managed", True), ("trainer", True), ("managed", False)]
)
def test_a_store_change_between_attempts_stops_before_launch(
    offline_server, migrated_store, tmp_path, monkeypatch, mode, provisioned
):
    """A second store on the same port cannot take the next draw of a running phase."""
    from contextlib import ExitStack

    from phasesweep.engine.errors import TrackingTargetUnavailableError
    from phasesweep.tracking import session

    uri, client, experiment_id, process = offline_server
    name = client.get_experiment(experiment_id).name
    experiment = _addressed_experiment(
        tmp_path, 2, tracking_uri=uri, experiment_name=name, run_mode=mode
    )
    port = urlsplit(uri).port
    other = tmp_path / "other"
    other.mkdir()
    prepare = session.prepare_attempt
    with ExitStack() as servers, monkeypatch.context() as patch:

        def restart(*args, **kwargs):
            if _attempt_runs(experiment):
                process.terminate()
                process.wait(timeout=15)
                _, replacement, _ = servers.enter_context(
                    mlflow_http_server(other, migrated_store, port=port)
                )
                if provisioned:
                    assert replacement.create_experiment(name) == experiment_id
            return prepare(*args, **kwargs)

        patch.setattr(session, "prepare_attempt", restart)
        with pytest.raises(TrackingTargetUnavailableError, match="recorded run") as refused:
            run_experiment(experiment)
        assert client.search_runs([experiment_id]) == []
    way_on = (
        "run `phasesweep sync-tracking CONFIG --new-store` to continue in the store served now"
        if provisioned
        else "create the experiment in the store served now, then run "
        "`phasesweep sync-tracking CONFIG --new-store` to continue there"
    )
    assert f"If that store is gone for good, {way_on};" in str(refused.value.remediation)

    restored = tmp_path / "restored"
    restored.mkdir()
    with mlflow_http_server(restored, tmp_path / "mlflow.db", port=port):
        [first] = _attempt_runs(experiment)
        run_experiment(experiment)
        runs = _attempt_runs(experiment)
        assert len(runs) == 2 and runs[0] == first
        assert read_status(experiment)["phases"][0]["trials"]["COMPLETE"] == 2


def _runs_as_recorded(client, experiment_id: str) -> dict[str, tuple[object, ...]]:
    """Return each run in the experiment as its status, end time, tags and metrics."""
    return {
        run.info.run_id: (run.info.status, run.info.end_time, run.data.tags, run.data.metrics)
        for run in client.search_runs([experiment_id], max_results=1000)
    }


def test_a_copy_holding_mlflow_records_is_refused_while_its_original_stands(local_server, tmp_path):
    """A project copied with an MLflow tree whose journal is inside it refuses `run` and `sync-tracking` while the original stands, leaving every MLflow run and the original's tree as they were and reading its own trials; with the original moved away it continues as the moved sweep."""
    from phasesweep.engine.errors import ArtifactRootConflictError

    uri, client, experiment_id, _process = local_server
    target = {"tracking_uri": uri, "experiment_name": None, "experiment_id": experiment_id}
    config = _addressed_experiment(tmp_path / "proj", 2, **target).model_dump(mode="json")
    run_experiment(Experiment.model_validate(config | {"storage": "auto"}))
    shutil.copytree(tmp_path / "proj", tmp_path / "copy")
    copied = Experiment.model_validate(
        config
        | {
            "storage": "auto",
            "workdir": str(tmp_path / "copy" / "work"),
            "phases": [config["phases"][0] | {"n_trials": 3}],
        }
    )
    runs = _runs_as_recorded(client, experiment_id)
    tree = {path: path.read_bytes() for path in (tmp_path / "proj").rglob("*") if path.is_file()}

    with pytest.raises(ArtifactRootConflictError) as refused:
        run_experiment(copied)
    with pytest.raises(ArtifactRootConflictError) as synced:
        sync_tracking(copied)

    assert _runs_as_recorded(client, experiment_id) == runs
    assert {p: p.read_bytes() for p in (tmp_path / "proj").rglob("*") if p.is_file()} == tree
    original_root = tmp_path / "proj" / "work" / copied.experiment
    for refusal in (refused.value, synced.value):
        assert str(refusal) == (
            f"Artifact root '{tmp_path / 'copy' / 'work' / copied.experiment}' is a copy of "
            f"'{original_root}', which still stands, and its MLflow records name that tree's "
            "runs, which a write here would retag."
        )
        assert refusal.remediation == (
            "Continue that sweep from its own project, or set a new `experiment` name to start "
            "a fresh study; for this copy to replace it, move that tree away first."
        )
    assert read_status(copied)["phases"][0]["trials"]["COMPLETE"] == 2

    (tmp_path / "proj").rename(tmp_path / "archived")
    run_experiment(copied)
    assert read_status(copied)["phases"][0]["trials"]["COMPLETE"] == 3
    assert len(_runs_as_recorded(client, experiment_id)) > len(runs)
