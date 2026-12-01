"""Qualification against a temporary HTTP MLflow server."""

from __future__ import annotations

import builtins
import http.client
import http.server
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import yaml

from phasesweep.config.models import Experiment
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.read import read_result, read_status
from phasesweep.engine.run import run_experiment
from phasesweep.tracking.publication import delivery_status, sync_tracking
from tests.conftest import console_script

pytestmark = pytest.mark.integration

# The suite opts MLflow out of usage telemetry in tests/conftest.py. The server takes the opt-out
# whichever fixture starts first; trainers inherit no other ambient variable, so it passes through.
_SERVER_ENV = {"MLFLOW_DISABLE_AGENT_HINT": "1", "MLFLOW_DISABLE_TELEMETRY": "true"}
_TRAINER_PASSTHROUGH = ["MLFLOW_DISABLE_TELEMETRY"]


@pytest.fixture(scope="session")
def migrated_store(tmp_path_factory):
    """Return an empty SQLite store migrated once per test session, for each server to copy.

    Migrating a new store takes about ten seconds, three times what a server takes to start on a
    migrated one. Every xdist worker of one session shares the copy under the session's common
    temporary root, and the first to arrive migrates it under a lock.
    """
    pytest.importorskip("mlflow.server")
    import fcntl

    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent
    store = root / "mlflow-migrated.db"
    with (root / "mlflow-migrated.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not store.exists():
            partial = store.with_name(f"{store.name}.{os.getpid()}.partial")
            subprocess.run(
                [str(console_script("mlflow")), "db", "upgrade", f"sqlite:///{partial}"],
                check=True,
                capture_output=True,
                env={**os.environ, **_SERVER_ENV},
                timeout=120,
            )
            # The rename publishes the store whole, so a worker killed mid-migration leaves
            # nothing another one would copy.
            partial.rename(store)
    return store


def _die_with_parent():
    """Ask the kernel to stop the server if the pytest process that started it dies first."""
    import ctypes

    pr_set_pdeathsig = 1
    ctypes.CDLL(None).prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)


@contextmanager
def _server(tmp_path, store):
    """Provision explicit SQLite and proxied artifact storage outside the tree."""
    from mlflow import MlflowClient

    shutil.copyfile(store, tmp_path / "mlflow.db")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    with (tmp_path / "server.log").open("w") as log:
        process = subprocess.Popen(
            [
                str(console_script("mlflow")),
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--backend-store-uri",
                f"sqlite:///{tmp_path / 'mlflow.db'}",
                "--serve-artifacts",
                "--artifacts-destination",
                str(tmp_path / "artifacts"),
            ],
            stdout=log,
            stderr=log,
            env={**os.environ, **_SERVER_ENV},
            # The server stops its uvicorn and job-runner children on SIGTERM, so a killed
            # xdist worker leaves none of the three behind.
            preexec_fn=_die_with_parent,
        )
        try:
            stop = time.monotonic() + 45
            while True:
                try:
                    with urllib.request.urlopen(uri + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    if process.poll() is not None or time.monotonic() >= stop:
                        pytest.fail((tmp_path / "server.log").read_text())
                    time.sleep(0.1)
            client = MlflowClient(tracking_uri=uri)
            yield uri, client, process
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)


@pytest.fixture(scope="module")
def shared_server(tmp_path_factory, migrated_store):
    """Keep one HTTP server per xdist worker for cases that leave its process running.

    Each case gets its own experiment on it, and its own workdir, state and cache under its
    ``tmp_path``. Module scope frees the server's 0.7 GB once a worker moves on; a worker that
    comes back to this module pays three seconds for a new one.
    """
    with _server(tmp_path_factory.mktemp("mlflow-server"), migrated_store) as server:
        yield server


@pytest.fixture
def local_server(shared_server, tmp_path):
    """Give each case a fresh explicit experiment on the shared server."""
    uri, client, process = shared_server
    return uri, client, client.create_experiment(tmp_path.name), process


@pytest.fixture
def offline_server(tmp_path, migrated_store):
    """Give an offline replay its own server process to terminate."""
    with _server(tmp_path, migrated_store) as (uri, client, process):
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


def test_create_committing_after_a_timeout_binds_the_one_run(held_create, tmp_path, monkeypatch):
    """A timed-out creation that commits mid-reconciliation is bound, never re-sent."""
    from phasesweep.tracking import session

    held_create.release_after_searches = 2
    bind, path, calls, _experiment = _late_creation(
        held_create, tmp_path, monkeypatch, timeout_seconds=4
    )
    bound = bind()
    assert held_create.committed.wait(10)
    runs = held_create.client.search_runs([held_create.experiment_id])
    assert [run.info.run_id for run in runs] == [bound["run_id"]]
    assert runs[0].data.tags["phasesweep.attempt_id"] == bound["attempt_id"]
    assert held_create.creates == 1
    assert calls == ["create", "find"]
    assert session.read_binding(path.parent) == bound
    assert not path.with_name("mlflow-binding.pending.json").exists()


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
    """Both ownership modes publish four trials and replay without the SDK/server."""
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
    if mode == "trainer":
        parent = client.create_run(experiment_id)
        trainer = tmp_path / "trainer.py"
        source = (
            Path(__file__).parents[1] / "src" / "phasesweep" / "examples" / "mlflow_train.py"
        ).read_text()
        source = source.replace(
            'mlflow.start_run(run_id=os.environ.get("MLFLOW_RUN_ID"))',
            f'mlflow.start_run(tags={{"mlflow.parentRunId": "{parent.info.run_id}"}})',
        )
        trainer.write_text(source)
        config["trial_command"] = f"{sys.executable} {trainer} --config {{config_path}}"
    experiment = Experiment.model_validate(config)
    import phasesweep.tracking.publication as publication

    actual_call = publication.call_tracking
    uploads = []

    def first_upload_disconnected(*args, **kwargs):
        uploads.append(args[2]["action"])
        if len(uploads) == 1:
            raise RuntimeError("Simulated first result-upload outage")
        return actual_call(*args, **kwargs)

    monkeypatch.setattr(publication, "call_tracking", first_upload_disconnected)
    winners = run_experiment(experiment)
    assert winners["depth"].effective_overrides["model.depth"] == 2
    assert winners["depth"].metric == 9
    assert winners["rate"].effective_overrides == {"model.depth": 2, "optimizer.rate": 3}
    assert winners["rate"].metric == 0
    # Every confirmed creation removed its pending record.
    assert not list((tmp_path / "work").rglob("*.pending.json"))
    status = read_status(experiment)
    generation_id = status["published_generation_id"]
    # Closeout retries the upload the outage left pending, so nothing is left for sync-tracking.
    assert uploads.count("publish") == 8
    assert delivery_status(experiment, generation_id) == {"pending": 0, "delivered": 7}
    assert sync_tracking(experiment, generation_id) == {"pending": 0, "delivered": 7}
    assert uploads.count("publish") == 8
    runs = client.search_runs(
        [experiment_id], filter_string="tags.`phasesweep.phase` != 'generation'"
    )
    assert len(runs) == 4
    summary = client.search_runs(
        [experiment_id], filter_string="tags.`phasesweep.phase` = 'generation'"
    )
    assert len(summary) == 1
    for run in runs:
        assert run.info.status == "FINISHED"
        assert run.data.metrics["phasesweep.objective"] == run.data.metrics["eval/loss"]
        assert run.data.metrics["phasesweep.feasible"] == 1
        assert run.data.params["phasesweep.override.model.depth"] in {"1", "2"}
        if mode == "managed":
            tags = run.data.tags
            # The trainer's PHASESWEEP_RUN_NAME names the managed run too.
            assert run.info.run_name == "-".join(
                [experiment.experiment]
                + [tags[f"phasesweep.{k}"] for k in ("phase", "trial_number", "attempt_id")]
            )
        assert run.data.tags["mlflow.parentRunId"] == (
            summary[0].info.run_id if mode == "managed" else parent.info.run_id
        )
    assert summary[0].info.status == "FINISHED"
    publication.deliver_closeout(
        experiment, validate_ledger(experiment), generation_id, error=RuntimeError("late error")
    )
    assert client.get_run(summary[0].info.run_id).info.status == "FINISHED"
    assert delivery_status(experiment, generation_id) == {"pending": 0, "delivered": 7}
    assert [a.path for a in client.list_artifacts(summary[0].info.run_id, "phasesweep")] == [
        "phasesweep/generation.json"
    ]
    rate_run = winners["rate"].objective_provenance["remote_capture"]["binding"]["run_id"]
    assert {a.path for a in client.list_artifacts(rate_run, "phasesweep")} == {
        f"phasesweep/attempt-{winners['rate'].attempt_id}.json",
        "phasesweep/winner-rate.json",
    }
    rate_capture = winners["rate"].objective_provenance["remote_capture"]
    assert rate_capture["binding"]["run_id"] != winners["rate"].attempt_id
    assert all(point["step"] == 1 for point in rate_capture["observations"].values())
    process.terminate()
    process.wait(timeout=15)
    before = [
        (w.phase, w.metric, w.params)
        for w in read_result(experiment, phase_names=[phase.name for phase in experiment.phases])[1]
    ]
    original_import = builtins.__import__

    def no_sdk(name, *args, **kwargs):
        if name == "mlflow" or name.startswith("mlflow."):
            raise AssertionError("Offline scientific reads must not import MLflow")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sdk)
    import phasesweep.tracking.mlflow as transport

    def no_network(*args, **kwargs):
        raise AssertionError("Offline scientific replay must not launch an SDK worker")

    monkeypatch.setattr(transport, "request_operation", no_network)
    replay = run_experiment(experiment)
    assert {k: w.metric for k, w in replay.items()} == {k: w.metric for k, w in winners.items()}
    assert [
        (w.phase, w.metric, w.params)
        for w in read_result(experiment, phase_names=[phase.name for phase in experiment.phases])[1]
    ] == before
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
    from phasesweep.engine.paths import _attempts_dir
    from phasesweep.engine.selection import NoFeasibleTrialError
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
    assert delivery_status(original)["pending"] == 0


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

    _, (winner,) = read_result(experiment, phase_names=["p"])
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

    from click.testing import CliRunner

    from phasesweep.cli import cli
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.selection import NoFeasibleTrialError
    from phasesweep.engine.state import FAILURE_REASON_ATTR
    from phasesweep.tracking.session import BINDING_FILE, attempt_tracking_records, read_binding
    from tests.conftest import phase_trials, write_experiment_config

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
    shown = CliRunner().invoke(cli, ["status", str(config), "--trials"], env={"COLUMNS": "80"})
    assert shown.exit_code == 0, shown.output
    lines = shown.output.splitlines()
    assert " ".join(shown.output.split()).count(reason) == 1
    assert any(line.lstrip().startswith("reason: ") for line in lines)
    assert max(map(len, lines)) <= 80


def test_corrected_key_reads_the_managed_run_after_failed_delivery(local_server, tmp_path):
    """A corrected key reads the original successful trainer, and its publication finishes the run PhaseSweep had failed."""
    from phasesweep.engine.selection import NoFeasibleTrialError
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


def test_managed_missing_objective_hint_is_logged_once_per_phase(
    local_server,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A phase of managed trials that never log the objective states the one-run hint once in the log, and each stored reason keeps only the key diagnostic."""
    from click.testing import CliRunner

    from phasesweep.cli import cli
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.engine.selection import NoFeasibleTrialError
    from phasesweep.engine.state import FAILURE_REASON_ATTR
    from tests.conftest import phase_trials, write_experiment_config

    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    uri, _client, experiment_id, _process = local_server
    trainer = tmp_path / "trainer.py"
    trainer.write_text(
        "import mlflow\nwith mlflow.start_run():\n    mlflow.log_metric('other', 1.0)\n",
        encoding="utf-8",
    )
    experiment = _managed_loss_experiment(tmp_path, uri, experiment_id, trainer, n_trials=2)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)

    reasons = [str(t.user_attrs[FAILURE_REASON_ATTR]) for t in phase_trials(experiment, "p")]
    config = tmp_path / "sweep.yaml"
    write_experiment_config(config, experiment)
    shown = CliRunner().invoke(cli, ["status", str(config), "--trials"])
    assert shown.exit_code == 0, shown.output
    run_log = (_experiment_dir(experiment) / "run.log").read_text(encoding="utf-8")
    assert {
        "captured log": caplog.text.count(_OBJECTIVE_HINT),
        "run.log": run_log.count(_OBJECTIVE_HINT),
        "stored reasons": sum(reason.count(_OBJECTIVE_HINT) for reason in reasons),
        "status table": shown.output.count(_OBJECTIVE_HINT),
    } == {"captured log": 1, "run.log": 1, "stored reasons": 0, "status table": 0}
    assert len(reasons) == 2
    for reason in reasons:
        assert reason.endswith("finished without metric 'loss'; available metric keys: ['other'].")
