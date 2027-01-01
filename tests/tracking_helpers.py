"""Shared tracking fakes, bindings, workers and experiment setup."""

from __future__ import annotations

import dataclasses
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import yaml
from optuna.trial import TrialState

import phasesweep.engine.attempts as attempts_module
import phasesweep.engine.generation as generation_module
import phasesweep.engine.guards as guards_module
import phasesweep.engine.phase as phase_module
import phasesweep.evidence.wandb as wandb_reader
from phasesweep.config.models import Experiment
from phasesweep.engine.attempts import _cleanup_recovered_trial_numbers
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import ATTEMPT_ID_ATTR, CLEANUP_CONFIRMED_ATTR
from phasesweep.errors import ProcessCleanupUncertainError, UnsafeProcessCleanupError
from phasesweep.evidence.evaluation import TrialContext
from phasesweep.evidence.mlflow import compile_query
from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION
from phasesweep.runtime import process, shutdown
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.remote_worker import serve_worker
from phasesweep.tracking import mlflow as worker
from phasesweep.tracking import publication, session
from phasesweep.tracking.mlflow import OperationOutcomeUnknownError, _capture
from phasesweep.tracking.records import RunBinding, RunIdentity
from tests.conftest import ManualClock, addressed_phase_study, console_script, install_manual_clock

if TYPE_CHECKING:
    from mlflow import MlflowClient

# The suite opts MLflow out of usage telemetry in tests/conftest.py. The server takes the opt-out
# whichever fixture starts first.
MLFLOW_SERVER_ENV = {"MLFLOW_DISABLE_AGENT_HINT": "1", "MLFLOW_DISABLE_TELEMETRY": "true"}


def migrated_mlflow_store(factory: pytest.TempPathFactory) -> Path:
    """Return an empty SQLite store migrated once per test session, for each server to copy.

    Migrating a new store takes about ten seconds, three times what a server takes to start on a
    migrated one. Every xdist worker of one session shares the copy under the session's common
    temporary root, and the first to arrive migrates it under a lock.

    :param pytest.TempPathFactory factory: The session's temporary path factory.
    :return Path: The migrated store.
    """
    pytest.importorskip("mlflow.server")
    import fcntl

    root = factory.getbasetemp()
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
                env={**os.environ, **MLFLOW_SERVER_ENV},
                timeout=120,
            )
            # The rename publishes the store whole, so a worker killed mid-migration leaves
            # nothing another one would copy.
            partial.rename(store)
    return store


def die_with_parent():
    """Ask the kernel to stop the server if the pytest process that started it dies first."""
    import ctypes

    pr_set_pdeathsig = 1
    ctypes.CDLL(None).prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)


@contextmanager
def mlflow_http_server(
    tmp_path: Path, store: Path, *, port: int | None = None
) -> Iterator[tuple[str, MlflowClient, subprocess.Popen[bytes]]]:
    """Serve MLflow on a free local port, with explicit SQLite and proxied artifact storage outside the tree.

    :param Path tmp_path: Directory for the store copy, the artifacts and ``server.log``.
    :param Path store: A migrated store from ``migrated_mlflow_store``.
    :param int | None port: Reuse an earlier server's port, or choose a free one.
    :return: The server's URI, a client for it and its process.
    """
    from mlflow import MlflowClient

    shutil.copyfile(store, tmp_path / "mlflow.db")
    if port is None:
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
            env={**os.environ, **MLFLOW_SERVER_ENV},
            # On Linux a killed xdist worker triggers SIGTERM, which also lets the server stop its children.
            # On macOS the context manager's finally block is the only cleanup.
            preexec_fn=die_with_parent if sys.platform == "linux" else None,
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


def mlflow_binding():
    return {
        "schema_version": MLFLOW_RECORD_SCHEMA_VERSION,
        "tracking_uri": "http://localhost:5000",
        "experiment_id": "1",
        "run_id": "native-id",
        "experiment": "test",
        "phase": "p",
        "generation_id": "a" * 32,
        "attempt_id": "b" * 32,
        "overrides_sha256": "c" * 64,
        "run_mode": "managed",
    }


def mlflow_run(binding, *, status="FINISHED", metrics=None):
    return SimpleNamespace(
        info=SimpleNamespace(
            run_id=binding["run_id"],
            experiment_id=binding["experiment_id"],
            lifecycle_stage="active",
            status=status,
        ),
        data=SimpleNamespace(
            tags=worker.identity_tags(binding), params={}, metrics=metrics or {"loss": 2.0}
        ),
    )


def attempt_identity(generation_id="a" * 32, attempt_id="b" * 32):
    """Return the creation identity of one attempt, which names no native run yet."""
    binding = {**mlflow_binding(), "generation_id": generation_id, "attempt_id": attempt_id}
    return {k: v for k, v in binding.items() if k != "run_id"}


def resolve_creations(experiment, scope, *, tally=None):
    """Run one creation-search pass over ``scope`` as sync-tracking does; return its local errors."""
    errors = []
    session.resolve_pending_creations(
        experiment,
        {},
        scope,
        skip=None,
        worker_generation=None,
        errors=errors,
        tally=session.DeliveryTally() if tally is None else tally,
        deadline=None,
    )
    return errors


def native_experiment(tmp_path, *, storage=None):
    """Build the complete native example in an isolated artifact namespace, in memory unless ``storage`` names a ledger."""
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "src/phasesweep/templates/mlflow.yaml").read_text()
    )
    config.update(workdir=str(tmp_path), storage=storage)
    return Experiment.model_validate(config)


def mlflow_trial_context(tmp_path: Path) -> TrialContext:
    """Build the context of the native example's attempt in a scratch artifact tree.

    :param Path tmp_path: The attempt directory, also the example's workdir.
    :return TrialContext: Context carrying the MLflow settings and compiled query of a capture.
    """
    experiment = native_experiment(tmp_path)
    return TrialContext(
        phase="p",
        trial_id=0,
        generation_id="a" * 32,
        attempt_id="b" * 32,
        overrides_sha256="c" * 64,
        trial_dir=tmp_path / "p" / "trial_00000__test",
        attempt_dir=tmp_path,
        mlflow_settings=experiment.mlflow.model_dump(),
        mlflow_query=compile_query(experiment, []),
    )


def bind_mlflow_attempt(
    tmp_path: Path, *, run_mode: str = "managed", bound: bool = True
) -> tuple[dict[str, str | int], TrialContext]:
    """Write the expected record and, for a bound attempt, the native example's binding.

    :param Path tmp_path: The attempt directory.
    :param str run_mode: Who owns the run, defaults to ``managed``.
    :param bool bound: Whether the attempt recorded its run ID, defaults to True.
    :return tuple[dict[str, str | int], TrialContext]: The fake run's binding data and the attempt's context.
    """
    ctx = mlflow_trial_context(tmp_path)
    # The run is recorded at the address the example configures, so a missing run is a deleted one.
    binding = {
        **mlflow_binding(),
        "tracking_uri": ctx.mlflow_settings["tracking_uri"],
        "run_mode": run_mode,
    }
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    session.write_record(
        directory / session.EXPECTED_BINDING_FILE,
        {k: v for k, v in binding.items() if k != "run_id"},
    )
    if bound:
        session.write_record(directory / session.BINDING_FILE, binding)
    return binding, ctx


def run_mlflow_worker_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer each supervised MLflow worker launch by running its entry point in this process.

    :param pytest.MonkeyPatch monkeypatch: Replaces ``process.run_supervised`` for the test.
    """

    def run_in_process(command, **kwargs):
        request_path, response_path = shlex.split(command)[-2:]
        assert serve_worker(worker.__doc__, worker.respond, [request_path, response_path]) == 0
        return process.ProcessResult(return_code=0, timed_out=False, pid=0, duration_seconds=0)

    monkeypatch.setattr(process, "run_supervised", run_in_process)


def mlflow_binder(
    tmp_path: Path,
    slot: str,
    *,
    experiment: Experiment | None = None,
    identity: RunIdentity | None = None,
) -> tuple[partial[RunBinding], Path]:
    """Prepare a binding call at the location used by creation and reconciliation.

    :param Path tmp_path: Scratch root for the default experiment.
    :param str slot: Attempt or generation binding.
    :param Experiment | None experiment: Experiment that owns the binding.
    :param RunIdentity | None identity: Identity for the run to create.
    :return tuple[partial[RunBinding], Path]: Binding call and record destination.
    """
    experiment = experiment or native_experiment(tmp_path)
    identity = identity or attempt_identity()
    if slot == "attempt":
        directory = session.attempt_tracking_dir(
            _experiment_dir(experiment), identity["generation_id"], identity["attempt_id"]
        )
        path = directory / session.BINDING_FILE
    else:
        path = session.summary_binding_path(experiment, identity["generation_id"])
    path.parent.mkdir(parents=True, exist_ok=True)

    return partial(
        session._create_bound, experiment, identity, path, {}, run_name="r", deadline=None
    ), path


def leave_cleanup_uncertain_attempt(experiment, monkeypatch, **run_kwargs):
    """Fail the one trial of ``depth`` with unconfirmed cleanup, recorded as recovered by nobody.

    The trainer really exits. The launch result reports its cleanup unconfirmed, and the engine's
    own reconciliation after the failure cannot prove the group gone, so the trial keeps its
    uncertainty and its attempt-registry entry stays for a later pass. The injected faults are
    undone before this returns.

    :return str: The failed trial's attempt id.
    """
    original_launch = phase_module.launch_trial

    def uncertain_launch(*args, **kwargs):
        executed = original_launch(*args, **kwargs)
        return dataclasses.replace(
            executed, process=dataclasses.replace(executed.process, cleanup_confirmed=False)
        )

    def unproven(*args, **kwargs):
        raise ProcessCleanupUncertainError("the process group may still be alive")

    with monkeypatch.context() as patch:
        patch.setattr(phase_module, "launch_trial", uncertain_launch)
        # The registry pass and the terminal-trial pass both resolve attempts through this name.
        patch.setattr(attempts_module, "_resolve_attempt", unproven)
        with pytest.raises(UnsafeProcessCleanupError):
            run_experiment(experiment, **run_kwargs)
    study = addressed_phase_study(experiment, "depth")
    [trial] = study.get_trials(deepcopy=False)
    assert trial.state == TrialState.FAIL
    assert trial.user_attrs[CLEANUP_CONFIRMED_ATTR] is False
    assert trial.number not in _cleanup_recovered_trial_numbers(study)
    return trial.user_attrs[ATTEMPT_ID_ATTR]


def patch_mlflow_requests(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[..., JsonObject]
) -> None:
    """Install one fake for the MLflow session and worker request entry points.

    :param pytest.MonkeyPatch monkeypatch: Patch scope for the fake.
    :param Callable[..., JsonObject] respond: Callback that answers the requests.
    """
    monkeypatch.setattr(session, "request_operation", respond)
    monkeypatch.setattr(worker, "request_operation", respond)


def remote_mlflow_example(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    metrics: Callable[[RunBinding], Mapping[str, float]] | None = None,
) -> tuple[JsonObject, list[JsonObject]]:
    """Answer the example's tracking requests in process.

    :param Path tmp_path: Scratch root for the runs.
    :param pytest.MonkeyPatch monkeypatch: Installs the in-process tracker.
    :param Callable[[RunBinding], Mapping[str, float]] | None metrics: Values the bound run reports, overriding the example's unit loss and cost.
    :return tuple[JsonObject, list[JsonObject]]: The config and the list collecting uploads.
    """
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "src/phasesweep/templates/mlflow.yaml").read_text()
    )
    config.update(
        workdir=str(tmp_path / "runs"),
        storage=None,
        trial_command=f"{sys.executable} -c pass {{config_path}}",
    )
    uploads = []

    def respond(request, **kwargs):
        if request["action"] == "resolve":
            witness = request.get("witness")
            if witness is not None:
                return {
                    "experiment_id": "1",
                    "witness_found": witness["tracking_uri"] == request["settings"]["tracking_uri"],
                }
            return {"experiment_id": "1"}
        if request["action"] == "create":
            return {**request["binding"], "run_id": "run-" + request["binding"]["attempt_id"]}
        if request["action"] == "capture":
            values = {"eval/loss": 1.0, "cost": 1.0}
            if metrics is not None:
                values.update(metrics(request["binding"]))
            run = mlflow_run(request["binding"], metrics=values)
            run.data.params = {"depth": "1", "rate": "0"}
            run.data.tags["trainer"] = "none"
            earlier = {prior["run_id"]: mlflow_run(prior) for prior in request["earlier"]}
            client = SimpleNamespace(
                get_run=lambda run_id: earlier.get(run_id, run),
                get_metric_history=lambda _, key: [
                    SimpleNamespace(value=values.get(key, 1.0), step=1, timestamp=1)
                ],
            )
            return _capture(client, request)
        uploads.append(request)
        return {}

    patch_mlflow_requests(monkeypatch, respond)
    return config, uploads


def one_trial_mlflow_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[JsonObject, list[JsonObject]]:
    """Prepare one managed draw whose journal survives recovery.

    :param Path tmp_path: Scratch root for the sweep and its journal.
    :param pytest.MonkeyPatch monkeypatch: Installs the in-process tracker.
    :return tuple[JsonObject, list[JsonObject]]: The editable config and its upload log.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    config["phases"] = config["phases"][:1]
    config["phases"][0].update(n_trials=1, sampler={"type": "random", "seed": 123})
    return config, uploads


def leak_tracking_worker(monkeypatch, *, action="publish", name=None):
    """Leave the first MLflow worker of one request with its cleanup unconfirmed.

    The worker's process group really runs and exits, but its lifecycle stays ``terminating`` and
    its attempt-registry entry stays, as for a worker the controller lost track of, so a later pass
    resolves it from its recorded identity. Every other request reaches the request operation
    already in place.

    :param pytest.MonkeyPatch monkeypatch: Replaces ``request_operation`` for the test.
    :param str action: Request action to match, such as ``publish`` or ``resolve``.
    :param str | None name: Upload name to match, such as ``attempt-<id>``; any request of
        ``action`` when ``None``.
    :return list[str]: The operation id of the worker left unconfirmed, once one has been.
    """
    respond = session.request_operation
    leaked = []

    def leaky(request, *, operation_id, directory, environment, deadline):
        matches = request["action"] == action and name in {None, request.get("name")}
        if not matches or leaked:
            return respond(
                request,
                operation_id=operation_id,
                directory=directory,
                environment=environment,
                deadline=deadline,
            )
        leaked.append(operation_id)
        with Path(os.devnull).open("w") as sink:
            process.run_supervised(
                "true",
                env=dict(os.environ),
                stdout=sink,
                stderr=sink,
                timeout=10,
                attempt_dir=directory,
                attempt_id=operation_id,
            )
        process.write_attempt_lifecycle(
            directory,
            attempt_id=operation_id,
            state="terminating",
            ended_by="cancelled",
            cleanup_confirmed=False,
        )
        raise UnsafeProcessCleanupError(
            f"The MLflow worker of attempt {operation_id!r} could not be confirmed gone."
        )

    patch_mlflow_requests(monkeypatch, leaky)
    return leaked


def signal_when_uploads_start(
    started: list[str], signum: int, *, count: int = 1
) -> threading.Thread:
    """Signal the test process once its upload workers register, or after 30 seconds to unblock it."""

    def send() -> None:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if len(started) >= count and len(shutdown._active_children) >= count:
                break
            time.sleep(0.02)
        os.kill(os.getpid(), signum)

    sender = threading.Thread(target=send, daemon=True)
    sender.start()
    return sender


def hang_uploads_until_killed(monkeypatch: pytest.MonkeyPatch, started: list[str]) -> None:
    """Make every MLflow upload run a real supervised worker that only a signal ends.

    The worker registers as ``runtime.remote_worker.run_worker`` registers a real one, so the
    shutdown handler names and kills it as an MLflow request. Every other request reaches the
    request operation already in place.

    :param pytest.MonkeyPatch monkeypatch: Replaces the request function for the test.
    :param list[str] started: Receives the record name of each upload as it starts.
    """
    respond = session.request_operation

    def upload_until_killed(
        request: Mapping[str, object],
        *,
        operation_id: str,
        directory: Path,
        environment: Mapping[str, str],
        deadline: float,
    ) -> JsonObject:
        if request["action"] != "publish":
            return respond(
                request,
                operation_id=operation_id,
                directory=directory,
                environment=environment,
                deadline=deadline,
            )
        started.append(str(request["name"]))
        with Path(os.devnull).open("w") as sink:
            result = process.run_supervised(
                "sleep 30",
                env=dict(os.environ),
                stdout=sink,
                stderr=sink,
                timeout=60,
                attempt_dir=directory,
                attempt_id=operation_id,
                label="MLflow request",
            )
        raise OperationOutcomeUnknownError(f"MLflow worker failed (exit {result.return_code}).")

    patch_mlflow_requests(monkeypatch, upload_until_killed)


class RunnerKilled(BaseException):
    """Stands in for the orchestrator dying, which no handler of the run may observe."""


def killed_sweep(tmp_path, monkeypatch, *, n_jobs, generation_id=None, in_flight=True):
    """Kill a sweep of ``n_jobs`` managed attempts outright, by default with all of them in flight.

    Each attempt's managed run and the generation's summary run exist. With the attempts in
    flight, the trainers never start, no outcome is recorded and every trial stays RUNNING.
    None of the run's failure handling or reconciliation runs, so it records no failed state
    and finishes no MLflow run of its own failure.

    :param str | None generation_id: The killed run's generation, as an MCP runner names it.
    :param bool in_flight: Kill the run with its trials in flight; ``False`` lets every trial
        finish, its accepted outcome sent, and kills the run before it publishes, so no trial is
        left for recovery to settle.
    :return tuple[Experiment, list, list[str]]: The experiment, the upload log, and the attempt ids.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    config["phases"] = config["phases"][:1]
    config["phases"][0].update(
        n_trials=n_jobs,
        n_jobs=n_jobs,
        allow_no_gpu_isolation=True,
        sampler={"type": "random", "seed": 1},
        search_space={"model.depth": {"type": "categorical", "choices": [1, 2, 3]}},
    )
    experiment = Experiment.model_validate(config)
    launched = threading.Barrier(n_jobs)

    def dies(*args, **kwargs):
        launched.wait(10)
        raise RunnerKilled()

    def dies_unpublished(*args, **kwargs):
        raise RunnerKilled()

    with monkeypatch.context() as patch:
        if in_flight:
            patch.setattr(phase_module, "launch_trial", dies)
            patch.setattr(phase_module, "_record_outcome", lambda *args, **kwargs: None)
        else:
            patch.setattr(generation_module, "_publish_generation", dies_unpublished)
        preflight = guards_module._preflight_existing_studies
        patch.setattr(
            guards_module,
            "_preflight_existing_studies",
            lambda *args, after_run=False, **kwargs: (
                None if after_run else preflight(*args, **kwargs)
            ),
        )
        patch.setattr(generation_module.InvocationGeneration, "record_failure", lambda *args: None)
        patch.setattr(publication, "deliver_closeout", lambda *args, **kwargs: None)
        with pytest.raises(RunnerKilled):
            run_experiment(experiment, generation_id=generation_id)
    assert not any(session.tracking_root(experiment).glob("*/delivery/generation.json"))
    trials = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    state = TrialState.RUNNING if in_flight else TrialState.COMPLETE
    assert [trial.state for trial in trials] == [state] * n_jobs
    return experiment, uploads, [trial.user_attrs[ATTEMPT_ID_ATTR] for trial in trials]


def attempt_finish_statuses(uploads, attempts):
    """Return the finish status of each upload to one of ``attempts``, in upload order."""
    names = {f"attempt-{attempt}" for attempt in attempts}
    return [request["finish"] for request in uploads if request["name"] in names]


def generation_finish_statuses(uploads):
    """Return the generation and finish status of each summary-run upload, in upload order."""
    return [
        (request["projection"]["summary"]["generation_id"], request["finish"])
        for request in uploads
        if request["name"] == "generation"
    ]


def wandb_run(
    state: str,
    summary: dict[str, object],
    rows: tuple[Mapping[str, object], ...] = (),
    on_read: Callable[[list[str]], None] | None = None,
) -> object:
    """Build a public-API run that serves its summary, history index, row count and history.

    :param str state: The run's state.
    :param dict[str, object] summary: Its summary.
    :param tuple[Mapping[str, object], ...] rows: Its history rows, each with an int ``_step``.
    :param Callable[[list[str]], None] | None on_read: Called with the keys of each history
        read, which it may fail.
    :return object: The run.
    """

    def read(*, keys: list[str], **_: object) -> list[Mapping[str, object]]:
        if on_read is not None:
            on_read(keys)
        # W&B served no rows of 15 of 20 settled runs to a scan keyed on ``_step`` alone.
        if keys == ["_step"]:
            return []
        return [row for row in rows if all(key in row for key in keys)]

    last = max((row["_step"] for row in rows if isinstance(row["_step"], int)), default=None)
    return SimpleNamespace(
        state=state,
        summary_metrics=summary,
        history_keys=None
        if last is None
        else {
            "lastStep": last,
            # The index counts a type sample per key, two whatever the history's length.
            "keys": {"_step": {"typeCounts": [{"type": "number", "count": 2}]}},
        },
        historyLineCount=len(rows),
        history=read,
        scan_history=read,
    )


def serve_wandb_lookups(
    monkeypatch: pytest.MonkeyPatch,
    lookup: Callable[[str, int], object],
    *,
    one_lookup_per_client: bool = False,
) -> tuple[ManualClock, list[str]]:
    """Serve public API lookups on a manual clock.

    :param pytest.MonkeyPatch monkeypatch: Fixture replacing the SDK client and clock.
    :param Callable[[str, int], object] lookup: Answers a run path and its zero-based lookup index.
    :param bool one_lookup_per_client: Require a new client for every lookup, defaults to False.
    :return tuple[ManualClock, list[str]]: The clock and the paths looked up.
    """
    public = pytest.importorskip("wandb.apis.public")
    clock = install_manual_clock(monkeypatch, wandb_reader)
    paths: list[str] = []

    class Api:
        def __init__(self, **kwargs: object) -> None:
            self.used = False

        def run(self, path: str) -> object:
            assert not (one_lookup_per_client and self.used), "a client served a second lookup"
            self.used = True
            paths.append(path)
            return lookup(path, len(paths) - 1)

    monkeypatch.setattr(public, "Api", Api)
    return clock, paths


def serve_wandb_runs(
    monkeypatch: pytest.MonkeyPatch, runs: Mapping[str, object]
) -> tuple[ManualClock, list[str]]:
    """Answer each lookup of ``<entity>/<project>/<id>`` with ``runs[id]`` on a manual clock.

    An ID not in ``runs`` gets W&B's missing-run answer.

    :param pytest.MonkeyPatch monkeypatch: Fixture replacing the SDK client and clock.
    :param Mapping[str, object] runs: The runs W&B holds, by run ID.
    :return tuple[ManualClock, list[str]]: The clock and the paths looked up.
    """

    def lookup(path: str, _read: int) -> object:
        run_id = path.rsplit("/", 1)[-1]
        if run_id not in runs:
            raise ValueError(f"Could not find run {path}")
        return runs[run_id]

    return serve_wandb_lookups(monkeypatch, lookup)


def attach_wandb_transport(api: object, transport: object) -> None:
    """Initialize the real SDK client's instance fields for a test transport without authenticating."""
    vars(api).update(_runs={}, _service_api=transport, api_key=None)


@dataclasses.dataclass(frozen=True)
class SwitchableWandb:
    """A fake W&B server the real supervised reader polls, switched by a mode file.

    ``up`` answers a finished run whose summary holds ``x=1.0``, ``crashed`` answers a run
    that crashed, ``denied`` rejects the credentials with HTTP 401, and ``hang`` touches
    ``hung`` and blocks. Every run lookup appends the mode it saw to ``polls``.
    """

    mode: Path
    polls: Path
    hung: Path

    def switch(self, mode: str) -> None:
        """Answer every later run lookup in ``mode``.

        :param str mode: ``up``, ``empty`` (summary still unpublished), ``crashed``, ``denied`` or ``hang``.
        """
        self.mode.write_text(mode)

    def lookups(self, mode: str) -> int:
        """Count the run lookups answered in ``mode`` so far.

        :param str mode: Mode to count.
        :return int: Lookups that saw ``mode``.
        """
        if not self.polls.exists():
            return 0
        return self.polls.read_text().splitlines().count(mode)


def switchable_wandb(install_sdk, tmp_path: Path) -> SwitchableWandb:
    """Install a fake ``wandb.apis.public`` for the real reader worker, starting ``up``.

    :param install_sdk: The ``wandb_worker_sdk`` fixture's installer.
    :param Path tmp_path: Directory holding the mode, lookup and hang files.
    :return SwitchableWandb: The switch and its lookup log.
    """
    tracker = SwitchableWandb(
        tmp_path / "wandb-mode", tmp_path / "wandb-lookups", tmp_path / "wandb-hung"
    )
    tracker.switch("up")
    install_sdk(f"""
        import time
        from pathlib import Path

        class _Denied(Exception):
            response = type("Response", (), {{"status_code": 401}})()

        class Api:
            def __init__(self, **kwargs):
                pass

            def run(self, path):
                mode = Path({str(tracker.mode)!r}).read_text()
                with Path({str(tracker.polls)!r}).open("a") as polls:
                    polls.write(mode + "\\n")
                if mode == "hang":
                    Path({str(tracker.hung)!r}).touch()
                    time.sleep(60)
                if mode == "denied":
                    raise _Denied("credentials rejected")
                state = "crashed" if mode == "crashed" else "finished"
                summary = {{}} if mode == "empty" else {{"x": 1.0}}
                return type("Run", (), {{"state": state, "summary_metrics": summary}})()
    """)
    return tracker


def wandb_objective_experiment(
    tmp_path: Path,
    *,
    n_trials: int,
    n_jobs: int = 1,
    switch_at_launch: tuple[SwitchableWandb, int, str] | None = None,
    max_consecutive_failures: int = 5,
    timeout_seconds: float = 30,
) -> tuple[Experiment, Path]:
    """Build a persistent sweep whose objective W&B reports once its trainer exits cleanly.

    Each trainer launch appends a line to the returned log and waits until ``n_jobs``
    trainers have launched, so parallel trials finish training together.

    :param Path tmp_path: Directory holding the ledger, workdir, trainer and launch log.
    :param int n_trials: The phase's trial target.
    :param int n_jobs: The phase's parallel workers.
    :param tuple[SwitchableWandb, int, str] | None switch_at_launch: The fake W&B server, a
        launch number and a mode: that launch's trainer switches the server to the mode, so
        its own evidence and every later lookup see it.
    :param int max_consecutive_failures: The phase's failure limit.
    :param float timeout_seconds: One W&B capture's polling budget, defaults to 30.
    :return tuple[Experiment, Path]: The experiment and its trainer launch log.
    """
    from phasesweep.config.models import Metric
    from phasesweep.evidence.models import WandbExtractor
    from tests.conftest import make_experiment, write_trainer

    launches = tmp_path / "launches"
    switch = (
        None
        if switch_at_launch is None
        else (switch_at_launch[1], str(switch_at_launch[0].mode), switch_at_launch[2])
    )
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import time
        from pathlib import Path
        launches = Path({str(launches)!r})
        with launches.open("a") as log:
            log.write("launch\\n")
        switch = {switch!r}
        if switch is not None and len(launches.read_text().splitlines()) == switch[0]:
            Path(switch[1]).write_text(switch[2])
        deadline = time.monotonic() + 15
        while len(launches.read_text().splitlines()) < {n_jobs} and time.monotonic() < deadline:
            time.sleep(0.02)
        """,
    )
    remote = WandbExtractor(
        type="wandb",
        base_url="https://example.test",
        entity="e",
        project="p",
        metric_key="x",
        poll_seconds=0.01,
        timeout_seconds=timeout_seconds,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(extractor=remote, max=None),
        n_trials=n_trials,
        n_jobs=n_jobs,
        max_consecutive_failures=max_consecutive_failures,
    )
    return experiment, launches
