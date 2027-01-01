"""Native MLflow configuration, history, binding, and retry contracts."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from phasesweep.config.models import Experiment
from phasesweep.errors import UnsafeProcessCleanupError
from phasesweep.evidence.mlflow import observation_id, select_observation
from phasesweep.evidence.models import MlflowExtractor
from phasesweep.runtime.json import JsonObject
from phasesweep.tracking import mlflow as mlflow_worker
from phasesweep.tracking.mlflow import (
    ObjectiveMissingError,
    OperationOutcomeUnknownError,
    OperationRejectedError,
    OperationUnavailableError,
    _capture,
    _create,
    _find,
)
from phasesweep.tracking.models import MlflowSettings
from tests import tracking_helpers
from tests.conftest import invoke_cli_boundary, write_experiment_config
from tests.tracking_helpers import (
    attempt_identity,
    bind_mlflow_attempt,
    mlflow_binding,
    mlflow_run,
    mlflow_trial_context,
    native_experiment,
    resolve_creations,
    run_mlflow_worker_in_process,
)


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_mlflow_http_server_uses_parent_death_hook_only_on_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """Start the server with the host's available launch hook and always clean up on exit."""
    store = tmp_path / "migrated.db"
    store.touch()
    process = Mock()
    popen = Mock(return_value=process)
    sock = Mock()
    sock.getsockname.return_value = ("127.0.0.1", 5000)
    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(MlflowClient=Mock()))
    monkeypatch.setattr(tracking_helpers, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(tracking_helpers, "subprocess", SimpleNamespace(Popen=popen))
    monkeypatch.setattr(
        tracking_helpers, "socket", SimpleNamespace(socket=lambda: nullcontext(sock))
    )
    urlopen = Mock(return_value=nullcontext(SimpleNamespace(status=200)))
    monkeypatch.setattr(
        tracking_helpers, "urllib", SimpleNamespace(request=SimpleNamespace(urlopen=urlopen))
    )
    monkeypatch.setattr(tracking_helpers, "console_script", lambda name: tmp_path / name)

    with tracking_helpers.mlflow_http_server(tmp_path, store):
        pass

    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=15)
    popen.assert_called_once()
    hook = tracking_helpers.die_with_parent if platform == "linux" else None
    assert popen.call_args.kwargs.get("preexec_fn") is hook


def spec(selection="last", **kwargs):
    """Build an explicit native history selector."""
    return MlflowExtractor(type="mlflow", metric_key="loss", select=selection, **kwargs)


@pytest.mark.parametrize(
    "selection,kwargs,expected",
    [("last", {}, 7), ("min", {}, 2), ("max", {}, 9), ("step", {"step": 1}, 2)],
)
def test_ordering(selection, kwargs, expected):
    """Select by native step, timestamp or value independent of API ordering."""
    history = [
        {"value": 7, "step": 3, "timestamp": 2},
        {"value": 2, "step": 1, "timestamp": 4},
        {"value": 9, "step": 0, "timestamp": 5},
        {"value": 3, "step": 1, "timestamp": 2},
    ]
    assert select_observation(history, spec(selection, **kwargs))["value"] == expected


def test_duplicate_nan_in_mlflow_history():
    """A repeated NaN counts as a single non-finite observation."""
    history = [
        {"value": float("nan"), "step": 1, "timestamp": 1},
        {"value": float("nan"), "step": 1, "timestamp": 1},
        {"value": 0.25, "step": 2, "timestamp": 2},
    ]
    assert select_observation(history, spec("last"))["value"] == 0.25
    with pytest.raises(ValueError, match="Selected MLflow observation is non-finite"):
        select_observation(history, spec("step", step=1))
    with pytest.raises(ValueError, match="min/max history contains non-finite"):
        select_observation(history, spec("min"))
    history[1]["value"] = 0.5
    with pytest.raises(ValueError, match="conflicting values"):
        select_observation(history, spec("last"))


@pytest.mark.parametrize("selection", ["min", "max"])
def test_tie_earliest_position(selection):
    history = [
        {"value": 2, "step": 4, "timestamp": 1},
        {"value": 2, "step": 1, "timestamp": 3},
        {"value": 2, "step": 1, "timestamp": 2},
    ]
    assert select_observation(history, spec(selection)) == {"value": 2.0, "step": 1, "timestamp": 2}


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"value": True, "step": 0, "timestamp": 1}],
        [{"value": float("nan"), "step": 0, "timestamp": 1}],
        [{"value": 1, "step": 0, "timestamp": 1}, {"value": 2, "step": 0, "timestamp": 1}],
        [{"value": 1, "step": -1, "timestamp": 1}],
        [{"value": 10**400, "step": 0, "timestamp": 1}],
    ],
)
def test_invalid_history(history):
    with pytest.raises(ValueError):
        select_observation(history, spec())


@pytest.mark.parametrize(
    "uri,accepted",
    [
        ("databricks", True),
        ("databricks://WorkProfile", True),
        ("http://localhost:5000", True),
        ("databricks://Work Profile", False),
        ("http://@localhost:5000", False),
        ("http://:@localhost:5000", False),
        ("databricks://@WorkProfile", False),
    ],
)
def test_native_target_spelling(uri, accepted):
    if not accepted:
        with pytest.raises(ValidationError, match="no spaces in the profile name"):
            MlflowSettings(tracking_uri=uri, experiment_name="existing")
        return
    assert MlflowSettings(tracking_uri=uri, experiment_name="existing").tracking_uri == uri


@pytest.mark.parametrize("status", ["FAILED", "KILLED"])
@pytest.mark.parametrize("delivered", [False, True], ids=["trainer", "outcome-tag-only"])
def test_unsuccessful_remote_cannot_be_finished(status, delivered):
    """A run the trainer ended unsuccessfully, or one with only an outcome tag, is never read."""
    binding = mlflow_binding()
    run = mlflow_run(binding, status=status)
    run.data.tags.update({"phasesweep.outcome": status} if delivered else {})
    client = SimpleNamespace(get_run=lambda _: run)
    objective = spec()
    request = {
        "binding": binding,
        "earlier": [],
        "query": {
            "objective": objective.model_dump(),
            "selections": {observation_id(objective): objective.model_dump()},
            "gates": [],
        },
        "settings": {"timeout_seconds": 1, "poll_seconds": 2},
        "timeout_at": 0,
    }
    with pytest.raises(ValueError, match=f"ended in '{status}'; only finished runs can provide"):
        _capture(client, request)


class _Page(list):
    """One page of run-search results with no next page."""

    token = None


def _creation_client(*, search=None, create_run=None):
    """Build a fake SDK client over one experiment whose creation never succeeds unprompted."""

    def never_created(*args, **kwargs):
        pytest.fail("This test never creates a run.")

    return SimpleNamespace(
        get_experiment=lambda _: SimpleNamespace(experiment_id="1", lifecycle_stage="active"),
        search_runs=search or (lambda *a, **k: _Page()),
        create_run=create_run or never_created,
    )


def _server_error(code):
    def error():
        from mlflow.exceptions import MlflowException
        from mlflow.protos import databricks_pb2

        return MlflowException("private server detail", error_code=getattr(databricks_pb2, code))

    return error


def _connection_lost():
    from requests.exceptions import ConnectionError as RequestsConnectionError

    return RequestsConnectionError("private connection detail")


def _timed_out():
    from mlflow.exceptions import MlflowException

    return MlflowException("API request to private-host failed with timeout exception.")


_REJECTIONS = (
    "INVALID_PARAMETER_VALUE",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "RESOURCE_DOES_NOT_EXIST",
    "BAD_REQUEST",
    "RESOURCE_ALREADY_EXISTS",
)


@pytest.mark.parametrize(
    "stage,failure,definite",
    [
        *[("create_run", _server_error(code), True) for code in _REJECTIONS],
        ("create_run", _server_error("INTERNAL_ERROR"), False),
        ("create_run", _server_error("TEMPORARILY_UNAVAILABLE"), False),
        ("create_run", _timed_out, False),
        ("create_run", _connection_lost, False),
        ("create_run", lambda: OSError("private socket detail"), False),
        ("search_runs", _server_error("INTERNAL_ERROR"), True),
        ("search_runs", _timed_out, True),
    ],
    ids=[
        *[f"rejected-{code.lower()}" for code in _REJECTIONS],
        "server-error",
        "unavailable",
        "timeout",
        "connection",
        "socket",
        "search-server-error",
        "search-timeout",
    ],
)
def test_worker_separates_definite_failures_from_unknown_outcomes(stage, failure, definite):
    """Only a server rejection, or a failure before the request is sent, proves no run exists."""
    error = failure()

    def fail(*args, **kwargs):
        raise error

    client = _creation_client(
        search=fail if stage == "search_runs" else None,
        create_run=fail if stage == "create_run" else None,
    )
    request = {"binding": attempt_identity(), "settings": {"experiment_id": "1"}, "run_name": "r"}
    if definite:
        with pytest.raises(type(error)) as caught:
            _create(client, request)
        assert caught.value is error
    else:
        with pytest.raises(OperationOutcomeUnknownError) as caught:
            _create(client, request)
        assert caught.value.__cause__ is error
        assert "private" not in str(caught.value)
        assert type(error).__name__ in str(caught.value)


def test_verification_failure_is_unknown_only_for_a_run_this_call_created():
    """A run this call created exists whatever verification says; only its binding is in doubt."""
    binding = mlflow_binding()
    deleted = mlflow_run(binding)
    deleted.info.lifecycle_stage = "deleted"
    created = []

    def create_run(*args, **kwargs):
        created.append(kwargs["tags"])
        return deleted

    client = _creation_client(create_run=create_run)
    request = {"binding": attempt_identity(), "settings": {"experiment_id": "1"}, "run_name": "r"}
    with pytest.raises(OperationOutcomeUnknownError, match="created run failed its") as caught:
        _create(client, request)
    assert isinstance(caught.value.__cause__, ValueError)
    assert len(created) == 1
    # A run found by search was not created by this call, so contradicting the identity is definite.
    client.search_runs = lambda *a, **k: _Page([deleted])
    with pytest.raises(ValueError, match=f"run {deleted.info.run_id} is deleted") as caught:
        _create(client, request)
    assert not isinstance(caught.value, OperationOutcomeUnknownError)
    assert len(created) == 1


@pytest.mark.parametrize(
    "pages,timeout_after,expected_searches,expected",
    [
        ([[mlflow_run(mlflow_binding())]], 10, 1, {"found": True, "binding": mlflow_binding()}),
        (
            [[], [], [mlflow_run(mlflow_binding())]],
            10,
            3,
            {"found": True, "binding": mlflow_binding()},
        ),
        ([[]], 0, 1, {"found": False}),
        ([[mlflow_run(mlflow_binding()), mlflow_run(mlflow_binding())]], 10, 1, ValueError),
    ],
    ids=["found", "found-late", "absent", "ambiguous"],
)
def test_find_polls_for_the_identity_and_never_creates(
    pages, timeout_after, expected_searches, expected
):
    """A find searches at least once, polls until its bound, and has no way to create."""
    searches = []
    remaining = list(pages)

    def search(*args, **kwargs):
        searches.append(kwargs["filter_string"])
        return _Page(remaining.pop(0))

    client = _creation_client(search=search)
    request = {
        "action": "find",
        "binding": attempt_identity(),
        "settings": {"experiment_id": "1", "poll_seconds": 0.01, "timeout_seconds": 10},
        "timeout_at": time.monotonic() + timeout_after,
    }
    if expected is ValueError:
        with pytest.raises(ValueError, match="Several MLflow runs carry the tags"):
            _find(client, request)
    else:
        assert _find(client, request) == expected
    assert len(searches) == expected_searches
    assert all("phasesweep.attempt_id" in query for query in searches)


@pytest.mark.parametrize(
    "source,name,prefix",
    [
        ("constraint", "acc@1", "constraint"),
        ("observation", "a//b", "observed"),
        ("observation", "a/./b", "observed"),
        ("constraint", "a/../b", "constraint"),
        ("constraint", "x" * 230, "constraint"),
        ("observation", "x" * 231, "observed"),
        ("fixed_overrides", "x" * 231, "override"),
        ("search_space", "x" * 231, "override"),
        ("repeats", "x" * 231, "override"),
    ],
)
@pytest.mark.parametrize("publishing", [True, False])
def test_mlflow_published_keys_validated_only_with_target(
    tmp_path, source, name, prefix, publishing
):
    config = native_experiment(tmp_path).model_dump()
    local_extractor = {"type": "json", "path": "result.json", "key": "x"}
    if source == "constraint":
        config["constraints"][0]["name"] = name
    elif source == "observation":
        config["observe"] = [{"name": name, "extractor": local_extractor}]
    elif source == "repeats":
        config["phases"][0]["repeats"] = {"key": name, "values": [1, 2]}
        config["phases"][0]["n_trials"] = 4
    else:
        config["phases"][0][source] = {
            name: 1 if source == "fixed_overrides" else {"type": "categorical", "choices": [1, 2]}
        }
    if not publishing:
        config["mlflow"] = None
        config["metric"]["extractor"] = local_extractor
        config["constraints"][0]["extractor"] = local_extractor
        for phase in config["phases"]:
            phase["gates"] = []
        Experiment.model_validate(config)
        return
    with pytest.raises(ValidationError) as caught:
        Experiment.model_validate(config)
    message = str(caught.value)
    assert repr(name) in message
    assert source in message
    assert f"phasesweep.{prefix}.{name}" in message
    assert "which MLflow refuses" in message


@pytest.mark.parametrize("field", ["objective", "constraint", "metrics", "params", "tags"])
def test_mlflow_reads_refuse_the_phasesweep_namespace(tmp_path, field):
    """Every MLflow read spec refuses a name PhaseSweep itself writes onto the run."""
    key = "phasesweep.objective"
    config = native_experiment(tmp_path).model_dump()
    gate = {"type": "mlflow_required", field: [key]}
    if field == "objective":
        config["metric"]["extractor"]["metric_key"] = key
    elif field == "constraint":
        config["constraints"][0]["extractor"]["metric_key"] = key
    else:
        config["phases"][0]["gates"] = [gate]
    with pytest.raises(ValidationError) as caught:
        Experiment.model_validate(config)
    message = str(caught.value)
    assert repr(key) in message
    assert "written by PhaseSweep" in message


_ABSENT = {"found": False}


def _write_pending(path, identity):
    from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION
    from phasesweep.tracking import session

    path.parent.mkdir(parents=True, exist_ok=True)
    session.write_record(
        path, {"schema_version": MLFLOW_RECORD_SCHEMA_VERSION, "identity": identity}
    )
    return path


def test_sync_binds_late_runs_and_retires_expired_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bind found runs at any age and retire absent ones outside the request window."""
    from phasesweep.engine.paths import _experiment_dir
    from phasesweep.tracking import session

    experiment = native_experiment(tmp_path)
    first, second = "1" * 32, "2" * 32
    root = session.tracking_root(experiment)

    def pending_path(generation: str, attempt: str) -> Path:
        directory = session.attempt_tracking_dir(_experiment_dir(experiment), generation, attempt)
        return directory / session.PENDING_ATTEMPT_BINDING_FILE

    pending = {
        "generation": _write_pending(
            root / first / "generation-binding.pending.json", attempt_identity(first, first)
        ),
        "absent": _write_pending(
            pending_path(first, "absent"),
            attempt_identity(first, "absent"),
        ),
        "bound": _write_pending(
            pending_path(first, "bound"),
            attempt_identity(first, "bound"),
        ),
        "other": _write_pending(
            pending_path(second, "late"),
            attempt_identity(second, "late"),
        ),
    }
    session.write_record(pending["bound"].with_name("mlflow-binding.json"), mlflow_binding())
    os.utime(pending["generation"], (0, 0))
    searched = []

    def find(experiment, generation_id, request, environment, deadline=None):
        searched.append((generation_id, request["action"], request["binding"]["attempt_id"]))
        assert request["timeout_at"] <= time.monotonic()
        if request["binding"]["attempt_id"] == "absent":
            return _ABSENT
        return {"found": True, "binding": {**request["binding"], "run_id": "late-run"}}

    monkeypatch.setattr(session, "call_tracking", find)
    resolve_creations(experiment, first)
    assert sorted(searched) == sorted([(first, "find", first), (first, "find", "absent")])
    assert session.read_binding(root / first, "generation-binding.json")["run_id"] == "late-run"
    assert not pending["generation"].exists()
    assert not pending["bound"].exists()
    # A record whose search finds nothing, and another generation's, stay pending.
    assert pending["absent"].exists() and pending["other"].exists()
    assert not pending["absent"].with_name("mlflow-binding.json").exists()

    os.utime(pending["absent"], (0, 0))
    resolve_creations(experiment, None)
    assert not pending["other"].exists()
    assert session.read_binding(pending["other"].parent)["run_id"] == "late-run"
    assert not pending["absent"].exists()
    assert not pending["absent"].with_name("mlflow-binding.json").exists()
    assert {action for _, action, _ in searched} == {"find"}


@pytest.mark.parametrize(
    ("outcome", "searched"),
    [
        (TimeoutError("MLflow operation exceeded its deadline."), 1),
        (OperationUnavailableError("tracking server unreachable"), 1),
        (OperationOutcomeUnknownError("MLflow worker failed (exit 1)."), 1),
        (RuntimeError("MLflow find failed (MlflowException: PERMISSION_DENIED)."), 2),
    ],
    ids=["timeout", "unavailable", "outcome-unknown", "answered-failure"],
)
def test_a_creation_search_without_an_answer_ends_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: Exception, searched: int
) -> None:
    """A search MLflow gives no answer to leaves every later intent unsearched and pending.

    The pass stops its delivery sending, so no upload follows. A failure MLflow answered
    concerns that one record, so the next intent is still searched.
    """
    from phasesweep.tracking import session

    experiment = native_experiment(tmp_path)
    resolve_creations(experiment, None)
    root = session.tracking_root(experiment)
    paths = [
        _write_pending(
            root / generation / "generation-binding.pending.json",
            attempt_identity(generation, generation),
        )
        for generation in ("1" * 32, "2" * 32)
    ]
    for path in paths:
        os.utime(path, (0, 0))
    sent: list[str] = []

    def find(experiment: Experiment, generation_id: str, *args: object, **kwargs: object) -> None:
        sent.append(generation_id)
        raise outcome

    monkeypatch.setattr(session, "call_tracking", find)
    tally = session.DeliveryTally()
    resolve_creations(experiment, None, tally=tally)
    assert tally.sending is (searched == 2)
    assert sent == ["1" * 32, "2" * 32][:searched]
    assert all(path.exists() for path in paths)


@pytest.mark.parametrize("field", ["run_id", "experiment_id", "attempt_id", "unbound"])
def test_wrong_binding_is_rejected_before_remote_access(tmp_path, monkeypatch, field):
    from phasesweep.evidence.evaluation import ExtractorError, _capture_mlflow
    from phasesweep.tracking import session

    binding = mlflow_binding()
    expected = {k: v for k, v in binding.items() if k != "run_id"}
    if field == "run_id":
        expected["run_id"] = "another-run"
    elif field != "unbound":
        binding[field] = "another-identity"
    ctx = mlflow_trial_context(tmp_path)
    directory = session.attempt_tracking_dir(tmp_path, ctx.generation_id, ctx.attempt_id)
    session.write_record(directory / session.EXPECTED_BINDING_FILE, expected)
    if field != "unbound":
        session.write_record(directory / session.BINDING_FILE, binding)

    def remote(*args, **kwargs):
        pytest.fail("A foreign binding must not contact MLflow")

    monkeypatch.setattr("phasesweep.tracking.mlflow.request_operation", remote)
    match = "bind_mlflow_run" if field == "unbound" else f"{session.BINDING_FILE} is damaged"
    with pytest.raises(ExtractorError, match=match):
        _capture_mlflow(ctx, deadline=None)


@pytest.mark.parametrize("reused", [False, True], ids=["own-directory", "reused-directory"])
def test_finished_without_a_required_metric_reaches_the_trial_as_the_extractor_error(
    tmp_path, monkeypatch, reused
):
    """The worker's report crosses the real entry point and response reader unchanged, and in a directory an earlier attempt used it leaves nothing to score, so the attempt reruns with a fresh run instead of failing."""
    import mlflow

    from phasesweep.evidence.baseline import EvidenceBaseline
    from phasesweep.evidence.evaluation import (
        ExtractorError,
        NothingToScoreError,
        _capture_mlflow,
    )

    binding, ctx = bind_mlflow_attempt(tmp_path)
    if reused:
        ctx = dataclasses.replace(ctx, baseline=EvidenceBaseline(True, {}, 1.0))
    run = mlflow_run(binding, metrics={"cost": 1.0, "accuracy": 0.9})
    monkeypatch.setattr(
        mlflow, "MlflowClient", lambda tracking_uri: SimpleNamespace(get_run=lambda _: run)
    )
    run_mlflow_worker_in_process(monkeypatch)
    expected = NothingToScoreError if reused else ExtractorError
    with pytest.raises(expected) as failure:
        _capture_mlflow(ctx, deadline=None)
    assert type(failure.value) is expected
    assert str(failure.value) == (
        f"MLflow run {binding['run_id']} finished without metric 'eval/loss'; "
        "available metric keys: ['accuracy', 'cost']."
    )


@pytest.mark.parametrize(
    "state,cleanup_confirmed,retired",
    [
        ("allocated", None, True),
        ("exited", True, True),
        ("exited", False, False),
        ("launching", None, False),
    ],
)
def test_tracking_operation_retires_its_entry_only_on_proven_cleanup(
    tmp_path, state, cleanup_confirmed, retired
):
    """The registry entry outlives a worker whose cleanup the lifecycle record does not prove."""
    from phasesweep.engine.paths import _attempts_dir
    from phasesweep.runtime.process import write_attempt_lifecycle
    from phasesweep.tracking.session import tracking_operation

    experiment = native_experiment(tmp_path)
    with tracking_operation(experiment, "a" * 32) as (operation_id, directory):
        assert len(list(_attempts_dir(experiment).glob("*.json"))) == 1
        write_attempt_lifecycle(
            directory,
            attempt_id=operation_id,
            state=state,
            cleanup_confirmed=cleanup_confirmed,
        )
    assert bool(list(_attempts_dir(experiment).glob("*.json"))) is not retired


def test_missing_sdk_is_refused_before_any_trial(tmp_path, monkeypatch):
    from phasesweep.engine.run import run_experiment
    from phasesweep.errors import PhaseSweepError
    from phasesweep.tracking.publication import sync_tracking

    monkeypatch.setitem(sys.modules, "mlflow", None)
    monkeypatch.setattr(
        "phasesweep.tracking.session.prepare_attempt",
        lambda *a, **k: pytest.fail("No trial may be allocated without the SDK"),
    )
    experiment = native_experiment(tmp_path)
    for operation in (run_experiment, sync_tracking):
        with pytest.raises(PhaseSweepError, match=r"phasesweep\[mlflow\]"):
            operation(experiment)


@pytest.mark.parametrize("verbose", [False, True])
def test_cli_announces_mlflow_check_before_requesting_an_unavailable_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verbose: bool,
) -> None:
    """The first MLflow request can take its full timeout, so stderr shows what the run is waiting for."""
    pytest.importorskip("mlflow")
    experiment = native_experiment(tmp_path)
    path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    received: list[object] = []

    def unavailable(request: JsonObject, **_: object) -> JsonObject:
        received.append(request["action"])
        before_wait = capsys.readouterr()
        assert "checking MLflow target (up to 1 s per request)" in before_wait.err
        assert before_wait.out == ""
        raise TimeoutError

    tracking_helpers.patch_mlflow_requests(monkeypatch, unavailable)
    args = ["run", str(path), "--set", "mlflow.timeout_seconds=1"]
    if verbose:
        args.append("--verbose")
    assert invoke_cli_boundary(args, monkeypatch) == 75
    assert received == ["resolve"]
    after_wait = capsys.readouterr()
    assert "did not answer within timeout_seconds (1 s)" in after_wait.err
    assert after_wait.out == ""


@pytest.mark.parametrize(
    "return_code,timed_out,response,expected",
    [
        (0, False, {"status": "ok", "result": {"x": 1}}, {"x": 1}),
        (0, False, {"status": "error", "message": "rejected"}, OperationRejectedError),
        (0, False, {"status": "unavailable", "message": "refused"}, OperationUnavailableError),
        (
            0,
            False,
            {"status": "unknown", "message": "may have taken effect"},
            OperationOutcomeUnknownError,
        ),
        (
            0,
            False,
            {"status": "objective_missing", "message": "no objective"},
            ObjectiveMissingError,
        ),
        (0, True, {}, TimeoutError),
        (1, False, {}, OperationOutcomeUnknownError),
        (0, False, {"status": "ok", "result": [1]}, OperationOutcomeUnknownError),
        (
            0,
            False,
            UnsafeProcessCleanupError("uncertain worker cleanup"),
            UnsafeProcessCleanupError,
        ),
    ],
)
def test_worker_outcomes_reach_the_controller_as_distinct_exceptions(
    tmp_path, monkeypatch, return_code, timed_out, response, expected
):
    """The controller distinguishes a rejection from an unanswered request or unsafe cleanup."""
    from phasesweep.runtime.process import ProcessResult

    result = ProcessResult(return_code=return_code, timed_out=timed_out, pid=0, duration_seconds=0)

    def run_worker(*args, **kwargs):
        if isinstance(response, Exception):
            raise response
        return result, response, None

    monkeypatch.setattr(mlflow_worker, "run_worker", run_worker)
    call = {"operation_id": "op", "directory": tmp_path, "environment": {}, "deadline": 0.0}
    if isinstance(expected, dict):
        assert mlflow_worker.request_operation({}, **call) == expected
    else:
        with pytest.raises(expected) as caught:
            mlflow_worker.request_operation({}, **call)
        assert type(caught.value) is expected


@pytest.mark.parametrize("configured", ["http://localhost:5000", "http://127.0.0.1:5001"])
def test_a_missing_recorded_run_leaves_capture_unanswered(tmp_path, monkeypatch, configured):
    """A missing run can mean another store at either the same or a different address."""
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

    def missing(request):
        raise MlflowException("no such run", error_code=RESOURCE_DOES_NOT_EXIST)

    monkeypatch.setattr(mlflow_worker, "_dispatch", missing)
    request = tmp_path / "request.json"
    binding = mlflow_binding()
    request.write_text(
        json.dumps(
            {
                "action": "capture",
                "settings": {"tracking_uri": configured},
                "binding": None,
                "earlier": [binding],
            }
        ),
        encoding="utf-8",
    )

    response = mlflow_worker.respond(request)

    assert response["status"] == "unavailable"
    missing_run = (
        "a run this trial logged to"
        if configured == binding["tracking_uri"]
        else f"a run this sweep recorded at {binding['tracking_uri']!r}"
    )
    assert response["message"].endswith(f": MLflow at {configured!r} does not hold {missing_run}.")


def test_missing_mlflow_step_names_requested_and_available_steps() -> None:
    """A missing selected step identifies the metric and steps the operator can choose."""
    history = [{"value": 1.0, "step": step, "timestamp": 0} for step in (10, 2, 0)]
    with pytest.raises(ValueError) as failure:
        select_observation(history, spec("step", step=5))
    assert "loss" in str(failure.value) and "5" in str(failure.value)
    assert "[0, 2, 10]" in str(failure.value)


def test_env_tracking_uri_conflicts_only_with_a_different_target(tmp_path):
    """An env tracking URI that normalizes to the configured one is no conflict; another target is."""
    config = native_experiment(tmp_path).model_dump()
    config["env"] = {"MLFLOW_TRACKING_URI": "HTTP://127.0.0.1:5000/"}
    Experiment.model_validate(config)
    config["env"] = {"MLFLOW_TRACKING_URI": "http://127.0.0.1:5001"}
    refusal = (
        r"env\.MLFLOW_TRACKING_URI is 'http://127\.0\.0\.1:5001', but the `mlflow` block sets "
        r"'http://127\.0\.0\.1:5000'\."
    )
    with pytest.raises(ValidationError, match=refusal):
        Experiment.model_validate(config)
