"""MLflow failures identify the configured target and missing evidence."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import TrackingTargetUnavailableError
from phasesweep.errors import OperatorAction
from phasesweep.runtime.json import JsonObject
from phasesweep.tracking import session
from phasesweep.tracking.mlflow import (
    OperationOutcomeUnknownError,
    OperationRejectedError,
    OperationUnavailableError,
)
from phasesweep.tracking.records import TrackingAction
from tests.tracking_helpers import (
    ManualClock,
    attempt_identity,
    mlflow_binder,
    mlflow_binding,
    native_experiment,
)


@pytest.mark.parametrize(
    ("selector", "value"), [("experiment_name", "missing-trainer"), ("experiment_id", "42")]
)
def test_tracking_target_refusal_names_configured_experiment_and_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str, value: str
) -> None:
    """The operator can identify which configured MLflow target needs fixing."""
    original = native_experiment(tmp_path)
    assert original.mlflow is not None
    target = original.mlflow.model_dump()
    target.pop("experiment_name")
    target.pop("experiment_id")
    target.update(tracking_uri="http://127.0.0.1:54321", **{selector: value})
    experiment = Experiment.model_validate({**original.model_dump(), "mlflow": target})

    def unavailable(*_args: object, **_kwargs: object) -> JsonObject:
        raise OperationRejectedError("MLflow experiment is missing or deleted.")

    monkeypatch.setattr(session, "call_tracking", unavailable)
    with pytest.raises(TrackingTargetUnavailableError) as refused:
        session.require_tracking_target(
            experiment, generation_id="diagnostic", environment={}, deadline=None
        )
    message = str(refused.value)
    assert value in message
    assert "http://127.0.0.1:54321" in message
    assert "No trial was started" in message


@pytest.mark.parametrize(
    ("failure", "action"),
    [
        ("refused", OperatorAction.FIX_CONFIG),
        ("timeout", OperatorAction.RETRY),
        ("unavailable", OperatorAction.RETRY),
        ("outcome-unknown", OperatorAction.RETRY),
        ("creation-unconfirmed", OperatorAction.RETRY),
    ],
)
def test_a_target_that_gives_no_answer_gets_the_retry_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, action: OperatorAction
) -> None:
    """A target check MLflow gives no answer to is retried; one MLflow answered with a refusal is fixed.

    No answer covers a timeout, a refused connection, a lost worker answer, and a summary-run
    creation whose answer was lost and whose run a search did not find yet. A missing
    experiment is an answer, which a retry would only meet again.
    """
    experiment = native_experiment(tmp_path)
    errors = {
        "refused": OperationRejectedError("MLflow experiment is missing or deleted."),
        "timeout": TimeoutError("MLflow operation exceeded its deadline."),
        "unavailable": OperationUnavailableError("the tracking server refused the connection"),
        "outcome-unknown": OperationOutcomeUnknownError("MLflow worker failed (exit 1)."),
    }

    def tracker(
        _experiment: object,
        _generation: str,
        request: TrackingAction,
        *_args: object,
        **_kwargs: object,
    ) -> JsonObject:
        if failure != "creation-unconfirmed":
            raise errors[failure]
        if request["action"] == "resolve":
            return {"experiment_id": "1"}
        if request["action"] == "create":
            raise TimeoutError("MLflow operation exceeded its deadline.")
        return {"found": False}

    monkeypatch.setattr(session, "call_tracking", tracker)
    with pytest.raises(TrackingTargetUnavailableError) as refused:
        session.require_tracking_target(
            experiment, generation_id="diagnostic", environment={}, deadline=None
        )
    assert refused.value.action is action
    # A refusal MLflow answered has no step of its own; no answer gets the server step.
    expected = session.NO_ANSWER_STEP if action is OperatorAction.RETRY else None
    assert refused.value.remediation == expected


@pytest.mark.parametrize(("failure", "spent"), [("timeout", 30.0), ("unknown", 10.0)])
def test_creation_and_its_search_share_one_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, spent: float
) -> None:
    """An unconfirmed creation and the search for its run finish within one ``timeout_seconds``.

    A creation that used the whole budget leaves the intent for the next call or ``sync-tracking``
    without a search; one that failed early searches only for the time left.
    """
    clock = ManualClock()
    clock.now = 1000.0
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=clock.monotonic, time=time.time))
    experiment = native_experiment(tmp_path)
    assert experiment.mlflow is not None
    experiment = experiment.model_copy(
        update={"mlflow": experiment.mlflow.model_copy(update={"timeout_seconds": 30})}
    )
    bind, path = mlflow_binder(tmp_path, "attempt", experiment=experiment)
    sent: list[tuple[str, float]] = []

    def request_operation(request: TrackingAction, *, deadline: float, **_: object) -> JsonObject:
        sent.append((request["action"], deadline))
        if request["action"] == "create":
            clock.now += spent
            if failure == "timeout":
                raise TimeoutError("MLflow operation exceeded its deadline.")
            raise OperationOutcomeUnknownError("response lost")
        assert request["action"] == "find" and request["timeout_at"] == deadline
        clock.now = deadline
        return {"found": False}

    monkeypatch.setattr(session, "request_operation", request_operation)
    with pytest.raises(RuntimeError, match="is unresolved"):
        bind()
    assert clock.now == 1030.0
    expected = [("create", 1030.0)] + ([("find", 1030.0)] if failure == "unknown" else [])
    assert sent == expected
    assert path.with_name(f"{path.stem}.pending.json").exists()


@pytest.mark.parametrize("slot", ["attempt", "generation"])
def test_expired_creation_with_no_run_is_retired_and_created_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    """A bind over an expired intent whose run never appeared retires it and creates one run."""
    experiment = native_experiment(tmp_path)
    assert experiment.mlflow is not None
    bind, path = mlflow_binder(tmp_path, slot, experiment=experiment)
    pending = path.with_name(f"{path.stem}.pending.json")
    session.write_record(
        pending, {"schema_version": 1, "identity": attempt_identity(), "run_name": "r"}
    )
    expired = time.time() - experiment.mlflow.timeout_seconds - 1
    os.utime(pending, (expired, expired))
    binding = mlflow_binding()
    sent: list[str] = []
    polls_until: list[float] = []

    def request_operation(request: TrackingAction, **_: object) -> JsonObject:
        sent.append(request["action"])
        if request["action"] == "find":
            polls_until.append(request["timeout_at"])
            return {"found": False}
        return binding

    monkeypatch.setattr(session, "request_operation", request_operation)
    assert bind() == binding
    assert sent == ["find", "create"]
    # The search for an expired request does not poll, so the create keeps the whole budget.
    assert polls_until[0] <= time.monotonic()
    assert session.read_record(path) == binding
    assert not pending.exists()
    assert bind() == binding
    assert sent == ["find", "create"]
