"""MLflow failures identify the configured target and missing evidence."""

from __future__ import annotations

import errno
import os
import time
from pathlib import Path

import pytest

from phasesweep.errors import operator_step
from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.remote_worker import WORKER_CACHE_STEP, WorkerPreparationError
from phasesweep.tracking import session
from phasesweep.tracking.records import TrackingAction
from tests.tracking_helpers import (
    attempt_identity,
    mlflow_binder,
    mlflow_binding,
    native_experiment,
)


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
        pending, {"schema_version": MLFLOW_RECORD_SCHEMA_VERSION, "identity": attempt_identity()}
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


@pytest.mark.parametrize("slot", ["attempt", "generation"])
def test_unsent_creation_removes_its_intent_and_can_create_after_reopening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    """A cache write failure leaves no possible remote creation for a later bind to reconcile."""
    from phasesweep.runtime import remote_worker

    experiment = native_experiment(tmp_path)
    bind, path = mlflow_binder(tmp_path, slot, experiment=experiment)
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))

    def full_disk(*_: object, **__: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as failure:
        failure.setattr(remote_worker, "private_atomic_write_text", full_disk)
        with pytest.raises(WorkerPreparationError) as caught:
            bind()
    assert not session.gave_no_answer(caught.value)
    assert str(cache / "phasesweep/mlflow/workers") in str(caught.value)
    assert "[Errno 28] No space left on device" in str(caught.value)
    assert operator_step(caught.value) == WORKER_CACHE_STEP
    assert not path.with_suffix(".pending.json").exists()
    assert not path.exists()

    sent: list[str] = []

    def request_operation(request: TrackingAction, **_: object) -> JsonObject:
        sent.append(request["action"])
        return mlflow_binding()

    monkeypatch.setattr(session, "request_operation", request_operation)
    reopened, same_path = mlflow_binder(tmp_path, slot, experiment=experiment)
    assert same_path == path
    assert reopened() == mlflow_binding()
    assert sent == ["create"]
