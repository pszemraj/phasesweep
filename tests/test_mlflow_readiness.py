"""MLflow failures identify the configured target and missing evidence."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from phasesweep.formats import MLFLOW_RECORD_SCHEMA_VERSION
from phasesweep.runtime.json import JsonObject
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
