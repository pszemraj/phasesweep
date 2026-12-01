"""MLflow failures identify the configured target and missing evidence."""

from __future__ import annotations

import pytest

from phasesweep.evidence.mlflow import merge_histories, select_observation
from phasesweep.evidence.models import MlflowExtractor


def test_missing_mlflow_step_names_requested_and_available_steps() -> None:
    """A bad selected step reports enough of the observed history to correct it."""
    spec = MlflowExtractor(type="mlflow", metric_key="loss", select="step", step=5)
    history = [
        {"value": 1.0, "step": step, "timestamp": timestamp}
        for timestamp, step in enumerate([10, 2, 0, 2])
    ]
    with pytest.raises(ValueError) as missing:
        select_observation(history, spec)
    message = str(missing.value)
    assert "loss" in message
    assert "5" in message
    assert "[0, 2, 10]" in message


def test_merging_histories_refuses_a_record_without_an_integer_timestamp() -> None:
    """Even a record a newer attempt supersedes needs the step and timestamp the message names."""
    superseded = [{"value": 1.0, "step": 0, "timestamp": None}]
    newer = [{"value": 2.0, "step": 0, "timestamp": 1}]
    with pytest.raises(ValueError, match="nonnegative integer steps and timestamps"):
        merge_histories([superseded, newer])
    assert merge_histories([[{**superseded[0], "timestamp": 0}], newer]) == newer
