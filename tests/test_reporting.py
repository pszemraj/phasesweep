"""Trainer-side objective reporting contract."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import pytest
from click.testing import CliRunner

from phasesweep import report_objective
from phasesweep.cli import cli
from phasesweep.evidence.evaluation import ExtractorError, run_extractor
from phasesweep.evidence.models import JsonEnvelopeExtractor
from phasesweep.runtime.json import JsonObject
from tests.conftest import invoke_cli, make_trial_context


@pytest.fixture
def reporting_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install the trial identity and configured destination injected at launch."""
    destination = tmp_path / "reports" / "objective.json"
    monkeypatch.setenv("PHASESWEEP_OBJECTIVE_PATH", str(destination))
    monkeypatch.setenv("PHASESWEEP_GENERATION_ID", "generation-test")
    monkeypatch.setenv("PHASESWEEP_ATTEMPT_ID", "attempt-test")
    monkeypatch.setenv("PHASESWEEP_OVERRIDES_SHA256", "a" * 64)
    return destination


def test_report_objective_creates_nested_parent_and_replaces_extractable_envelope(
    reporting_environment: Path,
    tmp_path: Path,
) -> None:
    """The helper owns nested publication setup and atomic replacement."""
    assert not reporting_environment.parent.exists()

    written = report_objective(
        0.125,
        name="eval_loss",
        split="validation",
        policy="best_checkpoint",
        checkpoint="checkpoint-40",
        step=40,
        extra={"param_bytes": 1024},
    )
    assert written.is_file()
    written.write_text("previous incomplete result")

    written = report_objective(
        0.125,
        name="eval_loss",
        split="validation",
        policy="best_checkpoint",
        checkpoint="checkpoint-40",
        step=40,
        extra={"param_bytes": 1024},
    )

    assert written == reporting_environment
    payload = json.loads(written.read_text())
    assert payload == {
        "attempt_id": "attempt-test",
        "evaluation": {
            "checkpoint": "checkpoint-40",
            "policy": "best_checkpoint",
            "step": 40,
        },
        "generation_id": "generation-test",
        "objective": {
            "name": "eval_loss",
            "split": "validation",
            "value": 0.125,
        },
        "overrides_sha256": "a" * 64,
        "param_bytes": 1024,
        "schema_version": 1,
        "status": "complete",
    }
    assert not list(reporting_environment.parent.glob(".*.tmp"))

    extractor = JsonEnvelopeExtractor(
        type="json_envelope",
        path="reports/objective.json",
        objective_name="eval_loss",
        split="validation",
        policy="best_checkpoint",
        checkpoint="checkpoint-40",
        expected_step=40,
    )
    context = make_trial_context(tmp_path)
    assert run_extractor(context, extractor) == pytest.approx(0.125)


def test_report_objective_progress_is_what_a_declared_evaluation_axis_reads(
    reporting_environment: Path,
    tmp_path: Path,
) -> None:
    """A fixed-token sweep compares tokens; the default axis stays the step."""
    report_objective(
        0.5,
        name="loss",
        split="validation",
        policy="final_checkpoint",
        checkpoint="checkpoint-40",
        step=40,
        progress={"tokens": 2_000_000},
    )
    assert json.loads(reporting_environment.read_text())["evaluation"]["progress"] == {
        "tokens": 2_000_000
    }

    extractor = JsonEnvelopeExtractor(
        type="json_envelope",
        path="reports/objective.json",
        objective_name="loss",
        split="validation",
        policy="final_checkpoint",
    )

    context = make_trial_context(tmp_path)
    for axis, value in ((None, 40), ("step", 40), ("tokens", 2_000_000)):
        cfg = extractor if axis is None else extractor.model_copy(update={"evaluation_axis": axis})
        provenance: JsonObject = {}
        run_extractor(context, cfg, provenance=provenance)
        source = provenance["source"]
        assert isinstance(source, dict)
        assert source["sha256"] == hashlib.sha256(reporting_environment.read_bytes()).hexdigest()
        assert source["evaluation"] == {
            "objective_name": "loss",
            "split": "validation",
            "policy": "final_checkpoint",
            "checkpoint": "checkpoint-40",
            "step": 40,
            "progress": {"axis": axis or "step", "value": value},
        }

    missing_axis = extractor.model_copy(update={"evaluation_axis": "samples"})
    with pytest.raises(ExtractorError, match="no finite non-negative 'samples' position"):
        run_extractor(context, missing_axis)


@pytest.mark.parametrize(
    "value", [True, float("nan"), float("inf"), 10**400, "0.5", Decimal("0.5")]
)
def test_report_objective_rejects_non_json_or_nonfinite_values(
    reporting_environment: Path,
    value: float,
) -> None:
    """The API declares float; untyped trainer code can still pass a string or Decimal, so it checks."""
    with pytest.raises(ValueError, match="value must be"):
        report_objective(
            value,
            name="loss",
            split="validation",
            policy="final_checkpoint",
            checkpoint="final.pt",
            step=1,
        )

    assert not reporting_environment.exists()


def test_report_objective_names_the_conversion_for_a_zero_dimensional_value(
    reporting_environment: Path,
) -> None:
    """A 0-D tensor or array is not a number; the refusal says how to make it one."""

    class ZeroDimensional:
        def item(self) -> float:
            return 0.5

    value: float = ZeroDimensional()  # the shape of a tensor an untyped trainer hands over
    with pytest.raises(ValueError, match=r"convert a 0-D tensor or array with \.item\(\) or float"):
        report_objective(
            value,
            name="loss",
            split="validation",
            policy="final_checkpoint",
            checkpoint="final.pt",
            step=1,
        )


_CLI_OBJECTIVE = [
    "report-objective",
    "0.25",
    "--name",
    "accuracy",
    "--split",
    "validation",
    "--policy",
    "final_checkpoint",
    "--checkpoint",
    "final.pt",
    "--step",
    "80",
]


def test_report_objective_cli_uses_the_same_envelope_writer(
    reporting_environment: Path,
) -> None:
    result = invoke_cli(
        [*_CLI_OBJECTIVE, "--progress", "tokens=2048000", "--progress", "epochs=1.5"]
    )
    assert str(reporting_environment) in result.output
    payload = json.loads(reporting_environment.read_text())
    assert payload["objective"] == {
        "name": "accuracy",
        "split": "validation",
        "value": 0.25,
    }
    assert payload["evaluation"] == {
        "checkpoint": "final.pt",
        "policy": "final_checkpoint",
        "step": 80,
        "progress": {"tokens": 2_048_000, "epochs": 1.5},
    }
    assert type(payload["evaluation"]["progress"]["tokens"]) is int


@pytest.mark.parametrize(("text", "value"), [("-1.25", -1.25), ("-1e-3", -0.001), ("-0", -0.0)])
def test_report_objective_cli_reads_a_negative_value(
    reporting_environment: Path, text: str, value: float
) -> None:
    """A maximized log-likelihood or reward is negative, and the command reads it as VALUE."""
    invoke_cli(["report-objective", text, *_CLI_OBJECTIVE[2:]])

    reported = json.loads(reporting_environment.read_text())["objective"]["value"]
    assert (reported, math.copysign(1.0, reported)) == (value, math.copysign(1.0, value))


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        (["report-objective", "-inf", *_CLI_OBJECTIVE[2:]], "finite"),
        ([*_CLI_OBJECTIVE[:-1], "-1"], "--step"),
        ([*_CLI_OBJECTIVE, "--progres", "tokens=1"], "--progres"),
    ],
)
def test_report_objective_cli_still_refuses_what_is_not_a_value(
    reporting_environment: Path, arguments: list[str], named: str
) -> None:
    """A non-finite value, a negative ``--step`` and a misspelled option stay usage errors that name them."""
    runner = CliRunner()
    result = runner.invoke(cli, arguments)

    assert result.exit_code == 2, result.output
    assert named in result.output
    assert not reporting_environment.exists()
