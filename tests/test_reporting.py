"""Trainer-side objective reporting contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from phasesweep import report_objective
from phasesweep.cli import cli
from phasesweep.evidence.evaluation import ExtractorError, run_extractor
from phasesweep.evidence.models import JsonEnvelopeExtractor
from phasesweep.runtime.json import JsonObject, json_path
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


def _report(value: float) -> Path:
    """Report ``value`` at step 40 and two million tokens."""
    return report_objective(
        value,
        name="eval_loss",
        split="validation",
        policy="best_checkpoint",
        checkpoint="checkpoint-40",
        step=40,
        progress={"tokens": 2_000_000},
        extra={"param_bytes": 1024},
    )


def test_report_objective_creates_nested_parent_and_replaces_extractable_envelope(
    reporting_environment: Path,
) -> None:
    """The helper creates the destination's directory, replaces an earlier report, and writes the documented envelope."""
    _report(0.5)
    assert _report(0.125) == reporting_environment
    assert json.loads(reporting_environment.read_text()) == {
        "attempt_id": "attempt-test",
        "evaluation": {
            "checkpoint": "checkpoint-40",
            "policy": "best_checkpoint",
            "step": 40,
            "progress": {"tokens": 2_000_000},
        },
        "generation_id": "generation-test",
        "objective": {"name": "eval_loss", "split": "validation", "value": 0.125},
        "overrides_sha256": "a" * 64,
        "param_bytes": 1024,
        "schema_version": 1,
        "status": "complete",
    }
    assert list(reporting_environment.parent.iterdir()) == [reporting_environment]


def test_report_objective_progress_is_what_a_declared_evaluation_axis_reads(
    reporting_environment: Path, tmp_path: Path
) -> None:
    """A fixed-token sweep compares tokens, the default axis stays the step, and an axis the report lacks refuses the score."""
    _report(0.125)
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

    for axis, value in (("step", 40), ("tokens", 2_000_000)):
        cfg = extractor.model_copy(update={"evaluation_axis": axis})
        provenance: JsonObject = {}
        assert run_extractor(context, cfg, provenance=provenance) == 0.125
        progress = json_path(provenance, "source", "evaluation", "progress")
        assert progress == {"axis": axis, "value": value}
    with pytest.raises(ExtractorError, match="no finite non-negative 'samples' position"):
        run_extractor(context, extractor.model_copy(update={"evaluation_axis": "samples"}))


def test_report_objective_accepts_nonfinite_extra_metrics(
    reporting_environment: Path, tmp_path: Path
) -> None:
    """A trainer can report undefined extra metrics while retaining a finite objective."""
    assert (
        report_objective(
            0.125,
            name="eval_loss",
            split="validation",
            policy="best_checkpoint",
            checkpoint="checkpoint-40",
            step=40,
            extra={"metrics": {"pearson": float("nan"), "limits": [float("inf"), -float("inf")]}},
        )
        == reporting_environment
    )
    extractor = JsonEnvelopeExtractor(
        type="json_envelope",
        path="reports/objective.json",
        objective_name="eval_loss",
        split="validation",
        policy="best_checkpoint",
    )

    assert run_extractor(make_trial_context(tmp_path), extractor) == 0.125


class _ZeroDimensional:
    """The shape of a 0-D tensor or array an untyped trainer hands over."""

    def item(self) -> float:
        return 0.5


@pytest.mark.parametrize(
    "value", [True, float("nan"), "0.5", _ZeroDimensional()], ids=["bool", "nan", "str", "tensor"]
)
def test_report_objective_rejects_non_json_or_nonfinite_values(
    reporting_environment: Path, value: float
) -> None:
    """The API declares float; untyped trainer code can still pass something else, so it checks."""
    with pytest.raises(ValueError, match="value must be"):
        _report(value)

    assert not reporting_environment.exists()


_CLI_OBJECTIVE = ["--name", "accuracy", "--split", "validation", "--policy", "final_checkpoint"]
_CLI_OBJECTIVE += ["--checkpoint", "final.pt", "--step", "80"]


def test_report_objective_cli_uses_the_same_envelope_writer(reporting_environment: Path) -> None:
    """The command writes the same envelope, reads a negative number as the value, and keeps a whole progress count an integer."""
    progress = ["--progress", "tokens=2048000", "--progress", "epochs=1.5"]
    result = invoke_cli(["report-objective", "-1.25", *_CLI_OBJECTIVE, *progress])

    assert str(reporting_environment) in result.output
    payload = json.loads(reporting_environment.read_text())
    assert payload["objective"] == {"name": "accuracy", "split": "validation", "value": -1.25}
    assert payload["evaluation"]["step"] == 80
    assert repr(payload["evaluation"]["progress"]) == "{'epochs': 1.5, 'tokens': 2048000}"


def test_report_objective_cli_still_refuses_what_is_not_a_value(
    reporting_environment: Path,
) -> None:
    """Though a value may start with a dash, a misspelled option stays a usage error that names it."""
    arguments = ["report-objective", "0.25", *_CLI_OBJECTIVE, "--progres", "tokens=1"]
    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 2, result.output
    assert "--progres" in result.output
    assert not reporting_environment.exists()
