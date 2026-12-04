"""Check configuration warnings on the launch-preview surfaces."""

from pathlib import Path

import pytest

from phasesweep import load_experiment, run_experiment
from tests.conftest import invoke_cli
from tests.experiments import phase_payload, write_experiment


def test_preview_renders_config_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Validation and dry run identify fixable risks in the trainer launch contract."""
    monkeypatch.setenv("COLUMNS", "200")
    path = write_experiment(
        tmp_path / "sweep.yaml",
        execution={"inherit_env": ["HF_TOKEN"]},
        trainer_config={"shuffle": True},
        phases=[
            phase_payload(
                n_trials=4,
                sampler={"type": "tpe", "seed": 0},
                search_space={"lr": {"type": "categorical", "choices": ["1e-4", "1e-3"]}},
            )
        ],
    )
    expected = (
        "move them to execution.passthrough_env",
        "a store_true flag",
        "samples every trial at random",
        "Write 1e-4 as 1.0e-4",
    )

    report = invoke_cli(["validate", str(path)])
    run_experiment(load_experiment(path), dry_run=True)

    for text in expected:
        assert text in " ".join(report.output.split())
        assert any(text in record.getMessage() for record in caplog.records)
