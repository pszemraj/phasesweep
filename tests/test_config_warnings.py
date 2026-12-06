"""Check configuration warnings on the launch-preview surfaces."""

from pathlib import Path

import pytest

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import experiment_warnings
from tests.conftest import invoke_cli
from tests.experiments import json_metric, phase_payload, write_experiment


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


def _warnings(tmp_path: Path, **fields: object) -> list[str]:
    """Load a config written with ``fields`` and return its experiment-wide warnings."""
    return experiment_warnings(load_experiment(write_experiment(tmp_path / "sweep.yaml", **fields)))


def test_argparse_warns_about_a_list_or_null_value(tmp_path: Path) -> None:
    """A list or null renders as ``--key=[a,b]`` or ``--key=None``, which argparse parsers do not read back."""
    (warning,) = _warnings(
        tmp_path,
        trainer_config={"milestones": [1, 2]},
        phases=[phase_payload(name="warm", fixed_overrides={"scheduler": None})],
    )

    assert "--milestones (trainer_config)" in warning
    assert "--scheduler (phase 'warm' fixed_overrides)" in warning
    assert "list or null" in warning


def test_a_numeric_looking_string_warns_outside_categorical_choices(tmp_path: Path) -> None:
    """YAML 1.1 reads ``1e-4`` as text; a trainer_config or fixed_overrides value warns as a choice does."""
    warnings = _warnings(
        tmp_path,
        trainer_config={"optimizer": {"lr": "1e-4"}},
        phases=[phase_payload(name="warm", fixed_overrides={"decay": "1e-2"})],
    )

    assert any("'optimizer.lr' in trainer_config is the string '1e-4'" in w for w in warnings)
    assert any(
        "'decay' in phase 'warm' fixed_overrides is the string '1e-2'" in w for w in warnings
    )


def test_a_placeholder_outside_trainer_config_warns_that_it_stays_literal(tmp_path: Path) -> None:
    """Only trainer_config expands ``{trial_dir}``; a fixed override or categorical choice keeps the braces."""
    warnings = _warnings(
        tmp_path,
        phases=[
            phase_payload(
                name="warm",
                fixed_overrides={"out": "{trial_dir}/out"},
                search_space={"tag": {"type": "categorical", "choices": ["{phase}-a", "b"]}},
            )
        ],
    )

    assert any("'out' in phase 'warm' fixed_overrides holds {trial_dir}" in w for w in warnings)
    assert any("'tag' in phase 'warm' search_space holds {phase}" in w for w in warnings)
    assert all("Put the value in trainer_config" in w for w in warnings)


def test_cmaes_warns_when_the_metric_has_bounds(tmp_path: Path) -> None:
    """CMA-ES ignores feasibility, so it can keep sampling toward a region that breaks the bounds."""
    (warning,) = _warnings(
        tmp_path,
        metric={**json_metric(), "max": 5.0},
        phases=[phase_payload(name="narrow", sampler={"type": "cmaes", "seed": 0})],
    )

    assert "Phase 'narrow'" in warning
    assert "metric.min/metric.max" in warning
    assert "tpe steers away from infeasible trials and cmaes does not" in warning
