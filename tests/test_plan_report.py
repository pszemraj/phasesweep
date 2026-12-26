"""The plan report of ``validate`` and ``run --dry-run``: verbatim patterns, searched ranges and GPU warnings."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Sampler
from phasesweep.plan_report import PlanReport
from tests.conftest import invoke_cli, invoke_cli_boundary, make_experiment
from tests.experiments import phase_payload, write_experiment


def test_plan_keeps_extractor_patterns_verbatim(tmp_path: Path) -> None:
    """Validation and the dry run display whole patterns, including significant spaces, on a narrow terminal."""
    pattern = r"validation loss  (?P<value>[0-9.]+)"
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        metric={"extractor": {"type": "log_regex", "pattern": pattern}},
        phases=[phase_payload(gpu_policy="none")],
    )

    for args in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        assert f'pattern "{pattern}"' in invoke_cli(args, env={"COLUMNS": "50"}).output


def test_validate_and_the_dry_run_show_the_gpu_pool_s_messages_under_each_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phase's GPU warning prints in the report on stdout, once a phase, and nothing prints raw on stderr."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,-1")
    monkeypatch.setenv("COLUMNS", "200")
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        phases=[
            phase_payload(name="a"),
            phase_payload(name="b", search_space={"x": {"type": "int", "low": 20, "high": 30}}),
        ],
    )

    for args in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        assert invoke_cli_boundary(args, monkeypatch) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        assert captured.out.count("warning: Ambient CUDA_VISIBLE_DEVICES='0,-1'") == 2


def test_a_validate_refusal_prints_the_warnings_held_before_it_in_the_phase_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No report comes, so the warning of the phase checked first prints ahead of the refusal."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: ["0"])
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        phases=[
            phase_payload(name="a", n_jobs=2, gpu_ids=[0]),
            phase_payload(name="long_name", gpu_ids=[7]),
        ],
    )

    assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("a          warning: n_jobs=2 but only 1 GPU device(s)")


@pytest.mark.parametrize(
    ("param", "text"),
    [
        (
            CategoricalParam(type="categorical", choices=[0.03, *(i / 1000 for i in range(1, 10))]),
            "10 values from 0.001 to 0.03",
        ),
        (
            FloatParam(type="float", low=0.0, high=0.5, step=0.1),
            "float from 0 to 0.5, 6 values in steps of 0.1",
        ),
    ],
    ids=["many-numbers", "float-step"],
)
def test_the_plan_names_what_each_searched_key_ranges_over(
    tmp_path: Path, param: CategoricalParam | FloatParam, text: str
) -> None:
    """A long list of numbers is shown by its count and extremes, a stepped range by the number of values the step leaves."""
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"x": param},
    )
    report = PlanReport(make_experiment(persistent=tmp_path, phases=[phase]), "validate")

    assert f"      searches x: {text}" in report.render(100, color=False)
