"""The plan report of ``validate`` and ``run --dry-run``: the phases table at two widths, and a dry run over recorded trials."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.plan_report import PlanReport
from tests.conftest import (
    bounded_metric,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    study_name,
    write_constant_trainer,
)
from tests.experiments import phase_payload, write_experiment
from tests.plan_helpers import example_commands, logged_plan


@pytest.mark.parametrize("width", [50, 160])
def test_plan_keeps_extractor_patterns_verbatim(tmp_path: Path, width: int) -> None:
    """Validation and the dry run display whole patterns, including significant spaces."""
    metric_pattern = r"validation loss  (?P<value>[0-9.]+)"
    observation_pattern = r"held out loss  (?P<value>[0-9.]+)"
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        metric={"extractor": {"type": "log_regex", "pattern": metric_pattern}},
        observe=[
            {
                "name": "held_out",
                "extractor": {"type": "log_regex", "pattern": observation_pattern},
            }
        ],
        phases=[phase_payload(gpu_policy="none")],
    )

    for args in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        result = invoke_cli(args, env={"COLUMNS": str(width)})
        assert f'pattern "{metric_pattern}"' in result.output
        assert f'pattern "{observation_pattern}"' in result.output


def test_validate_and_the_dry_run_show_the_gpu_pool_s_messages_under_each_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phase's GPU warning and note print in the report on stdout, and nothing prints raw on stderr."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,-1")
    monkeypatch.setenv("COLUMNS", "200")
    config = write_experiment(
        tmp_path / "experiment.yaml",
        workdir=str(tmp_path / "runs"),
        phases=[phase_payload(name="a"), phase_payload(name="b")],
    )
    warning = (
        "warning: Ambient CUDA_VISIBLE_DEVICES='0,-1' cannot be resolved: "
        "CUDA_VISIBLE_DEVICES=-1 cannot be mixed with visible device tokens. "
        "Trials get CUDA_VISIBLE_DEVICES=''."
    )
    note = (
        "CUDA_VISIBLE_DEVICES exposes no devices; phase will pin CUDA_VISIBLE_DEVICES='' in "
        "trial environments without GPU host locks."
    )

    assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = [line.strip() for line in captured.out.splitlines()]
    rows = [i for i, line in enumerate(lines) if line.startswith(("a ", "b "))]
    assert len(rows) == 2
    for row, end in zip(rows, [*rows[1:], len(lines)], strict=True):
        assert lines[row + 1 : end].count(note) == 1
        assert lines[row + 1 : end].count(warning) == 1

    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.count(note) == 2
    assert captured.out.count(warning) == 2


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
    assert captured.err.startswith(
        "a          warning: n_jobs=2 but only 1 GPU device(s) configured (['0']). "
        "Excess trials will queue for a GPU.\n"
    )


def _section(lines: list[str], heading: str) -> list[str]:
    """Return a report's section: its heading line through the line before the next blank.

    :param list[str] lines: The report's lines.
    :param str heading: The heading line, such as ``  phases``.
    :return list[str]: The section's lines.
    """
    start = lines.index(heading)
    end = lines.index("", start)
    return lines[start:end]


def _chain(tmp_path: Path) -> Experiment:
    """Build two phases, a grid and a seeded TPE phase that inherits it, on persistent storage."""
    depth = Phase(
        name="depth",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
    )
    learning_rate = Phase(
        name="learning_rate",
        n_trials=12,
        gpu_policy="none",
        inherits=["depth"],
        sampler=Sampler(type="tpe", seed=0),
        search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
    )
    return make_experiment(persistent=tmp_path, phases=[depth, learning_rate])


def test_the_phases_table_sizes_its_columns_from_the_phases_and_packs_when_narrow(
    tmp_path: Path,
) -> None:
    """A table at a width that fits it, and each phase as a line of facts when it does not."""
    report = PlanReport(_chain(tmp_path), "validate")

    assert _section(report.render(100, color=False), "  phases") == [
        "  phases",
        "    phase          trials  sampler     at a time  gpu   inherits",
        "    depth               2  grid        1          none",
        "      searches n_layers: 4, 8",
        "      grid order: configurations are shuffled by seed 0 (sampler.seed unset), not listed choice",
        "      order.",
        "    learning_rate      12  tpe seed 0  1          none  depth",
        "      searches lr: float from 1e-05 to 0.01, log scale",
    ]
    assert _section(report.render(50, color=False), "  phases") == [
        "  phases",
        "    depth          2 trials  grid  1 at a time",
        "                   gpu none",
        "      searches n_layers: 4, 8",
        "      grid order: configurations are shuffled by",
        "      seed 0 (sampler.seed unset), not listed",
        "      choice order.",
        "    learning_rate  12 trials  tpe seed 0",
        "                   1 at a time  gpu none",
        "                   inherits depth",
        "      searches lr: float from 1e-05 to 0.01, log",
        "      scale",
    ]


@pytest.mark.parametrize(
    ("seed", "note"),
    [
        (
            None,
            "      grid order: configurations are shuffled by seed 0 (sampler.seed unset), "
            "not listed choice order.",
        ),
        (
            7,
            "      grid order: configurations are shuffled by sampler.seed, not listed choice order.",
        ),
    ],
)
def test_the_grid_order_note_names_the_seed_that_shuffles_the_grid(
    tmp_path: Path, seed: int | None, note: str
) -> None:
    """A grid phase without ``sampler.seed`` is said to shuffle by seed 0, the order it runs in."""
    phase = Phase(
        name="depth",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=seed),
        search_space={"n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
    )
    report = PlanReport(make_experiment(persistent=tmp_path, phases=[phase]), "validate")

    assert note in _section(report.render(120, color=False), "  phases")


@pytest.mark.parametrize(
    ("param", "text"),
    [
        (
            CategoricalParam(type="categorical", choices=["adamw", "sgd", True, None]),
            "adamw, sgd, True, None",
        ),
        (
            CategoricalParam(type="categorical", choices=[0.03, *(i / 1000 for i in range(1, 10))]),
            "10 values from 0.001 to 0.03",
        ),
        (
            CategoricalParam(type="categorical", choices=[f"v{i}" for i in range(9)]),
            "9 choices: v0, v1, v2, …",
        ),
        (
            FloatParam(type="float", low=0.0, high=0.5, step=0.1),
            "float from 0 to 0.5, 6 values in steps of 0.1",
        ),
        (FloatParam(type="float", low=0.0, high=0.5), "float from 0 to 0.5"),
        (IntParam(type="int", low=2, high=12), "int from 2 to 12, 11 values"),
        (IntParam(type="int", low=2, high=12, step=2), "int from 2 to 12, 6 values in steps of 2"),
    ],
    ids=["choices", "many-numbers", "many-strings", "float-step", "float", "int", "int-step"],
)
def test_the_plan_names_what_each_searched_key_ranges_over(
    tmp_path: Path, param: CategoricalParam | FloatParam | IntParam, text: str
) -> None:
    """validate and the dry run say what a phase searches: choices listed until the list grows long, a range by its bounds, scale and step, since the sampler picks the values."""
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"x": param},
    )
    report = PlanReport(make_experiment(persistent=tmp_path, phases=[phase]), "validate")

    assert f"      searches x: {text}" in report.render(100, color=False)


@pytest.mark.integration
def test_a_dry_run_over_recorded_trials_reports_each_phase_and_its_total(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A raised target launches the missing trial, and its child waits on the parent's winner."""
    trainer = write_constant_trainer(tmp_path)

    def chain(a_trials: int) -> Experiment:
        def phase(name: str, n_trials: int, *inherits: str) -> Phase:
            return Phase(
                name=name,
                n_trials=n_trials,
                gpu_policy="none",
                inherits=list(inherits),
                sampler=Sampler(type="random", seed=0),
                search_space={f"{name}_x": IntParam(type="int", low=0, high=10)},
            )

        phases = [phase("a", a_trials), phase("b", 2, "a")]
        return make_experiment(
            persistent=tmp_path, trainer=trainer, metric=bounded_metric(), phases=phases
        )

    done = chain(2)
    run_experiment(done.model_copy(update={"phases": done.phases[:1]}))
    raised = chain(3)
    caplog.set_level(logging.INFO)
    run_experiment(raised, dry_run=True)

    lines = logged_plan(caplog).render(80, color=False)
    commands = {name: command for name, _placeholders, command in example_commands(caplog)}
    assert lines[:3] == [
        "phasesweep run --dry-run  t",
        "",
        "Dry run: no trial launches and no summary is written.",
    ]
    assert _section(lines, "  plan") == [
        "  plan",
        "    a  would launch 1 trial (2 already finished)",
        f"       study: {study_name(raised, 'a')}",
        "    b  would launch 2 trials",
        "       study: t::b",
    ]
    assert _section(lines, "  example commands") == [
        "  example commands",
        "    a",
        f"      {commands['a']}",
        "    b  (placeholders until 'a' publishes a winner: a_x)",
        f"      {commands['b']}",
    ]
    assert lines[-1] == "  total  would launch 3 trials across 2 phases"
