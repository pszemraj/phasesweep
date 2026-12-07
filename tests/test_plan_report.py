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
        "      grid order: configurations are shuffled by sampler.seed, not listed choice order.",
        "    learning_rate      12  tpe seed 0  1          none  depth",
    ]
    assert _section(report.render(50, color=False), "  phases") == [
        "  phases",
        "    depth          2 trials  grid  1 at a time",
        "                   gpu none",
        "      grid order: configurations are shuffled by",
        "      sampler.seed, not listed choice order.",
        "    learning_rate  12 trials  tpe seed 0",
        "                   1 at a time  gpu none",
        "                   inherits depth",
    ]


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
