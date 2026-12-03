"""Configuration warnings and their presentation before any trials run."""

from __future__ import annotations

import logging
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase, experiment_warnings
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    Repeats,
    Sampler,
    sampler_warnings,
    search_space_warnings,
)
from tests.conftest import invoke_cli, make_experiment, write_experiment_config
from tests.experiments import write_experiment

_STRING_CHOICES_WARNING = (
    "Phase 'wd_sweep': search_space 'lr' has categorical choices that load as strings, not "
    "numbers: '1e-4', '3e-4', '1e-3', '3e-3' (YAML 1.1 reads an exponent without a decimal "
    "point and sign as text). Write 1e-4 as 1.0e-4 or 0.0001, and the rest likewise."
)


@pytest.fixture(autouse=True)
def _wide_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give ``validate`` room to print each warning on one line.

    :param pytest.MonkeyPatch monkeypatch: Fixture restoring the terminal width.
    """
    monkeypatch.setenv("COLUMNS", "500")


def _write_choices_config(tmp_path: Path, choices: str) -> Path:
    """Write a grid config with literal categorical choices.

    :param Path tmp_path: Directory for the config.
    :param str choices: Raw YAML sequence written as the choices.
    :return Path: Written config.
    """
    path = tmp_path / "exp.yaml"
    path.write_text(
        textwrap.dedent(
            f"""\
            experiment: demo
            override_format: argparse
            trial_command: "echo x=1 {{overrides}}"
            metric:
              extractor: {{ type: log_regex, pattern: 'x=(?P<value>[0-9.eE+-]+)' }}
            phases:
              - name: wd_sweep
                n_trials: 4
                sampler: {{ type: grid }}
                search_space:
                  lr: {{ type: categorical, choices: {choices} }}
            """
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("exponent", ["999999999", "999999999999999999999"])
def test_extreme_exponent_warning_keeps_its_compact_spelling(
    tmp_path: Path, exponent: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Validation and dry runs warn without expanding enormous decimal alternatives."""
    path = _write_choices_config(tmp_path, f"[1e-{exponent}, adam, sgd, rmsprop]")
    result = invoke_cli(["validate", str(path)])
    spelling = f"Write 1e-{exponent} as 1.0e-{exponent},"
    assert spelling in result.output
    run_experiment(load_experiment(path), dry_run=True)
    assert any(spelling in record.getMessage() for record in caplog.records)


_ARGPARSE_BOOLEAN_WARNING = (
    "argparse renders booleans as --key=true/--key=false, which a store_true flag "
    "rejects: --load_best_model_at_end (trainer_config), "
    "--fp16 (phase 'p' fixed_overrides), --shuffle (phase 'p' search_space). "
    "Set them in trial_command."
)
_CREDENTIAL_WARNING = (
    "execution.inherit_env lists names that look like credentials: {names}. "
    "Each trial records their values in plain text in the study ledger; move them to "
    "execution.passthrough_env."
)
_REPEATS_BUDGET_WARNING = (
    "Phase 'lr': max_consecutive_failures={limit} <= 3 repeats.values, so one failing "
    "configuration can abort the phase by itself. Set max_consecutive_failures above 3."
)


@dataclass(frozen=True)
class WarningInput:
    """The CLI config, dry-run experiment and warning producer for one scenario."""

    path: Path
    experiment: Experiment
    warnings: Callable[[], list[str]]
    match: str = ""


def _boolean_input(override_format: str, trial_command: str, tmp_path: Path) -> WarningInput:
    """Place a boolean in each source an override format can render.

    :param str override_format: Trainer override format.
    :param str trial_command: Trainer command using that format's placeholder.
    :param Path tmp_path: Scratch config and run directory.
    :return WarningInput: The configured experiment and its producer.
    """
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        override_format=override_format,
        trial_command=trial_command,
        trainer_config={"load_best_model_at_end": True, "epochs": 3},
        phases=[
            Phase(
                name="p",
                n_trials=2,
                sampler=Sampler(type="grid"),
                fixed_overrides={"fp16": False},
                search_space={
                    "shuffle": CategoricalParam(type="categorical", choices=[True, False])
                },
            )
        ],
    )
    path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    return WarningInput(path, experiment, partial(experiment_warnings, experiment))


def _credential_input(inherit_env: str | list[str], tmp_path: Path) -> WarningInput:
    """Check inherited names independently of the default phase's TPE startup warning.

    :param str | list[str] inherit_env: Inheritance mode or explicitly inherited names.
    :param Path tmp_path: Scratch config and run directory.
    :return WarningInput: Experiment whose credential advisory is compared on each surface.
    """
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        execution=ExecutionContext(inherit_env=inherit_env, passthrough_env=["HF_PASSTHROUGH_KEY"]),
    )
    path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    return WarningInput(path, experiment, partial(experiment_warnings, experiment), "inherit_env")


def _repeat_input(limit: int, tmp_path: Path) -> WarningInput:
    """Configure three repeats per sampled configuration.

    :param int limit: Consecutive failures allowed before aborting the phase.
    :param Path tmp_path: Directory for the validation config.
    :return WarningInput: The repeat phase used by the producer, CLI and dry run.
    """
    phase = Phase(
        name="lr",
        n_trials=6,
        max_consecutive_failures=limit,
        sampler=Sampler(type="random", seed=0),
        search_space={"lr": FloatParam(type="float", low=0.1, high=1.0)},
        repeats=Repeats(key="seed", values=[0, 1, 2]),
    )
    path = write_experiment(
        tmp_path / "exp.yaml", phases=[phase.model_dump(mode="json", exclude_unset=True)]
    )
    return WarningInput(path, make_experiment(phases=[phase]), partial(sampler_warnings, phase))


def _choice_input(choices: str, tmp_path: Path) -> WarningInput:
    """Load the choices with their original YAML spelling.

    :param str choices: Literal YAML sequence of categorical values.
    :param Path tmp_path: Directory for the config.
    :return WarningInput: The raw file and its parsed phase.
    """
    path = _write_choices_config(tmp_path, choices)
    experiment = load_experiment(path)
    return WarningInput(path, experiment, partial(search_space_warnings, experiment.phases[0]))


_WARNING_CASES = [
    pytest.param(
        partial(_boolean_input, "argparse", "echo {overrides}"),
        [_ARGPARSE_BOOLEAN_WARNING],
        id="argparse",
    ),
    pytest.param(partial(_boolean_input, "hydra", "echo {overrides}"), [], id="hydra"),
    pytest.param(partial(_boolean_input, "yaml_file", "echo {config_path}"), [], id="yaml_file"),
    pytest.param(partial(_boolean_input, "json_file", "echo {overrides_path}"), [], id="json_file"),
    pytest.param(
        partial(
            _credential_input,
            ["HF_HOME", "HF_TOKEN", "api_key", "DB_Password", "AWS_SECRET_ACCESS_KEY"],
        ),
        [_CREDENTIAL_WARNING.format(names="AWS_SECRET_ACCESS_KEY, DB_Password, HF_TOKEN, api_key")],
        id="each-marker-in-any-case",
    ),
    pytest.param(
        partial(_credential_input, ["MY_CREDENTIALS"]),
        [_CREDENTIAL_WARNING.format(names="MY_CREDENTIALS")],
        id="credential",
    ),
    pytest.param(partial(_credential_input, ["HF_HOME", "PYTHONPATH"]), [], id="plain-names"),
    pytest.param(partial(_credential_input, "none"), [], id="none"),
    pytest.param(partial(_credential_input, "all"), [], id="all"),
    pytest.param(partial(_repeat_input, 3), [_REPEATS_BUDGET_WARNING.format(limit=3)], id="at"),
    pytest.param(partial(_repeat_input, 2), [_REPEATS_BUDGET_WARNING.format(limit=2)], id="below"),
    pytest.param(partial(_repeat_input, 4), [], id="above"),
    pytest.param(
        partial(_choice_input, "[1e-4, 3e-4, 1e-3, 3e-3]"),
        [_STRING_CHOICES_WARNING],
        id="numeric-strings",
    ),
    pytest.param(partial(_choice_input, "[1.0e-4, 3.0e-4, 0.001, 3.0e+3]"), [], id="floats"),
    pytest.param(
        partial(_choice_input, "[adam, sgd, nan, inf]"), [], id="words-and-nonfinite-names"
    ),
    pytest.param(partial(_choice_input, "[2, 3, 5, null]"), [], id="ints-and-null"),
]


@pytest.mark.parametrize(("build", "warnings"), _WARNING_CASES)
def test_config_warning_producer(
    tmp_path: Path, build: Callable[[Path], WarningInput], warnings: list[str]
) -> None:
    """The producer emits the exact advice that applies to the configured inputs."""
    assert build(tmp_path).warnings() == warnings


@pytest.mark.parametrize(("build", "warnings"), _WARNING_CASES)
@pytest.mark.parametrize("surface", ["validate", "dry-run"])
def test_preview_renders_config_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    build: Callable[[Path], WarningInput],
    warnings: list[str],
    surface: str,
) -> None:
    """Validate prints the applicable warning and dry-run logs it at WARNING level."""
    case = build(tmp_path)
    if surface == "validate":
        result = invoke_cli(["validate", str(case.path)])
        assert [
            line.strip()
            for line in result.output.splitlines()
            if "warning:" in line and case.match in line
        ] == [f"warning: {message}" for message in warnings]
    else:
        caplog.set_level(logging.INFO)
        run_experiment(case.experiment, dry_run=True)
        records = [
            r
            for r in caplog.records
            if r.getMessage().startswith("DRY RUN warning:") and case.match in r.getMessage()
        ]
        assert [(r.levelno, r.getMessage()) for r in records] == [
            (logging.WARNING, f"DRY RUN warning: {message}") for message in warnings
        ]
