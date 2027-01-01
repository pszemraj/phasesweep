"""Search-space and override validation: param-type bounds, categorical scalar-only, dotted-prefix collisions, override-key shell safety, sampler/search-space compatibility, and trial-command template placeholder enforcement."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from phasesweep import load_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Repeats, Sampler
from tests.conftest import make_experiment


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (Phase, {"name": "p", "n_trials": True}),
        (FloatParam, {"type": "float", "low": False, "high": 1.0}),
        (IntParam, {"type": "int", "low": 0, "high": True}),
    ],
)
def test_numeric_config_fields_reject_yaml_booleans(
    model: type, payload: dict[str, object]
) -> None:
    """Boolean YAML scalars must not become numeric sweep controls."""
    with pytest.raises(ValidationError, match="must be a number, not the boolean"):
        model.model_validate(payload)


@pytest.mark.parametrize(
    ("low", "high"),
    [(-(2**53) - 1, 0), (0, 2**53 + 1)],
)
def test_int_param_rejects_bounds_optuna_cannot_round_trip(low: int, high: int) -> None:
    """Numeric integer domains must survive Optuna's float representation."""
    with pytest.raises(ValidationError, match="9007199254740992"):
        IntParam(type="int", low=low, high=high)


def test_random_sampling_rejects_an_unrepresentable_step() -> None:
    """Random proposals and duplicate replacements must fit the Optuna distribution."""
    with pytest.raises(
        ValidationError, match=r"search_space.x: Optuna cannot represent step point 1"
    ):
        make_experiment(
            n_trials=3,
            sampler=Sampler(type="random", seed=7),
            search_space={"x": FloatParam(type="float", low=0.99999999, high=1.0, step=5e-9)},
        )


def test_validate_rejects_invalid_grid_configs() -> None:
    """Grid sampler configs must be exactly enumerable and complete by default."""
    cases = [
        (
            "log_float",
            {"lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True}},
            1,
            "search_space.lr: the grid sampler does not take log: true",
        ),
        (
            "log_int",
            {"n": {"type": "int", "low": 1, "high": 1024, "log": True}},
            1,
            "search_space.n: the grid sampler does not take log: true",
        ),
        (
            "float_no_step",
            {"x": {"type": "float", "low": 0.0, "high": 1.0}},
            1,
            "the grid sampler needs a step on a float",
        ),
        (
            "rounded_below_low",
            {"eps": {"type": "float", "low": 1.0e-13, "high": 1.1e-12, "step": 1.0e-12}},
            2,
            "grid points round to 12 decimal places, which breaks",
        ),
        (
            "rounded_above_high",
            {"eps": {"type": "float", "low": 6.0e-13, "high": 1.6e-12, "step": 1.0e-12}},
            2,
            "grid points round to 12 decimal places, which breaks",
        ),
        (
            "collapsed_rounding",
            {"x": {"type": "float", "low": 0.0, "high": 1.0e-12, "step": 1.0e-13}},
            11,
            "grid points round to 12 decimal places, which breaks",
        ),
        (
            "unrepresentable_endpoint",
            {"x": {"type": "float", "low": 0.99999999, "high": 1.0, "step": 5e-9}},
            3,
            "Optuna cannot represent step point 1.0",
        ),
        (
            "partial_matrix",
            {"x": {"type": "categorical", "choices": [1, 2, 3]}},
            2,
            "n_trials=2 is below the grid size 3",
        ),
    ]

    for _case, search_space, n_trials, match in cases:
        with pytest.raises(ValidationError, match=match):
            make_experiment(
                n_trials=n_trials, sampler=Sampler(type="grid"), search_space=search_space
            )


@pytest.mark.parametrize(
    "search_space",
    [
        pytest.param(
            {"x": IntParam(type="int", low=0, high=4_096)},
            id="int-range",
        ),
        pytest.param(
            {"x": FloatParam(type="float", low=0.0, high=4_096.0, step=1.0)},
            id="float-range",
        ),
        pytest.param(
            {
                "left": CategoricalParam(type="categorical", choices=list(range(65))),
                "right": CategoricalParam(type="categorical", choices=list(range(64))),
            },
            id="product-of-small-dimensions",
        ),
        pytest.param(
            {
                "wide": IntParam(type="int", low=0, high=4_096),
                "tiny": FloatParam(type="float", low=0.0, high=1.0e-12, step=1.0e-13),
            },
            id="cardinality-cap-precedes-float-collapse",
        ),
    ],
)
def test_grid_rejects_oversized_cardinality_before_materializing_values(
    search_space: dict[str, IntParam | FloatParam | CategoricalParam],
) -> None:
    """Grid validation bounds ranges and products before expanding values."""
    with pytest.raises(ValidationError, match="combinations; the limit is 4,096"):
        make_experiment(
            phases=[
                Phase(
                    name="p",
                    n_trials=1,
                    sampler=Sampler(type="grid"),
                    search_space=search_space,
                )
            ]
        )


@pytest.mark.parametrize(
    ("low", "high", "step"),
    [(0.1, 0.5, 0.1), (-0.7, 0.7, 0.1), (1e-5, 1e-3, 1e-5), (0.0, 100.0, 0.1)],
    ids=["dropout", "across-zero", "tiny-rate", "wide"],
)
def test_every_step_point_matches_the_float_drawn_there(
    low: float, high: float, step: float
) -> None:
    """A seeded random draw is ``low + i * step`` in float arithmetic, and it is the point a config spells."""
    param = FloatParam(type="float", low=low, high=high, step=step)
    points = [round(low + index * step, 12) for index in range(round((high - low) / step) + 1)]
    drawn = [min(low + index * step, high) for index in range(len(points))]
    assert drawn != points
    assert [param.sampled_point(value) for value in drawn] == points


@pytest.mark.parametrize("sampler", ["random", "tpe", "cmaes", "grid"])
@pytest.mark.parametrize(
    "param",
    [
        {"type": "int", "low": 0, "high": 5, "step": 2},
        {"type": "float", "low": 0, "high": 1, "step": 0.3},
        {"type": "float", "low": -0.4, "high": 0.5, "step": 0.2},
        {"type": "float", "low": 0, "high": 100.00000001, "step": 1.0},
    ],
)
def test_off_lattice_endpoints_are_rejected_for_every_sampler(sampler, param) -> None:
    """An upper bound off the step lattice is refused at construction, whatever the sampler.

    The IntParam/FloatParam validators reject it before any sampler or grid code runs,
    so a close float ratio can never silently omit the configured upper bound.
    """
    with pytest.raises(ValidationError, match="does not divide high - low"):
        make_experiment(
            phases=[
                {
                    "name": "p",
                    "n_trials": 1,
                    "sampler": {"type": sampler, "seed": 0},
                    "search_space": {"x": param},
                }
            ]
        )


@pytest.mark.parametrize(
    ("override_format", "inputs", "placeholder"),
    [
        pytest.param(
            "argparse",
            {"search_space": {"lr": FloatParam(type="float", low=1e-5, high=1e-3, log=True)}},
            "overrides",
            id="search-space",
        ),
        pytest.param(
            "argparse", {"fixed_overrides": {"lr": 1e-3}}, "overrides", id="fixed-overrides"
        ),
        pytest.param(
            "argparse",
            {"trainer_config": {"model": {"depth": 4}}},
            "overrides",
            id="argparse-config",
        ),
        pytest.param(
            "hydra", {"trainer_config": {"model": {"depth": 4}}}, "overrides", id="hydra-config"
        ),
        pytest.param(
            "json_file",
            {"trainer_config": {"model": {"depth": 4}}},
            "overrides_path",
            id="json-config",
        ),
        pytest.param(
            None,
            {
                "trainer_config": {"model": {"depth": 4}, "optimizer": {"lr": 1e-3}},
                "search_space": {"model.depth": {"type": "int", "low": 4, "high": 8}},
            },
            "config_path",
            id="yaml-default",
        ),
    ],
)
def test_trial_command_requires_live_override_placeholder(
    tmp_path: Path, override_format: str | None, inputs: dict[str, object], placeholder: str
) -> None:
    """An input the trainer needs must have its active placeholder in the command."""
    invalid = "python train.py --out {trial_dir}/result.json"
    valid = f"python train.py {{{placeholder}}}"
    match = rf"trial_command lacks \{{{placeholder}\}}"
    if override_format is not None:
        base = {"override_format": override_format, "n_trials": 1, "search_space": {}}
        if "trainer_config" in inputs:
            make_experiment(trial_command=invalid, **base)
            make_experiment(trial_command=valid, **(base | inputs))
        with pytest.raises(ValidationError, match=match):
            make_experiment(trial_command=invalid, **(base | inputs))
    else:
        path = tmp_path / "experiment.yaml"
        config = make_experiment(
            override_format="yaml_file", trial_command=valid, n_trials=1, **inputs
        ).model_dump(mode="json", exclude={"override_format"})
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        experiment = load_experiment(path)
        assert experiment.override_format == "yaml_file"
        assert experiment.trainer_config["model"]["depth"] == 4
        path.write_text(yaml.safe_dump({**config, "trial_command": invalid}), encoding="utf-8")
        with pytest.raises(ValidationError, match=match):
            load_experiment(path)


@pytest.mark.parametrize(
    ("template", "match"),
    [
        pytest.param(
            "echo {trail_dir} {overrides}", "unknown placeholder", id="unknown_placeholder"
        ),
        pytest.param("echo {trial_dir", "unbalanced braces", id="unbalanced_brace"),
        *(
            (
                f"echo {formatted} {{overrides}}",
                r"(?s)\A(?!.*unbalanced braces).*placeholders take no format spec or conversion.*"
                + ".*".join(map(re.escape, formatted.split())),
            )
            for formatted in (
                "{trial_id:05d}",
                "{phase!r}",
                "{trial_dir:{phase}}",
                "{trial_dir:>10}",
                "{trial_id:05d} {phase!r}",
            )
        ),
        pytest.param(
            "echo {trial_dir.foo} {overrides}",
            r"unknown placeholder\(s\) \{trial_dir\.foo\}",
            id="attribute_access",
        ),
        pytest.param(
            "echo {trial_dir[0]} {overrides}",
            r"unknown placeholder\(s\) \{trial_dir\[0\]\}",
            id="index_access",
        ),
        pytest.param(
            "echo {trial_dir:{phase.foo}} {overrides}",
            r"placeholders take no format spec or conversion.*\{trial_dir:\{phase\.foo\}\}",
            id="access_inside_nested_format_spec",
        ),
    ],
)
def test_trial_command_malformed_template_rejected(template: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_experiment(trial_command=template, n_trials=1)


def test_invalid_trainer_config_is_not_misreported_as_a_command_template_error() -> None:
    with pytest.raises(ValueError) as exc_info:
        make_experiment(
            trial_command="python train.py --config {config_path}",
            override_format="yaml_file",
            trainer_config={"optimizer": {"learning_rate": float("nan")}},
            n_trials=1,
        )

    message = str(exc_info.value)
    assert "trainer_config.optimizer.learning_rate must be finite" in message
    assert "unbalanced braces" not in message


def test_bad_fixed_override_for_a_file_format_names_its_phase_block() -> None:
    """A fixed override with no file form is refused at the phase that sets it."""
    with pytest.raises(ValueError, match=r"phases\[p\]\.fixed_overrides\.lr must be finite"):
        make_experiment(
            trial_command="python train.py --config {config_path}",
            override_format="json_file",
            fixed_overrides={"lr": float("inf")},
            n_trials=1,
        )


def test_override_keys_reject_malformed_and_shell_unsafe_values() -> None:
    """Override keys with empty or dot-edge segments, whitespace, shell-special characters, or path separators are rejected at config load."""
    malformed_keys = [
        "",  # empty string
        ".",  # single dot
        "..",  # only dots
        ".lr",  # leading dot
        "lr.",  # trailing dot
        "model..depth",  # consecutive dots
        " lr",  # leading whitespace
        "lr ",  # trailing whitespace
        "model depth",  # internal whitespace
        "lr\t",  # internal tab
        "model.\u200bdepth",  # zero-width space
    ]
    shell_unsafe_keys = [
        "lr$",  # shell-special
        "lr*",
        "lr?",
        "lr|x",
        "lr;x",
        "lr/x",  # path separator could escape namespacing
        "lr\\x",
    ]
    for target in ("search_space", "fixed_overrides"):
        for bad_key in malformed_keys + shell_unsafe_keys:
            match = f"{target} key {re.escape(repr(bad_key))} must be dotted segments"
            kwargs = {
                "name": "p",
                "n_trials": 1,
                "search_space": {"x": FloatParam(type="float", low=0.0, high=1.0)},
            }
            if target == "search_space":
                kwargs["search_space"] = {bad_key: FloatParam(type="float", low=0.0, high=1.0)}
            else:
                kwargs["fixed_overrides"] = {bad_key: 1}
            with pytest.raises(ValidationError, match=match):
                Phase.model_validate(kwargs)


def test_repeat_values_need_distinct_cli_wire_forms() -> None:
    phase = Phase(
        name="p",
        n_trials=2,
        sampler=Sampler(type="grid"),
        repeats=Repeats(key="seed", values=[1, "1"]),
    )
    with pytest.raises(
        ValidationError,
        match=r"phases\[p\]\.repeats\.values\[0\] and phases\[p\]\.repeats\.values\[1\] both "
        r"render as '1' under override_format argparse",
    ):
        make_experiment(phases=[phase])
    assert (
        make_experiment(
            phases=[phase],
            override_format="yaml_file",
            trial_command="train --config {config_path}",
        )
        .phases[0]
        .repeats
    )
