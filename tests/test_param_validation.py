"""Search-space and override validation: param-type bounds, categorical scalar-only, dotted-prefix collisions, override-key shell safety, sampler/search-space compatibility, and trial-command template placeholder enforcement."""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import optuna
import pytest
import yaml
from optuna.exceptions import ExperimentalWarning
from pydantic import ValidationError

from phasesweep import load_experiment
from phasesweep.config.common import _find_prefix_collisions
from phasesweep.config.models import Constraint, Phase
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Repeats,
    Sampler,
    grid_search_space,
    sampler_search_space,
)
from phasesweep.engine.optuna import _build_sampler, _suggest
from phasesweep.evidence.models import JsonExtractor
from tests.conftest import make_experiment


@pytest.mark.parametrize(("n_jobs", "constant_liar"), [(4, True), (1, False)])
def test_tpe_sampler_constant_liar_policy(n_jobs: int, constant_liar: bool) -> None:
    """TPE enables constant_liar only for parallel optimization."""
    cfg = Sampler(type="tpe", seed=0)
    space = {"x": CategoricalParam(type="categorical", choices=[1, 2, 3])}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sampler = _build_sampler(cfg, space, n_jobs=n_jobs)
    assert isinstance(sampler, optuna.samplers.TPESampler)
    assert sampler._constant_liar is constant_liar
    assert not [warning for warning in caught if issubclass(warning.category, ExperimentalWarning)]


def test_param_constructors_reject_invalid_scalar_settings() -> None:
    cases = [
        (
            "float_low_gt_high",
            FloatParam,
            {"type": "float", "low": 1.0, "high": 0.0},
            "low.*exceeds high",
        ),
        (
            "float_log_non_positive",
            FloatParam,
            {"type": "float", "low": 0.0, "high": 1.0, "log": True},
            "low > 0",
        ),
        (
            "int_step_zero",
            IntParam,
            {"type": "int", "low": 0, "high": 10, "step": 0},
            "greater than or equal to 1",
        ),
        (
            "int_log_step_not_one",
            IntParam,
            {"type": "int", "low": 1, "high": 100, "log": True, "step": 2},
            "log: true cannot be combined with step 2",
        ),
        (
            "categorical_non_scalar",
            CategoricalParam,
            {"type": "categorical", "choices": [[1, 2], [3, 4]]},
            "element 0 is a list; use null, a boolean",
        ),
        (
            "categorical_nan_float",
            CategoricalParam,
            {"type": "categorical", "choices": [1.0, float("nan")]},
            "element 1 is nan; use a finite float",
        ),
    ]

    for _case, model, kwargs, match in cases:
        with pytest.raises(ValidationError, match=match):
            model(**kwargs)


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


def test_int_param_accepts_exact_boundaries_and_large_categorical_choices() -> None:
    """The exact numeric boundary and categorical 64-bit values remain available."""
    assert IntParam(type="int", low=-(2**53), high=2**53).model_dump() == {
        "type": "int",
        "low": -(2**53),
        "high": 2**53,
        "log": False,
        "step": 1,
    }
    choices = [2**63 - 2, 2**63 - 1]
    assert CategoricalParam(type="categorical", choices=choices).choices == choices


def test_sampler_rejects_negative_n_startup_trials():
    with pytest.raises(ValidationError):
        Sampler(type="tpe", n_startup_trials=-1)


@pytest.mark.parametrize("sampler_type", ["random", "grid", "cmaes"])
def test_sampler_rejects_non_default_n_startup_trials_off_tpe(sampler_type: str) -> None:
    """A non-default n_startup_trials on a sampler that ignores it is refused.

    Only TPE reads n_startup_trials, yet it is part of the semantic phase
    fingerprint, so a value that changes nothing would still split studies.
    """
    with pytest.raises(ValidationError, match="n_startup_trials"):
        Sampler(type=sampler_type, n_startup_trials=999)


def test_validate_rejects_incompatible_phase_settings() -> None:
    """Validation rejects incompatible sampler and parameter declarations."""
    with pytest.raises(
        ValidationError, match="cmaes cannot sample the categorical search_space keys"
    ):
        make_experiment(
            n_trials=1,
            sampler=Sampler(type="cmaes"),
            search_space={"model": CategoricalParam(type="categorical", choices=["a", "b"])},
        )


def test_validate_rejects_invalid_grid_configs() -> None:
    """Grid sampler configs must be exactly enumerable and complete by default."""
    cases = [
        (
            "log_float",
            {"lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True}},
            1,
            "search_space.lr: the grid sampler cannot enumerate log: true",
        ),
        (
            "log_int",
            {"n": {"type": "int", "low": 1, "high": 1024, "log": True}},
            1,
            "search_space.n: the grid sampler cannot enumerate log: true",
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
            "rounding the grid points to 12 decimal places breaks",
        ),
        (
            "rounded_above_high",
            {"eps": {"type": "float", "low": 6.0e-13, "high": 1.6e-12, "step": 1.0e-12}},
            2,
            "rounding the grid points to 12 decimal places breaks",
        ),
        (
            "collapsed_rounding",
            {"x": {"type": "float", "low": 0.0, "high": 1.0e-12, "step": 1.0e-13}},
            11,
            "rounding the grid points to 12 decimal places breaks",
        ),
        (
            "partial_matrix",
            {"x": {"type": "categorical", "choices": [1, 2, 3]}},
            2,
            "n_trials=2 is below the grid size 3",
        ),
        (
            "over_budget",
            {"x": {"type": "categorical", "choices": [1, 2]}},
            3,
            r"n_trials=3 exceeds the grid size 2\. Set phases\[p\]\.n_trials to at most 2\.",
        ),
    ]

    for _case, search_space, n_trials, match in cases:
        with pytest.raises(ValidationError, match=match):
            make_experiment(
                n_trials=n_trials, sampler=Sampler(type="grid"), search_space=search_space
            )


def test_schema_rejects_non_finite_bounds() -> None:
    """NaN/inf bounds silently corrupt comparisons and must fail at config-load."""
    cases = [
        (
            "constraint_nan_max",
            lambda: Constraint(
                name="size",
                extractor=JsonExtractor(type="json", path="r.json", key="size"),
                max=float("nan"),
            ),
        ),
        (
            "constraint_inf_min",
            lambda: Constraint(
                name="size",
                extractor=JsonExtractor(type="json", path="r.json", key="size"),
                min=float("inf"),
            ),
        ),
        ("float_nan_low", lambda: FloatParam(type="float", low=float("nan"), high=1.0)),
        ("float_inf_high", lambda: FloatParam(type="float", low=0.0, high=float("inf"))),
        ("float_nan_step", lambda: FloatParam(type="float", low=0.0, high=1.0, step=float("nan"))),
    ]

    for _case, build in cases:
        with pytest.raises(ValidationError, match="Input should be a finite number"):
            build()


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
    with pytest.raises(ValidationError, match="combinations, above the limit of 4,096"):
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


def test_grid_accepts_maximum_cardinality() -> None:
    """The configured grid ceiling itself remains a valid full matrix."""
    experiment = make_experiment(
        phases=[
            Phase(
                name="p",
                n_trials=4_096,
                sampler=Sampler(type="grid"),
                search_space={
                    "left": CategoricalParam(type="categorical", choices=list(range(64))),
                    "right": CategoricalParam(type="categorical", choices=list(range(64))),
                },
            )
        ]
    )
    assert grid_search_space(experiment.phases[0].search_space, phase_name="p") == {
        "left": list(range(64)),
        "right": list(range(64)),
    }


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
    "param",
    [
        IntParam(type="int", low=0, high=6, step=2),
        IntParam(type="int", low=-5, high=1, step=2),
        IntParam(type="int", low=3, high=3, step=7),
        FloatParam(type="float", low=0, high=1, step=0.1),
        FloatParam(type="float", low=-0.3, high=0.3, step=0.2),
        FloatParam(type="float", low=0.1, high=0.7, step=0.3),
        FloatParam(type="float", low=-0.2, high=-0.2, step=0.3),
        FloatParam(type="float", low=0, high=1e-12, step=1e-13),
        FloatParam(type="float", low=-0.7, high=1.13),
    ],
)
def test_non_grid_distributions_retain_configured_endpoints(param) -> None:
    experiment = make_experiment(
        phases=[
            Phase(
                name="p",
                n_trials=1,
                sampler=Sampler(type="random", seed=0),
                search_space={"x": param},
            )
        ]
    )
    retained = experiment.phases[0].search_space["x"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        distribution = (
            optuna.distributions.IntDistribution(retained.low, retained.high, step=retained.step)
            if isinstance(retained, IntParam)
            else optuna.distributions.FloatDistribution(
                retained.low, retained.high, step=retained.step
            )
        )
    assert distribution.high == param.high
    assert retained.model_dump() == param.model_dump()
    assert not caught


@pytest.mark.parametrize("sampler_type", ["tpe", "random", "cmaes"])
def test_validate_rejects_partial_grid_switch_on_a_non_grid_sampler(sampler_type: str) -> None:
    """``allow_partial_grid`` is read only for grid, so another sampler would silently ignore it."""
    with pytest.raises(
        ValidationError,
        match=rf"allow_partial_grid: true applies only to sampler\.type grid, not {sampler_type}",
    ):
        make_experiment(
            n_trials=2,
            sampler=Sampler(type=sampler_type),
            allow_partial_grid=True,
        )


def test_categorical_config_error_uses_only_the_selected_union_branch() -> None:
    with pytest.raises(ValidationError) as exc_info:
        make_experiment(
            n_trials=2,
            sampler=Sampler(type="grid"),
            search_space={"x": {"type": "categorical", "choices": [1, 1.0]}},
        )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"][-2:] == ("categorical", "choices")
    assert "are equal under Python equality" in errors[0]["msg"]


def test_find_prefix_collisions() -> None:
    """The detector must flag a parent/child pair on the *same* dotted path
    (e.g. ``model`` set as scalar AND ``model.depth`` set as nested), and must
    not flag siblings sharing a parent or fully unrelated keys."""
    cases = [
        ("direct_prefix", {"model", "model.depth"}, [("model", "model.depth")]),
        ("deep_prefix", {"a.b.c", "a.b.c.d"}, [("a.b.c", "a.b.c.d")]),
        ("similar_segment_names", {"model.depth", "model.depths"}, []),
        ("siblings", {"a.x", "a.y"}, []),
        ("disjoint", {"foo", "bar", "baz"}, []),
    ]

    for case, keys, expected in cases:
        assert _find_prefix_collisions(keys) == expected, case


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


def test_trial_command_accepts_supported_templates() -> None:
    """Bare supported placeholders render successfully."""
    cases = [
        (
            "escaped_formatted_placeholders",
            lambda: make_experiment(
                trial_command="echo '{{phase!r}}' '{{trial_id:05d}}' {overrides}"
            ),
        ),
        (
            "normal_template",
            lambda: make_experiment(trial_command="echo {trial_dir} {overrides}", n_trials=1),
        ),
        (
            "normal_template_with_output",
            lambda: make_experiment(
                trial_command="python train.py --out {trial_dir}/result.json {overrides}",
                n_trials=1,
            ),
        ),
    ]

    for _case, build in cases:
        build()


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


def test_search_space_accepts_well_formed_keys() -> None:
    """Sanity: legitimate dotted keys must not trigger the validator.
    Without these passing, the validator would be unusably strict.
    """
    good_keys = [
        "lr",
        "model.depth",
        "trainer.run.dir",
        "data.train_path",
        "optim.weight_decay",
        "x_y_z",
        "kebab-case",
        "model.weight-decay",  # mixed dash and dot
        "_underscored",
        "trailing_underscore_",
        "X1",
        "a.b.c.d",  # deeply nested
    ]

    for good_key in good_keys:
        phase = Phase(
            name="p",
            n_trials=1,
            search_space={good_key: FloatParam(type="float", low=0.0, high=1.0)},
        )
        assert good_key in phase.search_space


def test_cmaes_phase_rejected_at_config_load_when_package_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CMA-ES availability is part of config validation, not mid-run sampler build.

    ``cmaes`` is a declared hard dependency, but a declared dependency is not
    an enforced one. If the preflight is dropped, a broken environment passes
    ``phasesweep validate`` and fails inside ``_build_sampler`` instead —
    after the generation is claimed and earlier phases have burned GPU time.
    """
    # A None entry makes `import cmaes` raise ImportError without touching
    # any other import, and monkeypatch restores the real module after.
    monkeypatch.setitem(sys.modules, "cmaes", None)

    with pytest.raises(ValidationError, match=r"cmaes.*not installed") as excinfo:
        make_experiment(
            sampler=Sampler(type="cmaes", seed=0),
            search_space={"x": IntParam(type="int", low=0, high=10)},
        )

    assert "pip install cmaes" in str(excinfo.value)


@pytest.mark.parametrize(
    ("override_format", "template"),
    [
        ("yaml_file", "python train.py --config {config_path}"),
        ("argparse", "python train.py {overrides}"),
        ("hydra", "python train.py {overrides}"),
        ("json_file", "python train.py {overrides_path}"),
    ],
)
def test_extreme_float_bounds_load_under_every_override_format(
    override_format: str, template: str
) -> None:
    """A legal near-float64-max FloatParam loads under every override format.

    Config load renders the trial command with a placeholder value for each
    parameter, and every format refuses a non-finite value, so the
    placeholder for ``low=1e308, high=1.1e308`` must stay finite.
    """
    exp = make_experiment(
        trial_command=template,
        override_format=override_format,
        search_space={"lr": FloatParam(type="float", low=1e308, high=1.1e308)},
        n_trials=1,
    )
    assert exp.override_format == override_format


def test_grid_repeat_axis_visits_each_configuration_once_per_value() -> None:
    """A grid visits each configuration's repeat values consecutively and every cell once."""
    phase = Phase(
        name="p",
        n_trials=6,
        sampler=Sampler(type="grid", seed=3),
        search_space={"x": CategoricalParam(type="categorical", choices=["a", "b"])},
        repeats=Repeats(key="seed", values=[0, 1, 2]),
    )
    space = sampler_search_space(phase.search_space, phase.repeats)
    assert list(space) == ["x", "seed"]
    study = optuna.create_study(
        sampler=_build_sampler(phase.sampler, phase.search_space, repeats=phase.repeats)
    )
    study.optimize(
        lambda trial: float(sum(hash(_suggest(trial, k, p)) % 7 for k, p in space.items())),
        n_trials=phase.n_trials,
    )
    cells = [(trial.params["x"], trial.params["seed"]) for trial in study.trials]
    assert sorted(cells) == [(x, seed) for x in ("a", "b") for seed in (0, 1, 2)]
    assert all(
        len({x for x, _ in cells[start : start + 3]}) == 1
        and [seed for _, seed in cells[start : start + 3]] == [0, 1, 2]
        for start in (0, 3)
    )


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
