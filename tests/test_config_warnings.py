"""Check configuration warnings on the launch-preview surfaces."""

import logging
from datetime import date
from pathlib import Path

import pytest

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import experiment_warnings
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.run import plan_warnings
from tests.conftest import (
    REPO,
    after_banner,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    run_log_text,
    write_constant_trainer,
    write_experiment_config,
)
from tests.experiments import json_metric, phase_payload, write_experiment
from tests.plan_helpers import plan_text


def test_preview_renders_config_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Validation and dry run print the same warnings about what the trainer receives and what the sampler does."""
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
        "execution.inherit_env records the values of HF_TOKEN in plain text in the study ledger.",
        "argparse passes booleans as --key=true or --key=false: --shuffle (trainer_config).",
        "phases[p]: all 4 tpe trials are random, because n_startup_trials is 10.",
        "phases[p].search_space.lr holds strings: '1e-4', '1e-3'; YAML reads 1.0e-4 as a number.",
    )

    report = invoke_cli(["validate", str(path)])
    caplog.set_level(logging.INFO)
    run_experiment(load_experiment(path), dry_run=True)

    for text in expected:
        assert text in " ".join(report.output.split())
        assert text in " ".join(plan_text(caplog).split())


def _run_and_read_streams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sampler: Sampler,
) -> tuple[str, str]:
    """Run a real two-trial phase under ``sampler``; return its console and its ``run.log``."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
        sampler=sampler,
        search_space={"x": IntParam(type="int", low=0, high=10)},
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    return capsys.readouterr().err, run_log_text(experiment)


def test_a_real_run_prints_the_plan_warnings_before_its_first_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tpe phase whose budget fits in its startup trials warns once, after the banner and in ``run.log``."""
    console, run_log = _run_and_read_streams(
        tmp_path, monkeypatch, capsys, Sampler(type="tpe", seed=0)
    )

    first, *_ = after_banner(console).splitlines()
    warning = "phases[p]: all 2 tpe trials are random, because n_startup_trials is 10."
    assert f"warning: {warning}" in first
    assert console.count(warning) == 1
    assert run_log.count(warning) == 1


def test_a_real_run_without_plan_warnings_prints_no_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A config with no warnings adds nothing to the console or ``run.log`` when it runs."""
    console, run_log = _run_and_read_streams(
        tmp_path, monkeypatch, capsys, Sampler(type="random", seed=0)
    )

    first, *_ = after_banner(console).splitlines()
    assert "warning:" not in first
    assert "trials are random" not in console
    assert "trials are random" not in run_log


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

    assert warning == (
        "argparse passes a list as --key=[a,b] and null as --key=None: --milestones "
        "(trainer_config), --scheduler (phases[warm].fixed_overrides)."
    )


def test_a_numeric_looking_string_warns_outside_categorical_choices(tmp_path: Path) -> None:
    """YAML 1.1 reads ``1e-4`` as text; a trainer_config or fixed_overrides value warns as a choice does. A number a user had to quote to make a string, such as ``"2024"``, does not."""
    warnings = _warnings(
        tmp_path,
        trainer_config={"optimizer": {"lr": "1e-4"}, "year": "2024"},
        phases=[phase_payload(name="warm", fixed_overrides={"decay": "1e-2"})],
    )

    assert warnings == [
        "'optimizer.lr' in trainer_config holds the string '1e-4'; YAML reads 1.0e-4 as a number.",
        "'decay' in phases[warm].fixed_overrides holds the string '1e-2'; YAML reads 1.0e-2 as a "
        "number.",
    ]


def test_numeric_strings_in_repeat_values_warn_once_per_phase(tmp_path: Path) -> None:
    """Each repeat axis with numbers written as strings names its values in one warning."""
    path = write_experiment(
        tmp_path / "sweep.yaml",
        phases=[
            phase_payload(
                name=name,
                n_trials=2,
                sampler={"type": "grid"},
                search_space={},
                repeats={"key": "seed", "values": values},
            )
            for name, values in [
                ("first", ["1e3", "2e3"]),
                ("second", ["1e3", "2e3"]),
                ("ints", [0, 1]),
            ]
        ],
    )
    assert plan_warnings(load_experiment(path)) == [
        f"phases[{name}].repeats.values holds strings: '1e3', '2e3'; YAML reads 1.0e+3 as a number."
        for name in ("first", "second")
    ]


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

    expanded = "which is expanded only in trainer_config and trial_command."
    assert warnings == [
        f"'out' in phases[warm].fixed_overrides holds {{trial_dir}}, {expanded}",
        f"'tag' in phases[warm].search_space holds {{phase}}, {expanded}",
    ]


# Both warnings about a searched key and the value its inherited phases run at hold this.
_INHERITED_VALUE = "its inherited phases run at"


def _chained(child_space: dict[str, object], **parent: object) -> list[dict[str, object]]:
    """Build a root phase ``a`` and a phase ``b`` that inherits it and searches ``child_space``."""
    return [
        phase_payload(name="a", **parent),
        phase_payload(name="b", inherits=["a"], search_space=child_space),
    ]


@pytest.mark.parametrize(
    ("space", "parent", "baseline"),
    [
        (
            {"lr": {"type": "categorical", "choices": [0.001, 0.003]}},
            {"fixed_overrides": {"lr": 0.0003}},
            "0.0003",
        ),
        ({"lr": {"type": "float", "low": 0.001, "high": 0.01, "log": True}}, {}, "0.0002"),
    ],
    ids=["grid-vs-parent-fixed", "range-vs-trainer-config"],
)
def test_a_space_without_the_inherited_value_warns(
    tmp_path: Path, space: dict[str, object], parent: dict[str, object], baseline: str
) -> None:
    """A grid or range that excludes the value the inherited phases run at warns once per key."""
    (warning,) = _warnings(
        tmp_path, trainer_config={"lr": 0.0002}, phases=_chained(space, **parent)
    )

    assert warning == (
        f"phases[b].search_space.lr leaves out {baseline}, the value its inherited phases run at."
    )


@pytest.mark.parametrize(
    ("axis", "baseline"),
    [
        ({"type": "categorical", "choices": [0.3]}, 0.1 + 0.2),
        ({"type": "float", "low": 0.0, "high": 1e-12, "step": 1e-12}, 1e-14),
    ],
    ids=["explicit-choice", "tiny-rate"],
)
def test_roundoff_never_absorbs_an_explicit_choice_or_another_rate(
    tmp_path: Path, axis: dict[str, object], baseline: float
) -> None:
    """An explicit choice stays exact, and a rate far below any fixed tolerance stays apart from zero."""
    warnings = _warnings(tmp_path, trainer_config={"lr": baseline}, phases=_chained({"lr": axis}))
    assert any("lr leaves out" in warning for warning in warnings)


@pytest.mark.parametrize(
    ("space", "baseline", "drawn"),
    [
        ({"type": "categorical", "choices": [0.0, 0.1]}, 0, "0.0"),
        ({"type": "float", "low": 0.0, "high": 0.2, "step": 0.1}, 0, "0.0"),
        ({"type": "int", "low": 2, "high": 8, "step": 2}, 4.0, "4"),
    ],
    ids=["choice", "stepped-float", "int-range"],
)
def test_a_grid_that_draws_the_inherited_number_as_another_type_names_both_spellings(
    tmp_path: Path, space: dict[str, object], baseline: float, drawn: str
) -> None:
    """The phase retrains what its parent measured, since the trainer gets other text. The warning shows both spellings. A sampler that never takes stays silent over a range holding the number."""
    phases = _chained({"lr": space})
    phases[1] |= {"sampler": {"type": "grid"}, "n_trials": 2, "allow_partial_grid": True}

    (warning,) = _warnings(tmp_path, trainer_config={"lr": baseline}, phases=phases)

    assert warning == (
        f"phases[b].search_space.lr draws {drawn} where its inherited phases run at {baseline}, "
        "so that value trains again."
    )
    if space["type"] != "categorical":
        phases[1] |= {"sampler": {"type": "random", "seed": 0}, "allow_partial_grid": False}
        assert _warnings(tmp_path, trainer_config={"lr": baseline}, phases=phases) == []


@pytest.mark.parametrize(
    ("phases", "trainer_config"),
    [
        (
            [phase_payload(search_space={"lr": {"type": "float", "low": 0.1, "high": 1.0}})],
            {"lr": 0.0002},
        ),
        (_chained({"lr": {"type": "float", "low": 0.1, "high": 1.0}}), {}),
        (_chained({"lr": {"type": "int", "low": 0, "high": 8, "step": 2}}), {"lr": 4}),
        (
            _chained(
                {"lr": {"type": "categorical", "choices": [0.1, 0.3]}},
                fixed_overrides={"lr": 0.3},
            ),
            {"lr": 0.0002},
        ),
    ],
    ids=["root", "unknown", "contained", "ancestor-fixed-inside"],
)
def test_no_containment_warning_without_an_excluded_inherited_value(
    tmp_path: Path, phases: list[dict[str, object]], trainer_config: dict[str, object]
) -> None:
    """A root phase, a key with no configured value, and a space holding the inherited value stay silent."""
    assert _warnings(tmp_path, trainer_config=trainer_config, phases=phases) == []


@pytest.mark.parametrize("base", [3, date(2024, 1, 1)], ids=["number", "shadowed-date"])
def test_a_parents_repeat_values_do_not_get_replaced_by_the_trainer_base(
    tmp_path: Path, base: int | date
) -> None:
    """The parent's repeat values displaced the trainer base, so the base was never measured."""
    phases = _chained(
        {"fold": {"type": "categorical", "choices": [1, 2]}},
        n_trials=2,
        sampler={"type": "grid"},
        search_space={},
        repeats={"key": "fold", "values": [1, 2]},
    )
    assert (
        _warnings(
            tmp_path,
            override_format="yaml_file",
            trial_command="cat {config_path}",
            trainer_config={"fold": base},
            phases=phases,
        )
        == []
    )


@pytest.mark.parametrize("kind", ["yaml_file", "json_file"])
@pytest.mark.parametrize("nested", [False, True], ids=["literal", "nested"])
def test_a_file_baseline_follows_the_actual_nested_override_path(
    tmp_path: Path, kind: str, nested: bool
) -> None:
    """A literal dotted file key supplies no fallback for an override of a separate nested key."""
    trainer_config: dict[str, object] = {"optimizer.lr": 3}
    if nested:
        trainer_config["optimizer"] = {"lr": 5}
    placeholder = "{config_path}" if kind == "yaml_file" else "{overrides_path}"
    phases = _chained({"optimizer.lr": {"type": "categorical", "choices": [1, 2]}})
    baseline = [
        warning
        for warning in _warnings(
            tmp_path,
            override_format=kind,
            trial_command=f"cat {placeholder}",
            trainer_config=trainer_config,
            phases=phases,
        )
        if _INHERITED_VALUE in warning
    ]
    if nested:
        assert len(baseline) == 1
        assert "optimizer.lr leaves out 5" in baseline[0]
    else:
        assert baseline == []


def test_a_trainer_base_placeholder_is_not_an_inherited_search_value(tmp_path: Path) -> None:
    """The parent ran at its substituted dataset name and never at the literal placeholder."""
    phases = _chained({"dataset": {"type": "categorical", "choices": ["a", "b"]}})
    assert _warnings(tmp_path, trainer_config={"dataset": "{phase}"}, phases=phases) == []


_CELL_WARNING = "trains again what its parent measured"


def _cell_warnings(tmp_path: Path, **fields: object) -> list[str]:
    """Load a config written with ``fields`` and return its plan warnings about a cell at a trainer default."""
    path = write_experiment(tmp_path / "sweep.yaml", **fields)
    return [warning for warning in plan_warnings(load_experiment(path)) if _CELL_WARNING in warning]


@pytest.mark.parametrize(
    "space",
    [
        {"lr": {"type": "categorical", "choices": [0.1, 0.2, 0.3, 0.4, 0.5]}},
        {"lr": {"type": "float", "low": 0.1, "high": 0.5, "step": 0.1}},
    ],
    ids=["choices", "stepped-range"],
)
def test_a_grid_child_that_cannot_recognize_its_parents_cell_warns(
    tmp_path: Path, space: dict[str, object]
) -> None:
    """A grid child names a searched key no layer sets, whose cell at the trainer's default trains again."""
    phases = [
        phase_payload(name="a"),
        phase_payload(
            name="b", inherits=["a"], search_space=space, sampler={"type": "grid"}, n_trials=5
        ),
    ]

    (warning,) = _cell_warnings(tmp_path, phases=phases)

    assert warning == (
        "Phase 'b': search_space lr has no value in trainer_config or an inherited phase, "
        f"so a grid cell at the trainer's default {_CELL_WARNING}; set lr in trainer_config "
        "before the first trial."
    )


def test_a_child_with_several_unset_keys_names_them_all(tmp_path: Path) -> None:
    """Several searched keys with no value share one sentence, in search-space order, in plural."""
    space = {
        "lr": {"type": "categorical", "choices": [0.1, 0.3]},
        "wd": {"type": "categorical", "choices": [0.0, 0.1]},
        "bs": {"type": "categorical", "choices": [8, 16]},
    }
    phases = [
        phase_payload(name="a"),
        phase_payload(
            name="b", inherits=["a"], search_space=space, sampler={"type": "grid"}, n_trials=8
        ),
    ]

    (warning,) = _cell_warnings(tmp_path, phases=phases)

    assert warning == (
        "Phase 'b': search_space lr, wd and bs have no value in trainer_config or an inherited "
        f"phase, so a grid cell at the trainer's defaults {_CELL_WARNING}; set lr, wd and bs in "
        "trainer_config before the first trial."
    )


@pytest.mark.parametrize(
    ("child", "trainer_config", "parent"),
    [
        pytest.param({}, {"lr": 0.1}, {}, id="trainer-config-sets-it"),
        pytest.param({}, {}, {"fixed_overrides": {"lr": 0.1}}, id="inherited-phase-sets-it"),
        pytest.param(
            {
                "search_space": {
                    "lr": {"type": "categorical", "choices": [0.1]},
                    "bs": {"type": "int", "low": 8, "high": 9},
                }
            },
            {"bs": 8.0},
            {},
            id="another-key-has-the-wrong-number-type",
        ),
        pytest.param({"inherits": []}, {}, {}, id="no-parent"),
        pytest.param({"sampler": {"type": "random", "seed": 0}}, {}, {}, id="seeded-random"),
        pytest.param({"sampler": {"type": "tpe", "seed": 0}}, {}, {}, id="tpe"),
        pytest.param(
            {"gates": [{"type": "required_file", "path": "r.json"}]},
            {},
            {},
            id="child-gate-the-parent-lacks",
        ),
        pytest.param(
            {"repeats": {"key": "seed", "values": [1, 2]}, "n_trials": 4},
            {},
            {},
            id="child-repeats",
        ),
    ],
)
def test_no_unrecognized_cell_warning_where_the_cell_is_recognized_or_only_drawn_by_chance(
    tmp_path: Path,
    child: dict[str, object],
    trainer_config: dict[str, object],
    parent: dict[str, object],
) -> None:
    """A set value, a root phase, a sampler that reaches the trainer's default only by chance, and a child that something else keeps from taking its parent's winner (a gate the parent lacks, other repeats) stay silent: setting the key would not stop the cell from training."""
    grid = {
        "name": "b",
        "inherits": ["a"],
        "sampler": {"type": "grid"},
        "n_trials": 2,
        "search_space": {"lr": {"type": "categorical", "choices": [0.1, 0.3]}},
    }
    phases = [phase_payload(name="a", **parent), phase_payload(**{**grid, **child})]

    assert _cell_warnings(tmp_path, trainer_config=trainer_config, phases=phases) == []


_PACKAGED_CONFIGS = sorted(
    [
        *(REPO / "examples").glob("*experiment.yaml"),
        REPO / "examples" / "example.yaml",
        *(REPO / "examples" / "tiny_decoder_enwik8").glob("*experiment.yaml"),
        REPO / "examples" / "tiny_decoder_enwik8" / "repeats.yaml",
        *(REPO / "examples" / "reference_trainers").glob("*/experiment*.yaml"),
        *(REPO / "src" / "phasesweep" / "templates").glob("*.yaml"),
    ]
)


@pytest.mark.parametrize("config", _PACKAGED_CONFIGS, ids=lambda path: str(path.relative_to(REPO)))
def test_packaged_configs_search_the_values_their_inherited_phases_ran_at(config: Path) -> None:
    """Every shipped config's later phases search a space that holds what they inherit, over keys that something sets."""
    experiment = load_experiment(config)
    warnings = [*experiment_warnings(experiment), *plan_warnings(experiment)]

    assert not [warning for warning in warnings if _INHERITED_VALUE in warning]
    assert not [warning for warning in warnings if _CELL_WARNING in warning]


def test_cmaes_warns_when_the_metric_has_bounds(tmp_path: Path) -> None:
    """CMA-ES ignores feasibility, so it can keep sampling toward a region that breaks the bounds."""
    (warning,) = _warnings(
        tmp_path,
        metric={**json_metric(), "max": 5.0},
        phases=[phase_payload(name="narrow", sampler={"type": "cmaes", "seed": 0})],
    )

    assert warning == (
        "phases[narrow]: sampler cmaes ignores metric.min/metric.max, so it can keep sampling "
        "where they fail."
    )


def test_only_drawn_cmaes_phase_warns_about_constraints(tmp_path: Path) -> None:
    """A fixed phase never draws from CMA-ES, even when its config names that sampler."""
    sampler = {"type": "cmaes", "seed": 0}
    (warning,) = _warnings(
        tmp_path,
        constraints=[{"name": "memory", "max": 5, **json_metric("memory")}],
        phases=[
            phase_payload(name="fixed", sampler=sampler, search_space={}),
            phase_payload(name="drawn", sampler=sampler),
        ],
    )

    assert warning == (
        "phases[drawn]: sampler cmaes ignores constraints, so it can keep sampling where they fail."
    )
