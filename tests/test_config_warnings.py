"""Check configuration warnings on the launch-preview surfaces."""

import logging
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
    """Validation and dry run print the same warnings about what the trainer receives and what the sampler does; a year in quotes is no mistyped number."""
    monkeypatch.setenv("COLUMNS", "200")
    path = write_experiment(
        tmp_path / "sweep.yaml",
        execution={"inherit_env": ["HF_TOKEN"]},
        trainer_config={"shuffle": True, "milestones": [1, 2], "year": "2024"},
        phases=[
            phase_payload(
                n_trials=4,
                n_jobs=2,
                fixed_overrides={"out": "{trial_dir}/out"},
                sampler={"type": "tpe", "seed": 0},
                search_space={
                    "lr": {"type": "categorical", "choices": ["1e-4", "1e-3"]},
                    "width": {"type": "int", "low": 1, "high": 8},
                },
            )
        ],
    )
    expected = (
        "execution.inherit_env records the values of HF_TOKEN in plain text in the study ledger.",
        "argparse passes booleans as --key=true or --key=false: --shuffle (trainer_config).",
        "argparse passes a list as --key=[a,b] and null as --key=None: --milestones (trainer_config).",
        "'out' in phases[p].fixed_overrides holds {trial_dir}, which is expanded only in "
        "trainer_config and trial_command.",
        "phases[p]: all 4 tpe trials are random, because n_startup_trials is 10.",
        "phases[p]: parallel tpe draws depend on completion order, so they are not reproducible.",
        "phases[p].search_space.lr holds strings: '1e-4', '1e-3'; YAML reads 1.0e-4 as a number.",
    )

    report = invoke_cli(["validate", str(path)])
    caplog.set_level(logging.INFO)
    run_experiment(load_experiment(path), dry_run=True)

    for text in expected:
        assert text in " ".join(report.output.split())
        assert text in " ".join(plan_text(caplog).split())
    assert "'2024'" not in report.output


def test_a_real_run_prints_the_plan_warnings_before_its_first_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tpe phase whose budget fits in its startup trials warns once, after the banner and in ``run.log``."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="tpe", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=10)},
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    console = capsys.readouterr().err

    first, *_ = after_banner(console).splitlines()
    warning = "phases[p]: all 2 tpe trials are random, because n_startup_trials is 10."
    assert f"warning: {warning}" in first
    assert console.count(warning) == 1
    assert run_log_text(experiment).count(warning) == 1


def _warnings(tmp_path: Path, **fields: object) -> list[str]:
    """Load a config written with ``fields`` and return its experiment-wide warnings."""
    return experiment_warnings(load_experiment(write_experiment(tmp_path / "sweep.yaml", **fields)))


def _chained(child_space: dict[str, object], **parent: object) -> list[dict[str, object]]:
    """Build a root phase ``a`` and a phase ``b`` that inherits it and searches ``child_space``."""
    return [
        phase_payload(name="a", **parent),
        phase_payload(name="b", inherits=["a"], search_space=child_space),
    ]


@pytest.mark.parametrize(
    ("space", "base", "fixed", "left_out"),
    [
        ({"type": "categorical", "choices": [0.3]}, 0.1 + 0.2, {}, "0.30000000000000004"),
        ({"type": "float", "low": 0.0, "high": 1e-12, "step": 1e-12}, 1e-14, {}, "1e-14"),
        ({"type": "categorical", "choices": [0.1, 0.3]}, 0.1, {"lr": 0.2}, "0.2"),
        ({"type": "categorical", "choices": [0.1, 0.3]}, 0.2, {"lr": 0.3}, None),
    ],
    ids=["explicit-choice", "tiny-rate", "parent-fixes-outside", "parent-fixes-inside"],
)
def test_a_space_that_leaves_out_the_inherited_value_warns(
    tmp_path: Path,
    space: dict[str, object],
    base: float,
    fixed: dict[str, object],
    left_out: str | None,
) -> None:
    """The value a phase inherits is the nearest one set above it. Roundoff never stands in for an explicit choice, and a rate far below any fixed tolerance stays apart from zero."""
    phases = _chained({"lr": space}, fixed_overrides=fixed)
    warnings = _warnings(tmp_path, trainer_config={"lr": base}, phases=phases)
    expected = (
        f"phases[b].search_space.lr leaves out {left_out}, the value its inherited phases run at."
    )
    assert warnings == ([] if left_out is None else [expected])


def test_a_grid_that_draws_the_inherited_number_as_another_type_names_both_spellings(
    tmp_path: Path,
) -> None:
    """A fully covered grid draws the alternative spelling as a different input except for zero."""
    phases = _chained({"lr": {"type": "float", "low": 0.0, "high": 1.0, "step": 0.5}})
    phases[1] |= {"sampler": {"type": "grid"}, "n_trials": 3}

    (warning,) = _warnings(tmp_path, trainer_config={"lr": 1}, phases=phases)

    assert "lr cannot start at the inherited int 1." in warning
    assert "It draws 1.0 as a different trainer input." in warning
    assert _warnings(tmp_path, trainer_config={"lr": 0}, phases=phases) == []


@pytest.mark.parametrize(
    ("space", "base", "spelling"),
    [
        ({"type": "float", "low": 0.0, "high": 5.0, "step": 0.01}, 1, "1.0"),
        ({"type": "int", "low": 0, "high": 50}, 1.0, "1"),
        ({"type": "float", "low": 1.0e16, "high": 1.0e18}, 10**17, "1.0e+17"),
    ],
    ids=["stepped-float", "integer", "exponent-spelling"],
)
def test_a_partial_range_may_draw_the_other_spelling(
    tmp_path: Path, space: dict[str, object], base: int | float, spelling: str
) -> None:
    """A partial search may skip the inherited point and gives the spelling YAML reads as numeric."""
    phases = _chained({"decay": space})
    phases[1] |= {"sampler": {"type": "tpe", "n_startup_trials": 3}, "n_trials": 5}

    (warning,) = _warnings(tmp_path, trainer_config={"decay": base}, phases=phases)

    assert f"decay cannot start at the inherited {type(base).__name__} {base}." in warning
    assert f"It may draw {spelling} as a different trainer input." in warning
    assert f"Write {spelling} in trainer_config before the first run." in warning


def test_a_continuous_search_names_the_spelling_for_an_inherited_start(tmp_path: Path) -> None:
    """Both previews explain how to include an inherited integer in a float search."""
    phases = _chained({"lr": {"type": "float", "low": 0.0, "high": 2.0}})
    path = write_experiment(tmp_path / "sweep.yaml", trainer_config={"lr": 1}, phases=phases)
    for args in (["validate", str(path)], ["run", str(path), "--dry-run"]):
        plan = " ".join(invoke_cli(args).output.split())
        assert "phases[b].search_space.lr cannot start at the inherited int 1." in plan
        assert "Write 1.0 in trainer_config before the first run." in plan
        assert "Keep the original value when continuing after a parent has trained." in plan

    for base in (0, 1.0):
        assert _warnings(tmp_path, trainer_config={"lr": base}, phases=phases) == []


def test_an_inherited_mismatch_names_the_fixed_value_source(tmp_path: Path) -> None:
    """Name the ancestor that sets the value through an intermediate phase and multiple parents."""
    phases = [
        phase_payload(name="source", fixed_overrides={"decay": 2}, search_space={}),
        phase_payload(name="parent", inherits=["source"], search_space={}),
        phase_payload(name="sibling", search_space={}),
        phase_payload(
            name="child",
            inherits=["parent", "sibling"],
            search_space={"decay": {"type": "float", "low": 0.0, "high": 3.0}},
        ),
    ]

    (warning,) = _warnings(tmp_path, trainer_config={"decay": 1.0}, phases=phases)

    assert "Write 2.0 in phases[source].fixed_overrides before the first run." in warning
    assert "Keep the original value when continuing after a parent has trained." in warning


_CELL_WARNING = "trains again what its parent measured"


def test_a_grid_child_that_cannot_recognize_its_parents_cell_warns(tmp_path: Path) -> None:
    """A grid child names a searched key no layer sets, whose cell at the trainer's default trains again; a value in ``trainer_config`` settles it."""
    phases = _chained({"lr": {"type": "categorical", "choices": [0.1, 0.2]}})
    phases[1] |= {"sampler": {"type": "grid"}, "n_trials": 2}

    def cells(trainer_config: dict[str, object]) -> list[str]:
        path = write_experiment(
            tmp_path / "sweep.yaml", trainer_config=trainer_config, phases=phases
        )
        return [text for text in plan_warnings(load_experiment(path)) if _CELL_WARNING in text]

    (warning,) = cells({})
    assert warning.startswith("phases[b]: lr has no value in trainer_config")
    assert cells({"lr": 0.1}) == []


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
    warnings = plan_warnings(load_experiment(config))

    assert not [w for w in warnings if ".search_space." in w and "inherited" in w]
    assert not [warning for warning in warnings if _CELL_WARNING in warning]


def test_only_drawn_cmaes_phase_warns_about_constraints(tmp_path: Path) -> None:
    """CMA-ES ignores feasibility, which matters only to a phase that draws from it."""
    sampler = {"type": "cmaes", "seed": 0}
    (warning,) = _warnings(
        tmp_path,
        constraints=[{"name": "memory", "max": 5, **json_metric("memory")}],
        phases=[
            phase_payload(name="fixed", sampler=sampler, search_space={}),
            phase_payload(name="drawn", sampler=sampler),
        ],
    )

    assert warning.startswith("phases[drawn]: sampler cmaes ignores constraints")
