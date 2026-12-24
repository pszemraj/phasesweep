"""A phase with repeats trains each configuration once per value and ranks the groups."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import (
    IntParam,
    Repeats,
    Sampler,
)
from phasesweep.engine.paths import (
    _phase_dir,
)
from phasesweep.engine.read import experiment_status, read_trial_tables
from phasesweep.engine.state import TRIAL_DIR_ATTR
from tests.conftest import (
    invoke_cli,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_trainer,
)


def _seed_trainer(tmp_path: Path) -> Path:
    """Drop a trainer whose objective is ``x + 0.1 * seed + 0.01 * y``."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--out")
        parser.add_argument("--x", type=int, default=0)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--y", type=int, default=0)
        args, _ = parser.parse_known_args()
        print(f"x={args.x + 0.1 * args.seed + 0.01 * args.y}")
        """,
    )


def _repeats_phase(**overrides: object) -> Phase:
    """Return a seeded random phase that runs two configurations three times each."""
    base: dict[str, object] = {
        "name": "p",
        "n_trials": 6,
        "sampler": Sampler(type="random", seed=0),
        "search_space": {"x": IntParam(type="int", low=0, high=10)},
        "repeats": Repeats(key="seed", values=[0, 1, 2]),
    }
    base.update(overrides)
    return Phase.model_validate(base)


@pytest.mark.integration
def test_repeats_phase_runs_children_without_the_repeat_key(tmp_path: Path) -> None:
    """Parallel trials of a group share one configuration, the best group wins with its mean, ``status --trials`` and ``show-winners`` name its members, and a child inherits the configuration without the repeat key."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_seed_trainer(tmp_path),
        phases=[
            _repeats_phase(n_jobs=3, allow_no_gpu_isolation=True),
            Phase(
                name="c",
                n_trials=1,
                inherits=["p"],
                sampler=Sampler(type="random", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=3)},
            ),
        ],
    )

    winners = run_experiment(experiment)

    drawn = [(trial.params["x"], trial.params["seed"]) for trial in phase_trials(experiment, "p")]
    low, high = sorted({x for x, _ in drawn})
    assert sorted(drawn) == [(x, seed) for x in (low, high) for seed in (0, 1, 2)]
    parent = winners["p"]
    assert parent.metric == pytest.approx(low + 0.1)
    assert parent.params == {"x": low}
    assert winners["c"].effective_overrides["x"] == low
    assert "seed" not in winners["c"].effective_overrides

    members = [number for number, (x, _) in enumerate(drawn) if x == low]
    (table, _) = read_trial_tables(experiment).phases
    assert [row["trial"] for row in table.rows if row["winner"] == "*"] == members
    with (_phase_dir(experiment, "p") / "trials.csv").open() as handle:
        assert [row["repeat_group"] for row in csv.DictReader(handle)] == [
            str(row["repeat_group"]) for row in table.rows
        ]
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = invoke_cli(["show-winners", str(config)]).output
    for number in members:
        directory = phase_trials(experiment, "p")[number].user_attrs[TRIAL_DIR_ATTR]
        assert f"trial_dir: {directory}" in shown


@pytest.mark.integration
def test_child_repeats_a_key_its_parent_searched(tmp_path: Path) -> None:
    """A repeat value replaces the inherited value of a key an ancestor sampled, and is not exported."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_seed_trainer(tmp_path),
        phases=[
            Phase(
                name="p",
                n_trials=3,
                sampler=Sampler(type="random", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=3)},
            ),
            Phase(
                name="c",
                n_trials=2,
                inherits=["p"],
                sampler=Sampler(type="grid"),
                repeats=Repeats(key="y", values=[10, 20]),
            ),
        ],
    )

    winners = run_experiment(experiment)

    assert set(winners["p"].params) == {"y"}
    child = winners["c"]
    assert child.repeats is not None
    # The trainer scores 0.01 * y, so a member that ran the parent's y would score at most 0.03.
    assert {member["repeat"]: member["metric"] for member in child.repeats["members"]} == (
        pytest.approx({10: 0.1, 20: 0.2})
    )
    assert child.params == {}
    assert "y" not in child.effective_overrides


@pytest.mark.integration
def test_trial_tables_group_rows_by_the_repeat_key_the_study_recorded(tmp_path: Path) -> None:
    """An edit to repeats.key leaves status --trials grouping the study's rows as selection does."""
    published = make_experiment(
        persistent=tmp_path, trainer=_seed_trainer(tmp_path), phases=[_repeats_phase()]
    )
    run_experiment(published)
    edited = published.model_copy(
        update={"phases": [_repeats_phase(repeats=Repeats(key="y", values=[0, 1, 2]))]}
    )

    (table,) = read_trial_tables(edited).phases

    assert [row["repeat_group"] for row in table.rows] == [2, 2, 2, 5, 5, 5]


@pytest.mark.integration
def test_status_reports_the_target_the_engine_completes_at(tmp_path: Path) -> None:
    """A target past whole repeat groups trains the whole groups, and status calls the phase finished there."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=_seed_trainer(tmp_path), phases=[_repeats_phase(n_trials=4)]
    )
    run_experiment(experiment)

    (cli_phase,) = experiment_status(experiment)["phases"]
    assert (cli_phase["trials"], cli_phase["n_trials"]) == ({"COMPLETE": 3}, 3)
    (table,) = read_trial_tables(experiment).phases
    assert (table.finished, table.target) == (3, 3)
