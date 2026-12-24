"""Read-only statistics for every repeat configuration, including incomplete ones."""

from __future__ import annotations

import statistics
from pathlib import Path

import optuna

from phasesweep.config.models import Constraint, Experiment, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.read import RepeatGroupView, read_trial_tables
from phasesweep.engine.state import RERUN_OF_ATTR
from phasesweep.evidence.models import JsonExtractor
from tests.conftest import add_synthetic_trial, make_experiment, new_phase_study


def _groups(
    tmp_path: Path, seeds: list[int], trials: list[tuple[int, int, float | None, float]]
) -> tuple[RepeatGroupView, ...]:
    """Record ``(x, seed, value, memory)`` trials under a memory limit of 1.0 and read their groups.

    A trial with no value failed, and the next trial of its configuration and seed reruns it.
    """
    experiment: Experiment = make_experiment(
        persistent=tmp_path,
        constraints=[
            Constraint(
                name="memory",
                extractor=JsonExtractor(type="json", path="r.json", key="memory"),
                max=1.0,
            )
        ],
        phases=[
            Phase(
                name="p",
                n_trials=len(seeds) * 3,
                sampler=Sampler(type="random", seed=0),
                search_space={"x": IntParam(type="int", low=0, high=10)},
                repeats=Repeats(key="seed", values=seeds),
            )
        ],
    )
    study = new_phase_study(experiment, "p")
    failed: dict[tuple[int, int], int] = {}
    for number, (x, seed, value, memory) in enumerate(trials):
        rerun_of = failed.pop((x, seed), None)
        add_synthetic_trial(
            study,
            value,
            params={"x": x, "seed": seed},
            distributions={
                "x": optuna.distributions.IntDistribution(0, 10),
                "seed": optuna.distributions.IntDistribution(0, 2),
            },
            constraint_vals={"memory": memory},
            generation_id="generation-a",
            attempt_id=f"attempt-{number}",
            outcome="failure" if value is None else "success",
            user_attrs={} if rerun_of is None else {RERUN_OF_ATTR: rerun_of},
        )
        if value is None:
            failed[x, seed] = number
    (table,) = read_trial_tables(experiment).phases
    return table.groups


def test_repeat_summary_includes_losing_infeasible_and_partial_groups(tmp_path: Path) -> None:
    """Partial statistics stay visible, while only complete eligible groups rank."""
    first, infeasible, partial = _groups(
        tmp_path,
        [0, 1, 2],
        [
            (1, 0, 1.0, 0.5),
            (1, 1, 2.0, 0.5),
            (1, 2, 6.0, 0.5),
            (2, 0, 3.0, 0.5),
            (2, 1, 4.0, 0.5),
            (2, 2, 5.0, 2.0),
            (3, 0, 7.0, 0.5),
            (3, 1, None, 0.5),
        ],
    )

    assert (first.params, first.n, first.expected, first.eligible) == ({"x": 1}, 3, 3, True)
    assert (first.aggregate, first.mean, first.min, first.max) == (3.0, 3.0, 1.0, 6.0)
    assert first.sd == statistics.stdev([1.0, 2.0, 6.0])
    assert (infeasible.n, infeasible.mean, infeasible.eligible) == (3, 4.0, False)
    assert infeasible.aggregate is None
    assert (partial.n, partial.mean, partial.sd, partial.eligible) == (1, 7.0, None, False)
    assert partial.aggregate is None


def test_repeat_summary_counts_a_rerun_once_and_keeps_random_slots_distinct(tmp_path: Path) -> None:
    """A replacement completes its original slot; equal later draws stay separate."""
    groups = _groups(
        tmp_path,
        [0, 1],
        [
            (1, 0, None, 0.5),
            (1, 1, 2.0, 0.5),
            (1, 0, 4.0, 0.5),
            (1, 0, 6.0, 0.5),
            (1, 1, 8.0, 0.5),
        ],
    )

    assert [(group.n, group.aggregate) for group in groups] == [(2, 3.0), (2, 7.0)]
    assert all(group.params == {"x": 1} and group.eligible for group in groups)
