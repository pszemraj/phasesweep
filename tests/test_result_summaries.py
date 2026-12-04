"""Read-only statistics for every repeat configuration, including incomplete ones."""

from __future__ import annotations

import statistics
from pathlib import Path

import optuna
import pytest

from phasesweep.config.models import Constraint, Experiment, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import RERUN_OF_ATTR
from phasesweep.evidence.models import JsonExtractor
from phasesweep.trial_table import render_trial_tables
from tests.conftest import add_synthetic_trial, make_experiment, new_phase_study

_REPEAT_DISTRIBUTIONS = {
    "x": optuna.distributions.IntDistribution(0, 10),
    "seed": optuna.distributions.IntDistribution(0, 2),
}


def _experiment(tmp_path: Path, *, repeats: Repeats, n_trials: int) -> Experiment:
    """Build a persistent random phase whose configuration slots can repeat.

    :param Path tmp_path: Experiment's persistent root.
    :param Repeats repeats: Grouping and aggregation settings.
    :param int n_trials: Phase's configured trial target.
    :return Experiment: Random phase with a memory limit of 1.0 per trial.
    """
    return make_experiment(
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
                n_trials=n_trials,
                sampler=Sampler(type="random", seed=0),
                search_space={"x": IntParam(type="int", low=0, high=10)},
                repeats=repeats,
            )
        ],
    )


@pytest.mark.parametrize("reduce", ["mean", "median", pytest.param(None, id="interrupted-only")])
def test_repeat_summary_includes_losing_infeasible_and_partial_groups(
    tmp_path: Path, reduce: str | None
) -> None:
    """Partial statistics stay visible, while only complete eligible groups rank."""
    experiment = _experiment(
        tmp_path,
        repeats=Repeats(
            key="seed", values=[0, 1] if reduce is None else [0, 1, 2], reduce=reduce or "mean"
        ),
        n_trials=2 if reduce is None else 9,
    )
    study = new_phase_study(experiment, "p")
    trials = (
        [(1, 0, None, 0.5)]
        if reduce is None
        else [
            (1, 0, 1.0, 0.5),
            (1, 1, 2.0, 0.5),
            (1, 2, 6.0, 0.5),
            (2, 0, 3.0, 0.5),
            (2, 1, 4.0, 0.5),
            (2, 2, 5.0, 2.0),
            (3, 0, 7.0, 0.5),
            (3, 1, None, 0.5),
        ]
    )
    for number, (x, seed, value, memory) in enumerate(trials):
        add_synthetic_trial(
            study,
            value,
            params={"x": x, "seed": seed},
            distributions=_REPEAT_DISTRIBUTIONS,
            constraint_vals={"memory": memory},
            generation_id="generation-a",
            attempt_id=f"attempt-{number}",
            outcome="interrupted"
            if reduce is None
            else ("success" if value is not None else "failure"),
        )

    tables = read_trial_tables(experiment)
    (table,) = tables.phases
    if reduce is None:
        (group,) = table.groups
        assert group.n == 0 and group.expected == 2
        assert group.mean is group.sd is group.min is group.max is group.aggregate is None
        assert not group.eligible and not group.winner
        return
    first, infeasible, partial = table.groups

    assert first.group == 2 and first.params == {"x": 1}
    assert first.n == first.expected == 3
    assert first.reduce == reduce
    assert first.aggregate == (3.0 if reduce == "mean" else 2.0)
    assert first.mean == 3.0 and first.sd == statistics.stdev([1.0, 2.0, 6.0])
    assert (first.min, first.max) == (1.0, 6.0)
    assert first.eligible and not first.winner
    assert infeasible.group == 5 and infeasible.n == 3
    assert infeasible.mean == 4.0 and infeasible.sd == 1.0
    assert not infeasible.eligible and infeasible.aggregate is None
    assert partial.group == 7 and partial.n == 1 and partial.expected == 3
    assert partial.mean == partial.min == partial.max == 7.0
    assert partial.sd is None and partial.aggregate is None and not partial.eligible
    rendered = render_trial_tables(tables, experiment, csv_root=None, width=80, color=False)
    assert "Repeat groups (statistics include infeasible measured members):" in rendered
    assert "n/expected" in rendered and "aggregate" in rendered and "eligible" in rendered
    assert "3/3" in rendered and "1/3" in rendered


@pytest.mark.parametrize("outcome", ["failure", "interrupted"])
def test_repeat_summary_counts_a_rerun_once_and_keeps_random_slots_distinct(
    tmp_path: Path, outcome: str
) -> None:
    """A replacement completes its original slot; equal later draws stay separate."""
    experiment = _experiment(tmp_path, repeats=Repeats(key="seed", values=[0, 1]), n_trials=4)
    study = new_phase_study(experiment, "p")
    for number, (seed, value, attrs) in enumerate(
        [
            (0, None, {}),
            (1, 2.0, {}),
            (0, 4.0, {RERUN_OF_ATTR: 0}),
            (0, 6.0, {}),
            (1, 8.0, {}),
        ]
    ):
        add_synthetic_trial(
            study,
            value,
            params={"x": 1, "seed": seed},
            distributions=_REPEAT_DISTRIBUTIONS,
            constraint_vals={"memory": 0.5},
            generation_id="generation-a",
            attempt_id=f"attempt-{number}",
            outcome=outcome if value is None else "success",
            user_attrs=attrs,
        )

    (table,) = read_trial_tables(experiment).phases

    assert [group.group for group in table.groups] == [2, 4]
    assert [group.n for group in table.groups] == [2, 2]
    assert [group.aggregate for group in table.groups] == [3.0, 7.0]
    assert all(group.params == {"x": 1} and group.eligible for group in table.groups)
