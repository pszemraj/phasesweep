from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from phasesweep.config.models import Constraint, Experiment, Phase
from phasesweep.config.search import (
    Repeats,
    Sampler,
)
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.selection import select_winner
from phasesweep.engine.state import RERUN_OF_ATTR
from phasesweep.evidence.models import JsonExtractor
from tests.conftest import (
    add_synthetic_trial,
    make_experiment,
)


def _make_exp(constraints=None, *, goal: str = "minimize"):
    exp = make_experiment(
        storage=None,
        trial_command="echo",
        constraints=constraints or [],
        phases=[Phase(name="p", n_trials=1, search_space={})],
    )
    return exp.model_copy(update={"metric": exp.metric.model_copy(update={"goal": goal})})


def _make_study():
    return optuna.create_study(direction="minimize", sampler=optuna.samplers.RandomSampler(seed=0))


@pytest.mark.parametrize(
    ("goal", "first_metric", "second_metric", "expected_x"),
    [
        pytest.param("minimize", 0.1 + 1e-15, 0.1, 2, id="minimize-worse-by-one-ulp-scale"),
        pytest.param("maximize", 0.1 - 1e-15, 0.1, 2, id="maximize-worse-by-one-ulp-scale"),
        pytest.param("minimize", 3e-13, 1e-13, 2, id="minimize-tiny-scale"),
        pytest.param("maximize", 3e-13, 1e-13, 1, id="maximize-tiny-scale"),
    ],
)
def test_metric_ordering_preserves_representable_differences(
    goal: str, first_metric: float, second_metric: float, expected_x: int
) -> None:
    """Every representable metric difference decides the winner, never the trial number.

    1e-13 and 3e-13 are 2e-13 apart, which an absolute 1e-12 tie epsilon would
    swallow — the lower draw position would win regardless of which result was
    actually better.
    """
    exp = _make_exp(goal=goal)
    study = _make_study()
    add_synthetic_trial(study, first_metric, allocated=True, params={"x": 1})
    add_synthetic_trial(study, second_metric, allocated=True, params={"x": 2})

    winner = select_winner(study, exp)

    assert winner.params == {"x": expected_x}
    assert winner.trial_number == expected_x - 1


def test_exact_tie_goes_to_the_lowest_draw_position_not_the_lowest_trial_number() -> None:
    """A rerun keeps its source's draw position, so it wins a tie its source would have won."""
    study = _make_study()
    add_synthetic_trial(study, 1.0, allocated=True, params={"x": 0})
    add_synthetic_trial(study, params={"x": 1}, outcome="interrupted")
    add_synthetic_trial(study, 0.0, allocated=True, params={"x": 2})
    add_synthetic_trial(study, 0.0, allocated=True, params={"x": 1}, user_attrs={RERUN_OF_ATTR: 1})

    winner = select_winner(study, _make_exp())

    assert winner.trial_number == 3
    assert winner.params == {"x": 1}
    assert winner.confound["checks"]["tie"]["detail"]["tied_trials"] == [2]


@pytest.mark.parametrize(
    "invalid", [float("nan"), 10**400, -(10**400)], ids=["nan", "huge", "small"]
)
def test_rejects_nonfinite_constraint_values(invalid: float | int) -> None:
    """A nonfinite or unrepresentable stored constraint makes a trial ineligible."""
    study = _make_study()
    add_synthetic_trial(study, 0.5, allocated=True, constraint_vals={"size": 100.0})
    add_synthetic_trial(study, 0.1, allocated=True, constraint_vals={"size": invalid})

    exp = _make_exp(
        [
            Constraint(
                name="size",
                extractor=JsonExtractor(type="json", path="r.json", key="s"),
                max=1000.0,
            )
        ]
    )
    sel = select_winner(study, exp)
    assert sel.trial_number == 0, (
        "Invalid-constraint trial 1 must be rejected even though metric was lower"
    )


def _with_bounds(exp, **bounds: float):
    """Return ``exp`` with the given metric ``min``/``max`` viability bounds."""
    return exp.model_copy(update={"metric": exp.metric.model_copy(update=bounds)})


def _repeats(exp: Experiment, reduce: str = "mean", *, sampler: str = "tpe") -> Experiment:
    """Return ``exp`` with phase ``p`` repeating over ``seed`` values 0-2 by ``reduce``.

    A ``random`` sampler slots groups by draw position; any other leaves them unslotted.
    """
    assert reduce in ("mean", "median")
    phase = exp.phases[0].model_copy(
        update={
            "repeats": Repeats(key="seed", values=[0, 1, 2], reduce=reduce),
            "sampler": Sampler(type=sampler, seed=0),
        }
    )
    return exp.model_copy(update={"phases": [phase]})


def _add_group(study: optuna.Study, x: int, values: list[float]) -> None:
    """Add one configuration's trials, one per seed in order.

    :param optuna.Study study: Study receiving the group.
    :param int x: Configuration's sampled parameter value.
    :param list[float] values: Objective values in seed order.
    """
    for seed, value in enumerate(values):
        add_synthetic_trial(study, value, allocated=True, params={"x": x, "seed": seed})


@pytest.mark.parametrize(("reduce", "winner_x"), [("mean", 2), ("median", 1)])
def test_repeats_rank_complete_groups_by_reducer(reduce: str, winner_x: int) -> None:
    study = _make_study()
    _add_group(study, 1, [0.1, 0.2, 0.9])  # mean 0.4, median 0.2
    _add_group(study, 2, [0.3, 0.3, 0.3])  # mean 0.3, median 0.3

    winner = select_winner(study, _repeats(_make_exp(), reduce), phase_name="p")

    assert winner.params == {"x": winner_x}
    assert winner.metric == pytest.approx(0.2 if reduce == "median" else 0.3)
    assert winner.trial_number == (2 if winner_x == 1 else 5)
    assert winner.repeats is not None
    assert [member["trial_number"] for member in winner.repeats["members"]] == (
        [0, 1, 2] if winner_x == 1 else [3, 4, 5]
    )
    assert winner.confound["ranked_groups"] == [[0, 1, 2], [3, 4, 5]]


@pytest.mark.parametrize("member", ["failed", "infeasible", "missing"])
def test_repeats_group_with_failed_or_infeasible_member_cannot_rank(member: str) -> None:
    """A configuration whose best members look unbeatable still loses without all of them."""
    study = _make_study()
    add_synthetic_trial(study, 0.01, allocated=True, params={"x": 1, "seed": 0})
    add_synthetic_trial(study, 0.01, allocated=True, params={"x": 1, "seed": 1})
    if member == "failed":
        add_synthetic_trial(study, params={"x": 1, "seed": 2})
    elif member == "infeasible":
        # Outside the metric.max below.
        add_synthetic_trial(study, 9.0, allocated=True, params={"x": 1, "seed": 2})
    _add_group(study, 2, [0.5, 0.5, 0.5])

    winner = select_winner(study, _repeats(_with_bounds(_make_exp(), max=5.0)), phase_name="p")

    assert winner.params == {"x": 2}
    assert winner.metric == pytest.approx(0.5)
    # Survivorship counts configurations: x=1 fails or is infeasible as a whole, and a member
    # that never ran leaves it to the completion record.
    survivorship = winner.confound["checks"]["survivorship"]["detail"]
    assert survivorship == {
        "ranked": 1,
        "infeasible": int(member == "infeasible"),
        "failed": int(member == "failed"),
        "failed_trials": [2] if member == "failed" else [],
    }
    assert winner.confound["checks"]["tie"] == {
        "verdict": "n/a",
        "reason": "only one configuration was ranked",
    }


def test_repeats_tie_goes_to_the_group_with_the_lowest_member_draw_position() -> None:
    """A group completed by a rerun of the first trial wins a tie against a group numbered earlier."""
    study = _make_study()
    add_synthetic_trial(study, params={"x": 2, "seed": 0}, outcome="interrupted")
    _add_group(study, 1, [0.3, 0.3, 0.3])
    add_synthetic_trial(study, 0.3, allocated=True, params={"x": 2, "seed": 1})
    add_synthetic_trial(study, 0.3, allocated=True, params={"x": 2, "seed": 2})
    add_synthetic_trial(
        study, 0.3, allocated=True, params={"x": 2, "seed": 0}, user_attrs={RERUN_OF_ATTR: 0}
    )

    winner = select_winner(study, _repeats(_make_exp()), phase_name="p")

    assert winner.params == {"x": 2}
    assert winner.trial_number == 6
    assert winner.confound["checks"]["tie"]["detail"]["tied_trials"] == [3]


def test_seeded_random_duplicate_configs_rank_as_separate_slots() -> None:
    """Two slots that drew the same params are two groups, never one oversized group, and with no other configuration the tie check is not run."""
    study = _make_study()
    _add_group(study, 1, [0.4, 0.4, 0.4])
    _add_group(study, 1, [0.3, 0.3, 0.3])

    slotted = select_winner(study, _repeats(_make_exp(), sampler="random"), phase_name="p")

    assert slotted.trial_number == 5
    assert slotted.metric == pytest.approx(0.3)
    assert slotted.confound["ranked_groups"] == [[0, 1, 2], [3, 4, 5]]
    assert slotted.confound["checks"]["tie"] == {
        "verdict": "n/a",
        "reason": "only one configuration was ranked",
    }
    with pytest.raises(NoFeasibleTrialError, match="1 group was incomplete"):
        select_winner(study, _repeats(_make_exp()), phase_name="p")


@pytest.mark.parametrize(
    ("feasible", "required", "excluded"),
    [
        pytest.param(True, "raise phases[p].n_trials above 3", "re-judges", id="crashed-member"),
        pytest.param(False, "re-judges", "raise phases[p].n_trials", id="infeasible-members"),
    ],
)
def test_incomplete_repeats_remedy_uses_judged_feasibility(
    tmp_path: Path, feasible: bool, required: str, excluded: str
) -> None:
    """Successful repeat members do not turn a crashed group into an infeasible one."""
    experiment = make_experiment(persistent=tmp_path, n_trials=3)
    if not feasible:
        experiment = _with_bounds(experiment, max=0.1)
    study = _make_study()
    _add_group(study, 1, [0.5, 0.6])
    add_synthetic_trial(study, params={"x": 1, "seed": 2})

    with pytest.raises(NoFeasibleTrialError) as refused:
        select_winner(study, _repeats(experiment), phase_name="p")

    remedy = refused.value.remediation
    assert remedy is not None
    assert required in remedy
    assert excluded not in remedy


def test_a_crashed_group_beside_an_infeasible_one_is_offered_its_retry(tmp_path: Path) -> None:
    """The bounds rule out one configuration; the other lacks only the member that crashed."""
    experiment = _with_bounds(make_experiment(persistent=tmp_path, n_trials=6), max=0.1)
    study = _make_study()
    _add_group(study, 1, [0.5, 0.6, 0.7])
    _add_group(study, 2, [0.05, 0.06])
    add_synthetic_trial(study, params={"x": 2, "seed": 2})

    with pytest.raises(NoFeasibleTrialError) as refused:
        select_winner(study, _repeats(experiment), phase_name="p")

    remedy = refused.value.remediation
    assert remedy is not None
    assert "re-judges" in remedy
    assert "Otherwise, raise phases[p].n_trials" in remedy
