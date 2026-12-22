"""Whether an inherited parent's winner already measured the configuration a child phase starts from."""

from __future__ import annotations

import math

import pytest

from phasesweep.config.models import Experiment
from phasesweep.engine.inherited_measurement import measured_inheritance
from phasesweep.engine.repeats import RepeatMember, RepeatsRecord
from phasesweep.engine.state import Winner
from phasesweep.runtime.json import JsonObject
from tests.conftest import make_experiment, parent_child_phases

_DIGEST = "a" * 64
_REPEATS: JsonObject = {"repeats": {"key": "seed", "values": [1, 2]}}


def _experiment(
    *,
    parent: JsonObject | None = None,
    child: JsonObject | None = None,
    trainer_config: JsonObject | None = None,
    trial_command: str | None = None,
) -> Experiment:
    """Build ``three_cell_grid(child=True)`` with field updates on each phase, under a base that sets the child's searched ``y`` to 0 unless ``trainer_config`` replaces it."""
    return make_experiment(
        storage="auto",
        trial_command=trial_command,
        trainer_config={"y": 0} if trainer_config is None else trainer_config,
        phases=parent_child_phases(parent, child),
    )


def _winner(**fields: object) -> Winner:
    """Build parent ``p``'s finished winner at x=2 measured at 0.5, with ``fields`` replacing any of its fields."""
    winner = Winner(
        trial_number=0,
        params={"x": 2},
        effective_overrides={"x": 2},
        metric=0.5,
        trainer_env_digest=_DIGEST,
    )
    for name, value in fields.items():
        setattr(winner, name, value)
    return winner


def _same_environment(winner: Winner) -> bool:
    """Accept a winner trained under the test's trainer environment."""
    return winner.trainer_env_digest == _DIGEST


def _member(trial_number: int, seed: int) -> RepeatMember:
    """Build one repeat member of the parent's winning group at ``seed``."""
    return RepeatMember(
        trial_number=trial_number,
        repeat=seed,
        metric=0.5,
        generation_id="g",
        attempt_id=f"a{trial_number}",
        trial_dir=f"trial_{trial_number:04d}",
        objective_provenance={},
        trainer_input={},
        constraints={},
        observed={},
    )


def test_a_parent_winner_on_the_childs_starting_input_is_the_measurement() -> None:
    """A parent whose winner trained the input the child's trials receive at the baselines is found, with the child's one cell at those baselines."""
    experiment, winner = _experiment(), _winner()
    found = measured_inheritance(
        experiment, experiment.phase("c"), {"p": winner}, environment=_same_environment
    )
    assert found is not None
    assert (found.parent, found.winner, found.baselines, found.defaults, found.cells) == (
        "p",
        winner,
        {"y": 0},
        [],
        ({"y": 0},),
    )


@pytest.mark.parametrize(
    "placeholder",
    [
        "{phase}",
        "{trial_id}",
        "$PHASESWEEP_PHASE",
        "$PHASESWEEP_TRIAL_ID",
        "${{PHASESWEEP_TRIAL_ID}}",
        "$((PHASESWEEP_TRIAL_ID+1))",
    ],
)
def test_a_command_reading_the_phase_or_trial_number_measures_nothing(placeholder: str) -> None:
    """A trial command that reads the phase name or the trial number, as a placeholder or as the shell variable PhaseSweep sets to the same value, may choose its training input by them, so no parent's input is comparable."""
    experiment = _experiment(trial_command=f"echo {{overrides}} --tag {placeholder}")
    found = measured_inheritance(
        experiment, experiment.phase("c"), {"p": _winner()}, environment=_same_environment
    )
    assert found is None


@pytest.mark.parametrize(
    ("parent", "child", "exported"),
    [
        ({"fixed_overrides": {"z": 1}}, {"fixed_overrides": {"z": 1}}, {"z": 1}),
        ({**_REPEATS, "n_trials": 6}, {**_REPEATS, "n_trials": 4}, {}),
        ({"gpu_policy": "single_per_trial"}, {"gpu_policy": "single_per_trial"}, {}),
    ],
    ids=["fixed-override", "repeats", "devices"],
)
def test_a_child_that_differs_from_its_parent_alone_is_not_measured(
    parent: JsonObject, child: JsonObject, exported: JsonObject
) -> None:
    """A child fixed override that changes the input, other repeats or other devices each leave the parent's winner no measurement of the child's start; the same field on the parent too restores it."""
    alone = _experiment(child=child)
    assert (
        measured_inheritance(
            alone, alone.phase("c"), {"p": _winner()}, environment=_same_environment
        )
        is None
    )
    shared = _experiment(parent=parent, child=child)
    winner = _winner(effective_overrides={"x": 2, **exported})
    assert (
        measured_inheritance(
            shared, shared.phase("c"), {"p": winner}, environment=_same_environment
        )
        is not None
    )


_FILE: JsonObject = {"type": "required_file", "path": "r.json"}
_BOUND: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 100.0}


@pytest.mark.parametrize(
    ("parent", "child", "measured"),
    [
        ([_FILE], [], True),
        ([_FILE, _BOUND], [_BOUND], True),
        ([_FILE, _BOUND], [_BOUND, _FILE], True),
        ([], [_FILE], False),
        ([_FILE], [_BOUND], False),
        ([_BOUND], [{**_BOUND, "max": 50.0}], False),
    ],
    ids=[
        "ungated-child",
        "strict-subset",
        "same-gates-reordered",
        "ungated-parent",
        "gate-parent-lacks",
        "other-bounds",
    ],
)
def test_a_child_is_measured_when_its_gates_are_among_its_parents(
    parent: list[JsonObject], child: list[JsonObject], measured: bool
) -> None:
    """The parent's winner passed every one of its gates, so a child whose gates are all among them, none or all of them in any order, starts from its measurement; a gate the parent lacks, or the parent's gate with other bounds, may reject it."""
    experiment = _experiment(parent={"gates": parent}, child={"gates": child})
    found = measured_inheritance(
        experiment, experiment.phase("c"), {"p": _winner()}, environment=_same_environment
    )
    assert (found is not None) is measured


def test_an_environment_the_predicate_rejects_measures_nothing() -> None:
    """A parent's winner trained under another trainer environment is not the child's measurement."""
    experiment = _experiment()
    found = measured_inheritance(
        experiment,
        experiment.phase("c"),
        {"p": _winner(trainer_env_digest="b" * 64)},
        environment=_same_environment,
    )
    assert found is None


def test_a_base_run_name_is_not_an_override_spelled_alike() -> None:
    """The base config's ``{run_name}`` reaches the trainer filled in. An override with the same text reaches it as written, so a parent that swept to it trained another input."""
    experiment = _experiment(
        trainer_config={"y": 0, "tag": "{run_name}"},
        parent={"fixed_overrides": {"tag": "{run_name}"}},
        child={"fixed_overrides": {"tag": "{run_name}"}},
    )
    trained = {"x": 2, "tag": "{run_name}"}
    assert (
        measured_inheritance(
            experiment,
            experiment.phase("c"),
            {"p": _winner(effective_overrides=trained)},
            environment=_same_environment,
        )
        is not None
    )
    assert (
        measured_inheritance(
            experiment, experiment.phase("c"), {"p": _winner()}, environment=_same_environment
        )
        is None
    )


def test_a_searched_key_at_the_trainers_default_leaves_no_cell() -> None:
    """A searched key no config layer sets ran at the trainer's default in the parent, so the parent measured the start but no cell holds a value for it."""
    experiment = _experiment(trainer_config={})
    found = measured_inheritance(
        experiment, experiment.phase("c"), {"p": _winner()}, environment=_same_environment
    )
    assert found is not None
    assert (found.baselines, found.defaults, found.cells) == ({}, ["y"], None)


@pytest.mark.parametrize("placeholder", ["{phase}", "{trial_id}"])
@pytest.mark.parametrize("key", ["seed", "tag"])
def test_repeat_values_replace_only_their_own_placeholder(key: str, placeholder: str) -> None:
    """A placeholder under the repeat key never reaches the trainer, but one at another key does."""
    experiment = _experiment(
        parent={**_REPEATS, "n_trials": 6},
        child={**_REPEATS, "n_trials": 4},
        trainer_config={"y": 0, key: placeholder},
    )
    found = measured_inheritance(
        experiment, experiment.phase("c"), {"p": _winner()}, environment=_same_environment
    )
    assert (found is not None) == (key == "seed")


def test_a_repeats_winner_gives_one_cell_per_member() -> None:
    """Under the parent's repeats, each member of its winning group is a cell of the child at that member's repeat value, in the record's order."""
    experiment = _experiment(parent={**_REPEATS, "n_trials": 6}, child={**_REPEATS, "n_trials": 4})
    record = RepeatsRecord(
        key="seed",
        reduce="mean",
        spread={"n": 2, "mean": 0.5, "sd": 0.0, "min": 0.5, "max": 0.5},
        members=[_member(3, 2), _member(4, 1)],
    )
    found = measured_inheritance(
        experiment,
        experiment.phase("c"),
        {"p": _winner(trial_number=4, repeats=record)},
        environment=_same_environment,
    )
    assert found is not None
    assert found.cells == ({"y": 0, "seed": 2}, {"y": 0, "seed": 1})


@pytest.mark.parametrize(
    ("child", "measured"),
    [
        ({"key": "seed", "values": [2, 1]}, True),
        ({"key": "seed", "values": [1, 2], "reduce": "median"}, False),
        ({"key": "seed", "values": [1, 3]}, False),
        ({"key": "rank", "values": [2, 1]}, False),
        ({"key": "seed", "values": [True, 2]}, False),
    ],
    ids=["reordered", "other-reduce", "other-value", "other-key", "true-is-not-1"],
)
def test_repeats_match_as_a_set_of_values_under_the_same_key_and_reduction(
    child: JsonObject, measured: bool
) -> None:
    """A child listing the parent's repeat values in another order repeats each configuration the same way, so the parent's group is its measurement; another reduction, value or key is not, and ``True`` is not the value ``1``."""
    experiment = _experiment(
        parent={**_REPEATS, "n_trials": 6}, child={"repeats": child, "n_trials": 4}
    )
    found = measured_inheritance(
        experiment, experiment.phase("c"), {"p": _winner()}, environment=_same_environment
    )
    assert (found is not None) is measured


@pytest.mark.parametrize("repeats", [False, True], ids=["plain", "repeats"])
def test_a_placeholder_winner_is_judged_on_its_configuration_without_an_environment(
    repeats: bool,
) -> None:
    """A dry-run stand-in has no trial or metric, so without an environment check its configuration alone decides, and a repeats child takes its cells from the configured repeat values."""
    shape = {**_REPEATS, "n_trials": 6} if repeats else {}
    experiment = _experiment(parent=shape, child={**shape, "n_trials": 4} if repeats else {})
    placeholder = _winner(trial_number=-1, metric=math.nan, trainer_env_digest=None)
    phase = experiment.phase("c")
    found = measured_inheritance(experiment, phase, {"p": placeholder}, environment=None)
    assert found is not None
    assert found.cells == (({"y": 0, "seed": 1}, {"y": 0, "seed": 2}) if repeats else ({"y": 0},))
