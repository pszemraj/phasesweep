"""Whether an inherited parent's winner already measured the configuration a child phase starts from."""

from __future__ import annotations

import pytest

from phasesweep.config.models import Experiment
from phasesweep.engine.state import Winner
from phasesweep.engine.trainings import measured_start
from phasesweep.runtime.json import JsonObject
from tests.conftest import make_experiment, parent_child_phases

_REPEATS: JsonObject = {"repeats": {"key": "seed", "values": [1, 2]}}


def _measured(experiment: Experiment, **swept: str) -> bool:
    """Whether the child starts from the measurement of parent ``p``'s winner at x=2 and ``swept``."""
    trained: JsonObject = {"x": 2, **swept}
    winner = Winner(trial_number=0, params={"x": 2}, effective_overrides=trained, metric=0.5)
    return measured_start(experiment, experiment.phase("c"), {"p": winner}) is not None


@pytest.mark.parametrize(
    ("placeholder", "measured"),
    [
        ("{phase}", False),
        ("$PHASESWEEP_TRIAL_ID", False),
        ("${{PHASESWEEP_TRIAL_ID}}", False),
        ("$((PHASESWEEP_TRIAL_ID+1))", False),
        ("$HOME", True),
    ],
)
def test_a_command_reading_the_phase_or_trial_number_measures_nothing(
    placeholder: str, measured: bool
) -> None:
    """A trial command that reads the phase or the trial number, as a placeholder or a shell variable, may choose its training input by it, so no parent's input is comparable."""
    experiment = make_experiment(
        storage="auto",
        trial_command=f"echo {{overrides}} --tag {placeholder}",
        trainer_config={"y": 0},
        phases=parent_child_phases(None, None),
    )
    assert _measured(experiment) is measured


@pytest.mark.parametrize("both", [True, False])
def test_a_base_run_name_is_not_an_override_spelled_alike(both: bool) -> None:
    """The base config's ``{run_name}`` reaches the trainer filled in and an override with the same text as written, so only a parent that trained the override measured a child that fixes it."""
    fixed: JsonObject = {"fixed_overrides": {"tag": "{run_name}"}}
    experiment = make_experiment(
        storage="auto",
        trainer_config={"y": 0, "tag": "{run_name}"},
        phases=parent_child_phases(fixed if both else None, fixed),
    )
    trained = {"tag": "{run_name}"} if both else {}
    assert _measured(experiment, **trained) is both


@pytest.mark.parametrize(("key", "measured"), [("seed", True), ("tag", False)])
def test_repeat_values_replace_only_their_own_placeholder(key: str, measured: bool) -> None:
    """A ``{trial_id}`` under the repeat key never reaches the trainer, but one at another key does."""
    experiment = make_experiment(
        storage="auto",
        trainer_config={"y": 0, key: "{trial_id}"},
        phases=parent_child_phases({**_REPEATS, "n_trials": 6}, {**_REPEATS, "n_trials": 4}),
    )
    assert _measured(experiment) is measured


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
    """A child listing the parent's repeat values in another order starts from its group; another reduction, value or key does not."""
    experiment = make_experiment(
        storage="auto",
        trainer_config={"y": 0},
        phases=parent_child_phases({**_REPEATS, "n_trials": 6}, {"repeats": child, "n_trials": 4}),
    )
    assert _measured(experiment) is measured


@pytest.mark.parametrize(
    ("parent", "child", "measured"),
    [
        ([0, 1], None, False),
        ([0, 1], [0], False),
        ([0, 1], [2, 3], True),
    ],
    ids=["single-gpu-child", "fewer-devices", "other-devices-same-count"],
)
def test_a_parent_trained_on_other_devices_measured_nothing(
    parent: list[int], child: list[int] | None, measured: bool
) -> None:
    """A whole-node trainer spread over two GPUs trains differently from one on a single GPU, so only a parent with as many devices measured the child's start."""

    def devices(gpus: list[int] | None) -> JsonObject:
        if gpus is None:
            return {"gpu_policy": "single_per_trial"}
        return {"gpu_policy": "whole_node", "gpu_ids": [*gpus]}

    experiment = make_experiment(
        storage="auto",
        trainer_config={"y": 0},
        phases=parent_child_phases(devices(parent), devices(child)),
    )
    assert _measured(experiment) is measured
