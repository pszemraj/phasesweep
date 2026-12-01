"""Repeat-group tie warnings state the gap and the pooled threshold behind their comparison."""

from __future__ import annotations

import json
import logging

import optuna
import pytest

from phasesweep.config.search import Repeats, Sampler
from phasesweep.engine.selection import select_winner
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_DIR_ATTR,
)
from tests.conftest import log_regex_provenance, make_experiment


@pytest.mark.parametrize("other_x", [1, 2])
def test_repeat_tie_warning_names_the_group_gap_and_pooled_threshold(
    caplog: pytest.LogCaptureFixture,
    other_x: int,
) -> None:
    """A near tie states its gap against the pooled threshold while distant groups stay out.

    Variances 0.005, 0.005 and 0.00005 pool to sd 0.0578792 on 3 df, a threshold of
    3.182446 * 0.0578792 = 0.184197 between two two-seed means.
    """
    experiment = make_experiment(
        n_trials=6,
        repeats=Repeats(key="seed", values=[0, 1]),
        sampler=Sampler(type="random", seed=0),
    )
    study = optuna.create_study(direction="minimize")
    for x, metrics in [(1, [0.5, 0.6]), (other_x, [0.52, 0.62]), (3, [0.9, 0.91])]:
        for seed, value in enumerate(metrics):
            number = len(study.trials)
            study.add_trial(
                optuna.trial.create_trial(
                    value=value,
                    params={"x": x, "seed": seed},
                    distributions={
                        "x": optuna.distributions.IntDistribution(0, 10),
                        "seed": optuna.distributions.IntDistribution(0, 1),
                    },
                    user_attrs={
                        GENERATION_ID_ATTR: "generation-a",
                        ATTEMPT_ID_ATTR: f"attempt-{number}",
                        TRIAL_DIR_ATTR: f"/runs/p/trial_{number:05d}__attempt-{number}",
                        OBJECTIVE_PROVENANCE_ATTR: json.dumps(log_regex_provenance()),
                        TRAINER_ENV_DIGEST_ATTR: "a" * 64,
                        TRAINER_INPUT_ATTR: {"schema_version": 1},
                    },
                )
            )

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        winner = select_winner(study, experiment, phase_name="p")

    messages = [record.getMessage() for record in caplog.records if "tie:" in record.message]
    assert winner.params == {"x": 1}
    if other_x == 1:
        assert messages == []
        return
    (message,) = messages
    assert message.endswith(
        "tie: 1 group is within noise of the winner, threshold 0.184197 (sd 0.0578792 pooled "
        "over 3 configurations, df 3): group 3 at gap 0.02"
    )
