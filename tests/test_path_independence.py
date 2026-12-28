"""What a phase owes follows from its attempts and the present config, whichever edits led there."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.runtime.json import JsonObject, JsonValue
from tests.conftest import parent_child_experiment, write_xy_trainer
from tests.plan_helpers import most_launches, plan_total

pytestmark = pytest.mark.integration


def _search(
    *choices: JsonValue, n_trials: int, limit: float = 1.0, key: str = "loss"
) -> tuple[JsonObject, str]:
    """Search ``x`` over the choices. Of these only 2 and 3 score within the default ``limit``, and none within 0.1."""
    gate: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": limit}
    parent: JsonObject = {
        "n_trials": n_trials,
        "search_space": {"x": {"type": "categorical", "choices": [*choices]}},
        "gates": [gate],
        "max_consecutive_failures": 9,
    }
    return parent, key


@pytest.mark.parametrize("spelling", [(1, 2), (2, 1)], ids=["undone", "in-another-order"])
@pytest.mark.parametrize(
    ("detours", "crash", "owed"),
    [
        pytest.param([_search(1, 2, n_trials=3, limit=0.1)], None, 0, id="gate-tightened"),
        pytest.param([_search(2, 3, 4, n_trials=3)], None, 1, id="refused-value-left-out"),
        pytest.param([_search(1, 2, 5, n_trials=3)], None, 0, id="value-added"),
        pytest.param([_search(1, 2, n_trials=3, key="loss2")], 1, 0, id="other-key"),
        pytest.param(
            [_search(2, 3, n_trials=2), _search(1, 2, 3, n_trials=4)], 1, 0, id="left-out-and-added"
        ),
    ],
)
def test_a_detour_costs_the_trials_it_trained_and_no_others(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    detours: list[tuple[JsonObject, str]],
    crash: float | None,
    owed: int,
    spelling: tuple[int, int],
) -> None:
    """A parent tries x=1, which fails, and selects x=2. After a detour it searches both again with one more trial, spelled as before or in another order. Either way it retries x=1 only if no detour did, and its child's input, both winners and their checkpoints are those of the first run."""
    trainer, launches = write_xy_trainer(tmp_path, fail_x=crash)

    def config(search: tuple[JsonObject, str]) -> Experiment:
        parent, key = search
        return parent_child_experiment(tmp_path, trainer, parent=parent, key=key)

    first = run_experiment(config(_search(1, 2, n_trials=2)))
    for detour in detours:
        with contextlib.suppress(NoFeasibleTrialError):
            run_experiment(config(detour))
    back = config(_search(*spelling, n_trials=3))
    before = launches.read_text().splitlines()
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(back, dry_run=True)
    assert most_launches(caplog, "p") == owed

    for _ in range(2):
        winners = run_experiment(back)
        assert launches.read_text().splitlines() == [*before, *["1.0 0.0 0.0"] * owed]
        assert winners["c"].effective_overrides["x"] == 2
        for name, winner in winners.items():
            assert (winner.params, winner.attempt_id) == (
                first[name].params,
                first[name].attempt_id,
            )


@pytest.mark.parametrize("respelled", [False, True], ids=["unchanged", "in-another-order"])
def test_a_slot_that_lapsed_takes_nothing_from_a_later_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, respelled: bool
) -> None:
    """Two values had three trials, one more than they needed, though x=1 failed. Three values that join them under five trials use it. The next raise by one retries x=1, whether or not the edit opens a new study."""
    trainer, launches = write_xy_trainer(tmp_path)

    def config(search: tuple[JsonObject, str]) -> Experiment:
        return parent_child_experiment(tmp_path, trainer, parent=search[0], parent_only=True)

    run_experiment(config(_search(1, 2, n_trials=3)))
    choices = [1, 2, 2.25, 2.75, 3]
    run_experiment(config(_search(*choices, n_trials=5)))
    before = launches.read_text().splitlines()
    assert len(before) == 5
    raised = config(_search(*(reversed(choices) if respelled else choices), n_trials=6))
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(raised, dry_run=True)
    assert most_launches(caplog, "p") == 1

    run_experiment(raised)

    assert launches.read_text().splitlines() == [*before, "1.0 0.0 0.0"]


def test_a_dry_run_counts_the_launches_of_a_gate_put_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A gate that refuses x=1 is added, dropped, and put back with one more trial. The gate already refused that result once, so the dry run names the one retry instead of leaving it open."""
    trainer, launches = write_xy_trainer(tmp_path)

    def config(n_trials: int, limit: float) -> Experiment:
        parent, _ = _search(1, 2, n_trials=n_trials, limit=limit)
        return parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)

    for limit in (9.0, 1.0, 9.0):
        run_experiment(config(2, limit))
    back = config(3, 1.0)
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(back, dry_run=True)
    assert plan_total(caplog).startswith("would launch 1 trial ")

    run_experiment(back)

    assert len(launches.read_text().splitlines()) == 3
