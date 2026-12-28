"""An ``n_trials`` above the trials a phase can use retries its failures, and the rest of it lapses."""

from __future__ import annotations

import contextlib
import logging
import signal
from collections import Counter
from pathlib import Path

import pytest
from optuna.trial import TrialState

import phasesweep.engine.phase as phase_ops
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.read import inspect_status
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    invoke_cli_boundary,
    json_key_metric,
    killed_while_training,
    make_experiment,
    parent_child_experiment,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.plan_helpers import most_launches, plan_text, plan_total

pytestmark = pytest.mark.integration

_GRID: JsonObject = {
    "sampler": {"type": "grid"},
    "search_space": {"x": {"type": "categorical", "choices": [1, 2, 3]}},
}
#: A phase of each kind that has only so many trials to run.
_SHAPES: dict[str, JsonObject] = {
    "grid": _GRID,
    "parallel-grid": {**_GRID, "n_jobs": 6, "allow_no_gpu_isolation": True},
    "repeat-grid": {
        "sampler": {"type": "grid"},
        "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
        "repeats": {"key": "seed", "values": [1, 2]},
    },
    "fixed": {"fixed_overrides": {"x": 1}},
}
#: The launches that measure each shape once, as the trainer logs them: ``x y seed``.
_CELLS = {
    "grid": ["1 0 0", "2 0 0", "3 0 0"],
    "parallel-grid": ["1 0 0", "2 0 0", "3 0 0"],
    "repeat-grid": ["1 0 1", "1 0 2", "2 0 1", "2 0 2"],
    "fixed": ["1 0 0"],
}


def _trainer(
    tmp_path: Path, *failing: str, always: bool = False, slow_after: int = 0
) -> tuple[Path, Path]:
    """Write a trainer that logs each launch's ``x y seed`` and writes ``loss``, lowest at x=3 and y=0.

    A launch creates ``started`` beside the trainer and hangs while a file ``slow`` there holds it.

    :param Path tmp_path: Directory for the trainer and its launch log.
    :param str failing: Launches, as logged, that exit 1 as many times as they are given.
    :param bool always: Fail those launches every time instead, defaults to False.
    :param int slow_after: Launches of the slow one that do not hang, defaults to 0.
    :return tuple[Path, Path]: The trainer script and its launch log.
    """
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys, time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        for name in ("x", "y", "seed"):
            parser.add_argument(f"--{{name}}", type=float, default=0)
        args = parser.parse_args()
        launch = f"{{args.x:g}} {{args.y:g}} {{args.seed:g}}"
        log = Path({str(launches)!r})
        seen = log.read_text().splitlines() if log.exists() else []
        with log.open("a") as handle:
            handle.write(launch + "\\n")
        slow = log.with_name("slow")
        if slow.exists() and slow.read_text() == launch and seen.count(launch) >= {slow_after}:
            {announce_start(tmp_path / "started")}
            time.sleep(60)
        if launch in {failing!r} and ({always!r} or seen.count(launch) < {failing!r}.count(launch)):
            sys.exit(1)
        args.out.write_text(json.dumps({{"loss": (args.x - 3) ** 2 + args.y}}))
        """,
    )
    return trainer, launches


def _launched(launches: Path) -> list[str]:
    """Read the launches so far, in order."""
    return launches.read_text().splitlines() if launches.exists() else []


def _experiment(
    tmp_path: Path,
    trainer: Path,
    shape: str,
    n_trials: int,
    *,
    persistent: bool = True,
    goal: str = "minimize",
    **fields: JsonValue,
) -> Experiment:
    """Build an experiment of one phase of the given shape, recorded or with ``storage: null``."""
    phase = Phase.model_validate(
        {"name": "p", "gpu_policy": "none", "n_trials": n_trials, **_SHAPES[shape], **fields}
    )
    return make_experiment(
        persistent=tmp_path if persistent else None,
        workdir=tmp_path / "runs",
        trainer=trainer,
        metric=json_key_metric("loss", goal),
        phases=[phase],
    )


@pytest.mark.parametrize(
    ("shape", "persistent"),
    [("grid", True), ("parallel-grid", False), ("repeat-grid", True), ("fixed", False)],
)
def test_a_high_target_measures_each_draw_once_and_retries_only_a_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    shape: str,
    persistent: bool,
) -> None:
    """A mistyped target costs nothing: ``validate`` and the dry run warn of it once, the run trains every draw once and the failed one again, and a replay launches nothing."""
    cells = _CELLS[shape]
    trainer, launches = _trainer(tmp_path, cells[0])
    experiment = _experiment(tmp_path, trainer, shape, 12, persistent=persistent)
    config = write_experiment_config(tmp_path / "sweep.yaml", experiment)
    assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 0
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    assert plan_total(caplog).startswith(f"would launch {len(cells)} trial")
    assert most_launches(caplog, "p") == len(cells) + min(12 - len(cells), len(cells))
    assert plan_text(caplog).count("the extra trials only retry trainers that fail.") == 1

    winner = run_experiment(experiment)["p"]

    assert Counter(_launched(launches)) == Counter([*cells, cells[0]])
    if not persistent:
        return
    caplog.clear()
    run_experiment(experiment, dry_run=True)
    assert most_launches(caplog, "p") == 0
    assert run_experiment(experiment)["p"].metric == winner.metric
    assert len(_launched(launches)) == len(cells) + 1


def test_a_trainer_that_always_fails_is_tried_twice_under_a_high_target(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A second failure of the same input shows a lasting cause, so no more of the 50 trials are spent on it, and the dry run bounds the launches by that."""
    trainer, launches = _trainer(tmp_path, *_CELLS["fixed"], always=True)
    experiment = _experiment(tmp_path, trainer, "fixed", 50)
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(experiment)

    assert len(_launched(launches)) == most_launches(caplog, "p") == 2


def test_a_child_runs_on_under_a_new_parent_winner_after_its_target_was_raised_for_a_retry(
    tmp_path: Path,
) -> None:
    """The child's new study has no failure to retry, so the raise lapses and it trains its one cell the parent did not."""
    trainer, launches = _trainer(tmp_path, "2 1 0")

    def run(parent_cells: int, n_trials: int) -> None:
        experiment = parent_child_experiment(
            tmp_path,
            trainer,
            parent={
                "n_trials": parent_cells,
                "search_space": {"x": {"type": "int", "low": 1, "high": parent_cells}},
            },
            child={"n_trials": n_trials},
        )
        run_experiment(experiment)

    with pytest.raises(PhaseSweepError):
        run(2, 2)
    run(2, 3)
    assert _launched(launches).count("2 1 0") == 2
    before = len(_launched(launches))

    for _ in range(2):
        run(3, 3)

    assert _launched(launches)[before:] == ["3 0 0", "3 1 0"]


def test_an_interrupted_trial_under_a_high_target_reruns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rerun of an interrupted trial measures its draw, so no spare trial repeats it."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, "grid", 12)
    with monkeypatch.context() as patch:
        patch.setattr(phase_ops, "servicing_shutdown_signal", lambda: signal.SIGINT)
        with pytest.raises(PhaseSweepShutdown):
            run_experiment(experiment)
    assert not _launched(launches)

    run_experiment(experiment)

    assert sorted(_launched(launches)) == _CELLS["grid"]


def test_a_dry_run_counts_launches_between_kept_trials_apart_from_possible_retries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A trial kept from another reading study may fill a draw past one that launches. The launches the run makes are still counted exactly, and spare trials show only as possible reruns."""
    trainer, launches = _trainer(tmp_path)
    partial: JsonObject = {"allow_partial_grid": True}
    run_experiment(_experiment(tmp_path, trainer, "grid", 1, **partial))
    run_experiment(_experiment(tmp_path, trainer, "grid", 2, goal="maximize", **partial))
    assert len(_launched(launches)) == 2
    grown: JsonObject = {
        "search_space": {"x": {"type": "categorical", "choices": [1, 2, 3, 4]}},
    }
    experiment = _experiment(tmp_path, trainer, "grid", 9, **grown)
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    assert plan_total(caplog) == "would launch 2 trials across 1 phase"
    assert most_launches(caplog, "p") == 2 + 2
    run_experiment(experiment)

    assert sorted(_launched(launches)) == ["1 0 0", "2 0 0", "3 0 0", "4 0 0"]


@pytest.mark.parametrize(("shape", "persistent"), [("grid", True), ("parallel-grid", False)])
def test_a_value_that_always_fails_is_retried_once_and_keeps_the_phases_winner(
    tmp_path: Path, shape: str, persistent: bool
) -> None:
    """Forty trials for three values retry the failing one once, and the phase publishes the best of the others."""
    cells = _CELLS[shape]
    trainer, launches = _trainer(tmp_path, cells[0], always=True)
    experiment = _experiment(tmp_path, trainer, shape, 40, persistent=persistent)

    winner = run_experiment(experiment)["p"]

    assert winner.metric == min((float(cell.split()[0]) - 3) ** 2 for cell in cells[1:])
    assert Counter(_launched(launches)) == Counter([*cells, cells[0]])


def test_a_raised_target_tries_a_value_that_failed_twice_once_more(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The dry run and a replay read the phase as complete, also at a target lowered to the finished trials or under a higher failure limit."""
    trainer, launches = _trainer(tmp_path, "1 0 0", always=True)
    caplog.set_level(logging.INFO)

    def run(n_trials: int, limit: int) -> int:
        experiment = _experiment(
            tmp_path, trainer, "grid", n_trials, max_consecutive_failures=limit
        )
        before = len(_launched(launches))
        assert run_experiment(experiment)["p"].params == {"x": 3}
        return len(_launched(launches)) - before

    first = run(20, 3)
    ended = _experiment(tmp_path, trainer, "grid", 20, max_consecutive_failures=3)
    caplog.clear()
    run_experiment(ended, dry_run=True)
    assert most_launches(caplog, "p") == 0

    assert [run(20, 3), run(first, 3), run(21, 3), run(21, 5)] == [0, 0, 1, 0]


def test_a_child_whose_new_values_all_break_a_bound_keeps_its_parents_result(
    tmp_path: Path,
) -> None:
    """The inherited configuration is drawn first and taken, so nothing after it breaks the streak. With every value measured the phase is complete all the same."""
    trainer, launches = _trainer(tmp_path)
    parent = _experiment(tmp_path, trainer, "grid", 3, fixed_overrides={"y": 0})
    child = Phase.model_validate(
        {
            "name": "q",
            "gpu_policy": "none",
            "inherits": ["p"],
            "sampler": {"type": "grid"},
            "n_trials": 6,
            "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3, 4, 5]}},
        }
    )
    experiment = parent.model_copy(
        update={
            "phases": [*parent.phases, child],
            "metric": parent.metric.model_copy(update={"max": 0.5}),
        }
    )

    for _ in range(2):
        assert run_experiment(experiment)["q"].params == {"y": 0}

    assert len(_launched(launches)) == 3 + 5


def test_a_gate_added_to_a_child_keeps_its_take_and_its_failures(tmp_path: Path) -> None:
    """A gate only the child has is judged on the files of the trial it took, and the failures it keeps end the phase, so nothing trains again."""
    trainer, launches = _trainer(tmp_path, "3 1 0", always=True)
    parent = _experiment(tmp_path, trainer, "grid", 3, fixed_overrides={"y": 0})
    child: JsonObject = {
        "name": "q",
        "gpu_policy": "none",
        "inherits": ["p"],
        "sampler": {"type": "grid"},
        "n_trials": 10,
        "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
    }

    def run(*gates: JsonObject) -> list[str]:
        before = len(_launched(launches))
        phase = Phase.model_validate({**child, "gates": list(gates)})
        run_experiment(parent.model_copy(update={"phases": [*parent.phases, phase]}))
        return _launched(launches)[before:]

    assert run().count("3 1 0") == 2
    assert run({"type": "required_file", "path": "stdout.log"}) == []


def test_a_value_added_later_trains_before_the_retries_an_earlier_run_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leftover retries would reach the limit again before the new value trains, although a first try of it was cut short."""
    failing = [f"{x} 0 0" for x in (4, 5, 6, 7)]
    trainer, launches = _trainer(tmp_path, *failing, always=True)

    def grid(*choices: int) -> Experiment:
        space = {"x": {"type": "categorical", "choices": list(choices)}}
        return _experiment(
            tmp_path, trainer, "grid", 30, max_consecutive_failures=3, search_space=space
        )

    # The limit must not fall before every value was tried, whatever order the grid draws them in.
    experiment = grid(1, 2, 3, 4, 5, 6, 7)
    first = _experiment(
        tmp_path, trainer, "grid", 7, search_space=experiment.phases[0].search_space
    )
    run_experiment(first)
    run_experiment(experiment)
    before = len(_launched(launches))

    grown = grid(1, 2, 3, 4, 5, 6, 7, 8)
    (tmp_path / "slow").write_text("8 0 0")
    limited = grown.phases[0].model_copy(update={"timeout_seconds_per_phase": 60.0})
    cut = cut_trial_at_phase_deadline(monkeypatch, started=tmp_path / "started")
    with pytest.raises(PhaseTimeoutError):
        run_experiment(grown.model_copy(update={"phases": [limited]}))
    assert killed_while_training(cut)
    (tmp_path / "slow").unlink()

    assert run_experiment(grown)["p"].params == {"x": 3}

    assert _launched(launches)[before : before + 2] == ["8 0 0"] * 2


def test_a_value_added_after_an_accepted_timeout_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timed-out result was accepted for the grid it had, so the same config replays it and a larger grid continues."""
    trainer, launches = _trainer(tmp_path, "1 0 0", always=True, slow_after=1)
    (tmp_path / "slow").write_text("1 0 0")
    cut = cut_trial_at_phase_deadline(monkeypatch, started=tmp_path / "started")

    def grid(*choices: int) -> Experiment:
        space = {"x": {"type": "categorical", "choices": list(choices)}}
        spec = _experiment(tmp_path, trainer, "grid", 30, search_space=space)
        limits = {"timeout_seconds_per_phase": 60.0, "allow_incomplete_on_timeout": True}
        return spec.model_copy(
            update={
                "phases": [
                    spec.phases[0].model_copy(update={**limits, "max_consecutive_failures": 9})
                ]
            }
        )

    for _ in range(2):
        winner = run_experiment(grid(1, 2))["p"]
        assert (winner.params, winner.completion["incomplete"]) == ({"x": 2}, True)
        assert killed_while_training(cut)
    (tmp_path / "slow").unlink()
    before = len(_launched(launches))

    assert run_experiment(grid(1, 2, 3))["p"].params == {"x": 3}

    assert _launched(launches)[before] == "3 0 0"


def test_a_failure_streak_that_ends_on_the_last_trial_publishes_the_winner(
    tmp_path: Path,
) -> None:
    """An abort with no trial left to stop would only withhold the one result that can win."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "worse.py",
        f"""
        import json, sys
        from pathlib import Path

        log = Path({str(launches)!r})
        seen = len(log.read_text()) if log.exists() else 0
        with log.open("a") as handle:
            handle.write("x")
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        out.write_text(json.dumps({{"loss": seen}}))
        """,
    )
    space = {"x": {"type": "categorical", "choices": [1, 2, 3, 4, 5, 6]}}
    experiment = _experiment(tmp_path, trainer, "grid", 6, search_space=space)
    metric = experiment.metric.model_copy(update={"max": 0.5})
    experiment = experiment.model_copy(update={"metric": metric})

    assert [run_experiment(experiment)["p"].metric for _ in range(2)] == [0.0, 0.0]

    assert len(launches.read_text()) == 6


def test_a_failure_streak_waits_for_a_trial_that_still_runs(tmp_path: Path) -> None:
    """A parallel trial still training when the others reach the limit can win."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "slow.py",
        f"""
        import json, sys, time
        from pathlib import Path

        log = Path({str(launches)!r})
        first = not log.exists()
        with log.open("a") as handle:
            handle.write("run\\n")
        if first:
            # Let the two others launch and fail.
            while len(log.read_text().splitlines()) < 3:
                time.sleep(0.02)
            time.sleep(0.5)
        if not first:
            sys.exit(1)
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        out.write_text(json.dumps({{"loss": 0.5}}))
        """,
    )
    experiment = _experiment(
        tmp_path, trainer, "parallel-grid", 3, n_jobs=2, max_consecutive_failures=2
    )

    for _ in range(2):
        assert run_experiment(experiment)["p"].metric == 0.5

    assert len(_launched(launches)) == 3


def test_the_failure_limit_still_aborts_a_phase_with_values_untried(tmp_path: Path) -> None:
    """The limit is there to stop a broken phase before it spends the rest of its search."""
    trainer, launches = _trainer(tmp_path, *_CELLS["grid"], always=True)
    experiment = _experiment(tmp_path, trainer, "grid", 3, max_consecutive_failures=2)

    with pytest.raises(PhaseTrialsFailedError, match="max_consecutive_failures="):
        run_experiment(experiment)

    assert len(_launched(launches)) == 2


@pytest.mark.parametrize("twice", ["2 0 2", "3 0 2"])
def test_a_changed_goal_keeps_the_retries_that_completed_a_groups_members(
    tmp_path: Path, twice: str
) -> None:
    """A changed goal keeps both trials of a retried member, also when the retry crashed too, so ``n_trials`` has no slot for a new group or a third try."""
    trainer, launches = _trainer(tmp_path, "1 0 2", "2 0 2", "3 0 2", "4 0 2", twice)
    shape = {
        "sampler": {"type": "random", "seed": 0},
        "repeats": {"key": "seed", "values": [1, 2]},
        "search_space": {"x": {"type": "int", "low": 1, "high": 4}},
    }

    def tune(n_trials: int, goal: str = "minimize") -> Experiment:
        return _experiment(tmp_path, trainer, "grid", n_trials, goal=goal, **shape)

    with contextlib.suppress(PhaseSweepError):
        run_experiment(tune(5))
    run_experiment(tune(6))
    measured = addressed_phase_study(tune(6)).get_trials(states=[TrialState.COMPLETE])
    before = _launched(launches)
    assert len(before) == 6

    winner = run_experiment(tune(6, "maximize"))["p"]

    assert _launched(launches) == before
    kept = addressed_phase_study(tune(6, "maximize")).get_trials(states=[TrialState.COMPLETE])
    assert sorted(trial.value for trial in kept) == sorted(trial.value for trial in measured)
    assert winner.params["x"] in {trial.params["x"] for trial in kept}


def test_a_lowered_target_names_no_raise_once_every_repeat_was_measured(tmp_path: Path) -> None:
    """Every repeat of both values finished, then the target is lowered to one group and a bound leaves out both. No raise launches a trial, so the refusals of the dry run and the run name none, and ``status`` reads on."""
    trainer, launches = _trainer(tmp_path)
    shape = {
        "sampler": {"type": "random", "seed": 0},
        "repeats": {"key": "seed", "values": [1, 2]},
        "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
    }
    run_experiment(_experiment(tmp_path, trainer, "grid", 4, **shape))
    lowered = _experiment(tmp_path, trainer, "grid", 2, **shape)
    bounded = lowered.model_copy(update={"metric": lowered.metric.model_copy(update={"max": 0.5})})

    for dry_run in (True, False):
        with pytest.raises(ReplayWithoutFeasibleTrialError) as refused:
            run_experiment(bounded, dry_run=dry_run)
        assert "n_trials" not in str(refused.value)

    assert inspect_status(bounded, validate_ledger(bounded)).refusals.keys() == {"p"}
    assert len(_launched(launches)) == 4


def test_a_key_restored_after_a_repeats_retry_gives_the_trial_back_to_no_member(
    tmp_path: Path,
) -> None:
    """One of two repeat groups left out the key that the config read for a while, which retried that member. Back at the first key five trials are spent, and the sixth holds no whole group."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        score = {"loss": launch, "alt": launch}
        if launch == 2:
            del score["alt"]
        out.write_text(json.dumps(score))
        """,
    )

    def tune(key: str, n_trials: int) -> Experiment:
        shape: JsonObject = {
            "sampler": {"type": "random", "seed": 1},
            "repeats": {"key": "seed", "values": [1, 2]},
            "search_space": {"x": {"type": "float", "low": 1, "high": 9}},
        }
        tuned = _experiment(tmp_path, trainer, "grid", n_trials, **shape)
        return tuned.model_copy(update={"metric": json_key_metric(key)})

    first = run_experiment(tune("loss", 4))["p"]
    run_experiment(tune("alt", 5))
    assert len(_launched(launches)) == 5

    assert run_experiment(tune("loss", 6))["p"].metric == first.metric
    assert len(_launched(launches)) == 5


def test_a_changed_reading_launches_nothing_for_a_crash_its_retry_made_good(tmp_path: Path) -> None:
    """Both values crashed and one was retried, which spent ``n_trials``. A gate added afterwards leaves no trial to retry the other one with."""
    trainer, launches = _trainer(tmp_path, "1 0 0", "2 0 0")
    space: JsonObject = {"x": {"type": "categorical", "choices": [1, 2]}}
    first = _experiment(tmp_path, trainer, "grid", 3, search_space=space)
    winner = run_experiment(first)["p"]
    before = _launched(launches)
    assert len(before) == 3

    gate: JsonObject = {"type": "required_file", "path": "r.json"}
    gated = _experiment(tmp_path, trainer, "grid", 3, search_space=space, gates=[gate])

    assert run_experiment(gated)["p"].attempt_id == winner.attempt_id
    assert _launched(launches) == before


def test_a_kept_retry_with_a_result_takes_a_slot_beside_a_value_that_always_crashes(
    tmp_path: Path,
) -> None:
    """The gate failed x=3 twice, and the retry rewrote the file of the first try, so only the retry's result is left once the gate goes. It is read although x=1, which crashed both times, was retried too."""
    trainer, launches = _trainer(tmp_path, "1 0 0", always=True)
    gate: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "min": 0.5}
    for target in (3, 5):
        gated = _experiment(tmp_path, trainer, "grid", target, gates=[gate])
        assert run_experiment(gated)["p"].params == {"x": 2}
    before = _launched(launches)
    assert sorted(before) == ["1 0 0", "1 0 0", "2 0 0", "3 0 0", "3 0 0"]

    assert run_experiment(_experiment(tmp_path, trainer, "grid", 5))["p"].params == {"x": 3}

    assert _launched(launches) == before
