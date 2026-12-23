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
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import sampler_warnings
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    TrialTargetRefusedError,
)
from phasesweep.engine.state import ATTEMPT_ID_ATTR, _finished_trials
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.models import LogRegexExtractor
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
    write_trainer,
)
from tests.plan_helpers import plan_lines, plan_text, plan_total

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


@pytest.mark.parametrize("persistent", [True, False], ids=["recorded", "in-memory"])
@pytest.mark.parametrize("shape", list(_SHAPES))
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
    planned = f"would launch {len(cells)} trial{'s' * (len(cells) > 1)}"
    retries = f"budget allows up to {min(12 - len(cells), 4 * len(cells))} additional reruns"
    assert f"p  {planned}" in plan_lines(caplog)
    assert f"p  {retries} if trials fail" in plan_lines(caplog)
    warning = f"above its {len(cells)} distinct trial{'s' * (len(cells) > 1)}; the extra trials only retry failures."
    assert plan_text(caplog).count(warning) == 1

    winner = run_experiment(experiment)["p"]

    assert Counter(_launched(launches)) == Counter([*cells, cells[0]])
    if not persistent:
        return
    finished = len(cells) + 1
    caplog.clear()
    run_experiment(experiment, dry_run=True)
    assert f"p  nothing to run, {finished} trials already finished" in plan_lines(caplog)
    assert run_experiment(experiment)["p"].metric == winner.metric
    assert len(_launched(launches)) == finished


@pytest.mark.parametrize("persistent", [True, False], ids=["recorded", "in-memory"])
@pytest.mark.parametrize(("limit", "retries"), [(None, 4), (1, 0)], ids=["default", "one"])
def test_a_repeated_failure_stops_at_the_failure_limit_under_a_high_target(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    persistent: bool,
    limit: int | None,
    retries: int,
) -> None:
    """A trainer that always fails ends the phase at ``max_consecutive_failures``, and the dry run bounds its launches by that limit, not by ``n_trials``."""
    trainer, launches = _trainer(tmp_path, *_CELLS["fixed"], always=True)
    fields: JsonObject = {} if limit is None else {"max_consecutive_failures": limit}
    experiment = _experiment(tmp_path, trainer, "fixed", 50, persistent=persistent, **fields)
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    assert plan_total(caplog) == "would launch 1 trial across 1 phase"
    allowed = f"p  budget allows up to {retries} additional reruns if trials fail"
    assert (allowed in plan_lines(caplog)) == (retries > 0)
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(experiment)

    assert len(_launched(launches)) == 1 + retries


@pytest.mark.parametrize(
    ("child", "cells", "trained"),
    [
        pytest.param(
            {"search_space": {"y": {"type": "int", "low": 1, "high": 2}}},
            2,
            ["3 1 0", "3 2 0"],
            id="grid",
        ),
        pytest.param(
            {"search_space": {"y": {"type": "int", "low": 0, "high": 1}}},
            2,
            ["3 1 0"],
            id="grid-taking-one",
        ),
        pytest.param({"search_space": {}, "fixed_overrides": {"y": 1}}, 1, ["3 1 0"], id="fixed"),
    ],
)
def test_a_child_runs_on_under_a_new_parent_winner_after_its_target_was_raised_for_a_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child: JsonObject,
    cells: int,
    trained: list[str],
) -> None:
    """The child's new study has no failure to retry, so the raise lapses and it trains its cells."""
    trainer, launches = _trainer(tmp_path, "2 1 0")
    config = tmp_path / "sweep.yaml"

    def run(parent_cells: int, n_trials: int) -> int:
        experiment = parent_child_experiment(
            tmp_path,
            trainer,
            parent={
                "n_trials": parent_cells,
                "search_space": {"x": {"type": "int", "low": 1, "high": parent_cells}},
            },
            child={**child, "n_trials": n_trials},
        )
        write_experiment_config(config, experiment)
        return invoke_cli_boundary(["run", str(config)], monkeypatch)

    run(2, cells)
    assert _launched(launches).count("2 1 0") == 1
    assert run(2, cells + 1) == 0
    assert _launched(launches).count("2 1 0") == 2
    before = len(_launched(launches))

    assert run(3, cells + 1) == 0

    assert sorted(_launched(launches)[before:]) == ["3 0 0", *trained]
    assert run(3, cells + 1) == 0
    assert len(_launched(launches)) == before + 1 + len(trained)


@pytest.mark.parametrize("shape", ["grid", "fixed"])
def test_an_interrupted_trial_under_a_high_target_reruns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """The rerun of an interrupted trial measures its draw, so no spare trial repeats it."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, shape, 12)
    with monkeypatch.context() as patch:
        patch.setattr(phase_ops, "servicing_shutdown_signal", lambda: signal.SIGINT)
        with pytest.raises(PhaseSweepShutdown):
            run_experiment(experiment)
    assert not _launched(launches)

    run_experiment(experiment)

    assert sorted(_launched(launches)) == _CELLS[shape]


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
    assert "p  budget allows up to 5 additional reruns if trials fail" in plan_lines(caplog)
    run_experiment(experiment)

    assert sorted(_launched(launches)) == ["1 0 0", "2 0 0", "3 0 0", "4 0 0"]


def test_a_partial_result_whose_every_cell_the_new_reading_measured_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deadline cut the retry of a cell one reading failed. Another reading measures every cell, so nothing of its target is left and its result is no partial one."""
    started, launches = tmp_path / "started", tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=float)
        args, _ = parser.parse_known_args()
        with Path({str(launches)!r}).open("a") as log:
            print(args.x, file=log)
        launch = len(Path({str(launches)!r}).read_text().splitlines())
        if launch == 4:
            {announce_start(started)}
            time.sleep(60)
        print(f"loss={{args.x}}")
        if launch != 3:
            print(f"acc={{args.x}}")
        """,
    )
    phase = Phase.model_validate(
        {
            "name": "p",
            "gpu_policy": "none",
            "n_trials": 4,
            "allow_incomplete_on_timeout": True,
            "timeout_seconds_per_phase": 600,
            **_GRID,
        }
    )

    def reading(key: str) -> Experiment:
        # Each attempt keeps its own stream, so the retry in its cell's directory replaces nothing.
        pattern = rf"{key}=(?P<value>[0-9.]+)"
        metric = Metric(extractor=LogRegexExtractor(type="log_regex", pattern=pattern))
        return make_experiment(persistent=tmp_path, trainer=trainer, metric=metric, phases=[phase])

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=started)
    completion = run_experiment(reading("acc"))["p"].completion
    assert killed_while_training(cut)
    assert (completion["incomplete"], completion["finished_trials"]) == (True, 3)

    winner = run_experiment(reading("loss"))["p"]

    assert not winner.completion["incomplete"]
    assert len(_launched(launches)) == 4
    rows = [addressed_phase_study(reading(key)).trials[:3] for key in ("acc", "loss")]
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows[1]] == [
        row.user_attrs[ATTEMPT_ID_ATTR] for row in rows[0]
    ]


@pytest.mark.parametrize(
    ("n_trials", "fields", "warns"),
    [
        pytest.param(3, _SHAPES["grid"], False, id="whole-grid"),
        pytest.param(4, _SHAPES["grid"], True, id="grid"),
        pytest.param(4, _SHAPES["repeat-grid"], False, id="whole-repeat-grid"),
        pytest.param(1, _SHAPES["fixed"], False, id="one-fixed"),
        pytest.param(2, _SHAPES["fixed"], True, id="fixed"),
        pytest.param(
            7,
            {**_SHAPES["repeat-grid"], "sampler": {"type": "random", "seed": 0}},
            False,
            id="random-groups",
        ),
    ],
)
def test_only_a_target_above_a_bounded_phases_draws_warns(
    n_trials: int, fields: JsonObject, warns: bool
) -> None:
    """A seeded random phase draws a new repeat group as ``n_trials`` grows, so its remainder is no mistake to point at."""
    phase = Phase.model_validate({"name": "p", "n_trials": n_trials, **fields})
    assert any("only retry failures" in text for text in sampler_warnings(phase)) is warns


@pytest.mark.parametrize("persistent", [True, False], ids=["recorded", "in-memory"])
@pytest.mark.parametrize("shape", ["grid", "parallel-grid", "repeat-grid"])
def test_a_value_that_always_fails_ends_its_retries_and_keeps_the_phases_winner(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, shape: str, persistent: bool
) -> None:
    """With every value tried and a winner in hand, the failure limit saves only retries, so it never withholds the results."""
    cells = _CELLS[shape]
    trainer, launches = _trainer(tmp_path, cells[0], always=True)
    experiment = _experiment(tmp_path, trainer, shape, 40, persistent=persistent)

    winner = run_experiment(experiment)["p"]

    counts = Counter(_launched(launches))
    assert winner.metric == min((float(cell.split()[0]) - 3) ** 2 for cell in cells[1:])
    assert {cell: counts[cell] for cell in cells[1:]} == dict.fromkeys(cells[1:], 1)
    # Other running retries finish, so a parallel phase can pass the limit by one per other job.
    assert 4 <= counts[cells[0]] <= 5 + experiment.phases[0].n_jobs
    assert "max_consecutive_failures=5 ended the retries" in caplog.text


def test_an_ended_phase_replays_and_a_raise_starts_another_round_of_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The dry run, ``status`` and a replay read the phase as complete, and a raise of either key retries the failure again."""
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
    assert plan_total(caplog).startswith("would launch 0 trials")
    config = write_experiment_config(tmp_path / "sweep.yaml", ended)
    capsys.readouterr()
    assert invoke_cli_boundary(["status", str(config)], monkeypatch) == 0
    assert f"n_trials: {first}\n" in capsys.readouterr().out

    assert [run(20, 3), run(first, 3), run(21, 3), run(21, 5)] == [0, 0, 3, 5]


def test_a_grid_that_grows_after_its_retries_ended_trains_the_new_value(tmp_path: Path) -> None:
    """The limit ended retries, not the search, and a retry it left queued neither blocks the new value nor hides its value's failure."""
    trainer, launches = _trainer(tmp_path, "1 0 0", "2 0 0", always=True)

    def grid(*choices: int) -> Experiment:
        space = {"x": {"type": "categorical", "choices": list(choices)}}
        return _experiment(
            tmp_path, trainer, "grid", 20, max_consecutive_failures=3, search_space=space
        )

    run_experiment(grid(1, 2, 3))
    before = len(_launched(launches))
    grown = grid(1, 2, 3, 4)

    winner = run_experiment(grown)["p"]
    trained = _launched(launches)[before:]

    assert winner.params == {"x": 3} and trained.count("4 0 0") == 1
    assert winner.confound is not None
    assert winner.confound["checks"]["survivorship"]["detail"]["failed"] == 2
    run_experiment(grown)
    assert len(_launched(launches)) == before + len(trained)


def test_a_child_whose_retries_ended_says_that_nothing_beat_its_parent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The phase is complete, so its winner is compared with the parent's as in a finished search."""
    trainer, _ = _trainer(tmp_path, "3 2 0", always=True)
    space = {"y": {"type": "categorical", "choices": [0, 1, 2]}}
    parent = _experiment(tmp_path, trainer, "grid", 3)
    child = Phase.model_validate(
        {
            "name": "q",
            "gpu_policy": "none",
            "inherits": ["p"],
            "sampler": {"type": "grid"},
            "n_trials": 10,
            "search_space": space,
        }
    )
    experiment = parent.model_copy(update={"phases": [*parent.phases, child]})

    assert run_experiment(experiment)["q"].params == {"y": 0}

    assert "no trial beat the inherited y at the trainer's default" in caplog.text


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


@pytest.mark.parametrize(
    "stopped", [False, True], ids=["straight-on", "stopped-in-its-first-trial"]
)
def test_a_value_added_later_trains_before_the_retries_an_earlier_run_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped: bool
) -> None:
    """Leftover retries would reach the limit again before the new value trains, also when a first try of it was cut short."""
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
    if stopped:
        (tmp_path / "slow").write_text("8 0 0")
        limited = grown.phases[0].model_copy(update={"timeout_seconds_per_phase": 60.0})
        cut = cut_trial_at_phase_deadline(monkeypatch, started=tmp_path / "started")
        with pytest.raises(PhaseTimeoutError):
            run_experiment(grown.model_copy(update={"phases": [limited]}))
        assert killed_while_training(cut)
        (tmp_path / "slow").unlink()

    assert run_experiment(grown)["p"].params == {"x": 3}

    assert _launched(launches)[before : before + 1 + stopped] == ["8 0 0"] * (1 + stopped)


@pytest.mark.parametrize("taken", [False, True], ids=["trained", "taken-from-the-parent"])
def test_an_added_value_needs_no_trials_for_the_retries_an_earlier_run_left(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, taken: bool
) -> None:
    """Leftover retries wait for the added value, so the target needs one more trial than were spent, not one more for each retry."""
    trainer, launches = _trainer(tmp_path, "3 1 0", "3 2 0", always=True)
    parent = _experiment(tmp_path, trainer, "grid", 3, fixed_overrides={"y": 0})
    added = 0 if taken else 5

    def chain(n_trials: int, *choices: int) -> Experiment:
        child = Phase.model_validate(
            {
                "name": "q",
                "gpu_policy": "none",
                "inherits": ["p"],
                "sampler": {"type": "grid"},
                "n_trials": n_trials,
                "max_consecutive_failures": 3,
                "search_space": {"y": {"type": "categorical", "choices": list(choices)}},
            }
        )
        return parent.model_copy(update={"phases": [*parent.phases, child]})

    run_experiment(chain(30, 1, 2, 4))
    before = _launched(launches)
    spent = sum(launch.startswith("3 ") for launch in before) - 1
    grown = chain(spent + 1, 1, 2, 4, added)
    caplog.set_level(logging.INFO)
    run_experiment(grown, dry_run=True)
    assert "rerun" not in plan_total(caplog)

    winner = run_experiment(grown)["q"]

    assert _launched(launches)[len(before) :] == ([] if taken else ["3 5 0"])
    assert winner.params == {"y": 0 if taken else 4}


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


def test_a_crash_beside_results_outside_a_bound_names_the_target_that_retries_it(
    tmp_path: Path,
) -> None:
    """The value without a result may be the one that passes, so the refusal names the target that trains it again, not a corrected bound."""
    trainer, _ = _trainer(tmp_path, "3 0 0")
    experiment = _experiment(tmp_path, trainer, "grid", 3)
    metric = experiment.metric.model_copy(update={"max": 0.5})
    bounded = experiment.model_copy(update={"metric": metric})

    with pytest.raises(NoFeasibleTrialError) as refused:
        run_experiment(bounded)

    assert "1 of 3 trials failed and 2 were outside the metric bounds" in str(refused.value)
    assert str(refused.value).endswith("It runs again once phases[p].n_trials is at least 4.")
    raised = bounded.phases[0].model_copy(update={"n_trials": 4})
    assert run_experiment(bounded.model_copy(update={"phases": [raised]}))["p"].params == {"x": 3}


@pytest.mark.parametrize("n_trials", [5, 6])
def test_a_grid_grown_past_its_retries_names_the_one_target_that_covers_it(
    tmp_path: Path, n_trials: int
) -> None:
    """The limit ended the retries below the old ``n_trials``, so only the finished trials and the new value count."""
    trainer, _ = _trainer(tmp_path, "1 0 0", always=True)
    run_experiment(_experiment(tmp_path, trainer, "grid", 20, max_consecutive_failures=4))
    space = {"x": {"type": "categorical", "choices": [1, 2, 3, 4]}}

    def grown(target: int) -> Experiment:
        return _experiment(
            tmp_path, trainer, "grid", target, max_consecutive_failures=4, search_space=space
        )

    finished = len(_finished_trials(addressed_phase_study(grown(20)).trials))
    with pytest.raises(TrialTargetRefusedError, match=f"it needs at least {finished + 1}\\.$"):
        run_experiment(grown(n_trials))
    run_experiment(grown(finished + 1))


def test_bounds_tightened_past_every_result_leave_the_failed_value_to_the_named_target(
    tmp_path: Path,
) -> None:
    """The streak of a value that always fails stops the phase again once no other value can win, and the target the refusal names trains only that value."""
    trainer, launches = _trainer(tmp_path, "1 0 0", always=True)
    experiment = _experiment(tmp_path, trainer, "grid", 20, max_consecutive_failures=3)
    run_experiment(experiment)
    before = _launched(launches)
    metric = experiment.metric.model_copy(update={"max": -1.0})

    def bounded(n_trials: int) -> Experiment:
        phase = experiment.phases[0].model_copy(update={"n_trials": n_trials})
        return experiment.model_copy(update={"metric": metric, "phases": [phase]})

    with pytest.raises(PhaseAbortRefusedError, match=r"phases\[p\]\.n_trials is at least 21\.$"):
        run_experiment(bounded(20))
    assert _launched(launches) == before

    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(bounded(21))
    assert set(_launched(launches)[len(before) :]) == {"1 0 0"}


def test_a_changed_reading_keeps_what_a_second_round_of_retries_found(tmp_path: Path) -> None:
    """The first round ended the retries it had, so a study that reads the trials again still reaches the later success."""
    trainer, launches = _trainer(tmp_path, "3 0 0", always=True)

    def run(n_trials: int, **fields: JsonValue) -> JsonObject:
        experiment = _experiment(tmp_path, trainer, "grid", n_trials, **fields)
        return run_experiment(experiment)["p"].params

    assert run(20) == {"x": 2}
    _trainer(tmp_path)
    assert run(21) == {"x": 3}
    before = _launched(launches)

    assert run(21, gates=[{"type": "required_file", "path": "stdout.log"}]) == {"x": 3}

    assert _launched(launches) == before


def test_a_limit_lowered_after_stopping_the_retries_publishes_the_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit is judged as the config has it now, with the same answer as one that ended the retries as they ran."""
    trainer, launches = _trainer(tmp_path, "1 0 0", always=True)
    with monkeypatch.context() as patch:
        patch.setattr(
            phase_ops,
            "servicing_shutdown_signal",
            lambda: signal.SIGINT if len(_launched(launches)) >= 5 else None,
        )
        with pytest.raises(PhaseSweepShutdown):
            run_experiment(_experiment(tmp_path, trainer, "grid", 20))
    stopped = _launched(launches)
    lowered = _experiment(tmp_path, trainer, "grid", 20, max_consecutive_failures=2)

    assert run_experiment(lowered)["p"].params == {"x": 3}

    assert _launched(launches) == stopped


@pytest.mark.parametrize(
    "search",
    [
        {
            "sampler": {"type": "grid"},
            "search_space": {"x": {"type": "categorical", "choices": [1, 2, 3, 4, 5, 6]}},
        },
        {
            "sampler": {"type": "random", "seed": 1},
            "search_space": {"x": {"type": "float", "low": 1, "high": 6}},
        },
    ],
    ids=["grid", "random"],
)
def test_a_failure_streak_that_ends_on_the_last_trial_publishes_the_winner(
    tmp_path: Path, search: JsonObject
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
    experiment = _experiment(tmp_path, trainer, "grid", 6, **search)
    metric = experiment.metric.model_copy(update={"max": 0.5})
    experiment = experiment.model_copy(update={"metric": metric})

    assert [run_experiment(experiment)["p"].metric for _ in range(2)] == [0.0, 0.0]

    assert len(launches.read_text()) == 6


@pytest.mark.parametrize("last_one_works", [True, False], ids=["works", "fails"])
def test_a_failure_streak_waits_for_a_trial_that_still_runs(
    tmp_path: Path, last_one_works: bool
) -> None:
    """A parallel trial still training when the others reach the limit can win, and only its own failure leaves the phase without a result."""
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
        if not first or not {last_one_works!r}:
            sys.exit(1)
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        out.write_text(json.dumps({{"loss": 0.5}}))
        """,
    )
    experiment = _experiment(
        tmp_path, trainer, "parallel-grid", 3, n_jobs=2, max_consecutive_failures=2
    )

    for _ in range(2):
        if last_one_works:
            assert run_experiment(experiment)["p"].metric == 0.5
        else:
            with pytest.raises(PhaseSweepError):
                run_experiment(experiment)

    assert len(_launched(launches)) == 3


@pytest.mark.parametrize(
    "failing", [("1 0 0", "2 0 0", "3 0 0"), ()], ids=["nothing-wins", "untried"]
)
def test_the_failure_limit_still_aborts_a_phase_without_a_winner_or_with_values_untried(
    tmp_path: Path, failing: tuple[str, ...]
) -> None:
    """The limit is there to stop a broken phase before it spends the rest of its search."""
    trainer, launches = _trainer(tmp_path, *(failing or ("1 0 0", "2 0 0")), always=True)
    experiment = _experiment(
        tmp_path, trainer, "grid", 9, max_consecutive_failures=5 if failing else 1
    )

    with pytest.raises(PhaseTrialsFailedError, match="max_consecutive_failures="):
        run_experiment(experiment)

    assert len(_launched(launches)) == (5 if failing else len(set(_launched(launches))))


@pytest.mark.parametrize("twice", ["", "1 0 2", "2 0 2", "3 0 2"])
def test_a_changed_goal_keeps_the_retries_that_completed_a_groups_members(
    tmp_path: Path, twice: str
) -> None:
    """A kept retry left out would leave its slot to a new group, and one that failed again, taken too early, would launch a third before the results still to be placed."""
    trainer, launches = _trainer(tmp_path, "1 0 2", "2 0 2", "3 0 2", twice)
    shape = {
        "sampler": {"type": "random", "seed": 0},
        "repeats": {"key": "seed", "values": [1, 2]},
        "search_space": {"x": {"type": "int", "low": 1, "high": 3}},
    }

    def tune(n_trials: int, goal: str = "minimize") -> Experiment:
        return _experiment(tmp_path, trainer, "grid", n_trials, goal=goal, **shape)

    with contextlib.suppress(PhaseSweepError):
        run_experiment(tune(5))
    run_experiment(tune(6))
    measured = addressed_phase_study(tune(6)).get_trials(states=[TrialState.COMPLETE])
    before = _launched(launches)
    assert (len(before), len(measured)) == (6, 3 if twice in before else 4)

    winner = run_experiment(tune(6, "maximize"))["p"]

    assert _launched(launches) == before
    kept = addressed_phase_study(tune(6, "maximize")).get_trials(states=[TrialState.COMPLETE])
    assert sorted(trial.value for trial in kept) == sorted(trial.value for trial in measured)
    assert winner.params["x"] in {trial.params["x"] for trial in kept}


def test_the_launch_count_leaves_out_every_retry_the_run_reads_later(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Kept retries lift the target only once the run places them after its first launch, so counting them against the target before that went below zero."""
    trainer, launches = _trainer(tmp_path, "3 1 0", always=True)
    parent = _experiment(tmp_path, trainer, "grid", 3, fixed_overrides={"y": 0})

    def chain(*gates: JsonObject) -> Experiment:
        child = Phase.model_validate(
            {
                "name": "q",
                "gpu_policy": "none",
                "inherits": ["p"],
                "sampler": {"type": "grid"},
                "n_trials": 10,
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
                "gates": list(gates),
            }
        )
        return parent.model_copy(update={"phases": [*parent.phases, child]})

    run_experiment(chain())
    gated = chain({"type": "required_file", "path": "stdout.log"})
    before = len(_launched(launches))
    caplog.set_level(logging.INFO)
    run_experiment(gated, dry_run=True)
    assert (
        "q  would launch 1 to 6 trials, depending on the re-read results and any trial failures"
    ) in plan_lines(caplog)
    caplog.clear()

    run_experiment(gated)

    assert _launched(launches)[before:] == ["3 0 0"]
    assert any("q  1 trial to run" in message for message in caplog.messages)
