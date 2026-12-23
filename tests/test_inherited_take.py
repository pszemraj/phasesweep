"""A child draw that would train its inherited winner's configuration again takes the winner's measurement instead."""

from __future__ import annotations

import csv
import itertools
import json
import logging
import math
import os
import re
import signal
import subprocess
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest
import yaml

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine import phase as phase_ops
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import PhaseTimeoutError
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase, validate_ledger
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import inspect_status, read_result, read_winners
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_DIR_ATTR,
    Winner,
)
from phasesweep.engine.taking import lent_attempts
from phasesweep.engine.trial import _environment_identity
from phasesweep.errors import PhaseSweepError
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.redaction import status_payload
from phasesweep.mcp.snapshots import run_result_snapshot
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    console_script,
    count_launches,
    cut_trial_at_phase_deadline,
    held_run,
    invoke_cli,
    invoke_cli_boundary,
    json_key_metric,
    killed_while_training,
    make_experiment,
    run_log_text,
    write_counting_trainer,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.conftest import parent_child_experiment as _experiment
from tests.conftest import parent_child_phases as _phases
from tests.conftest import write_xy_trainer as _trainer
from tests.plan_helpers import plan_lines, plan_total
from tests.tracking_helpers import switchable_wandb

pytestmark = pytest.mark.integration

#: Repeats shared by a parent and a child, so the child's start is the parent's measurement.
_REPEATS: JsonObject = {"repeats": {"key": "seed", "values": [1, 2]}}
#: Gates every launch of the xy trainer passes.
_FILE: JsonObject = {"type": "required_file", "path": "r.json"}
_BOUND: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 100.0}
#: A parent gated on both, whose child need not repeat its gates to take its winner.
_GATED: JsonObject = {"gates": [_FILE, _BOUND]}


def _studies(experiment: Experiment, phase: str = "c") -> tuple[optuna.Study, ...]:
    """Read every study of a phase from the experiment's ledger, oldest first."""
    assert experiment.resolved_storage is not None
    storage = _resolve_storage(experiment.resolved_storage)
    return studies_of_phase(storage, experiment.experiment, phase)


def _taken(study: optuna.Study, lender: str = "p") -> list[optuna.trial.FrozenTrial]:
    """Return a study's rows whose directory is under the lending phase."""
    return [
        row
        for row in study.get_trials(deepcopy=False)
        if Path(str(row.user_attrs.get(TRIAL_DIR_ATTR))).parent.name == lender
    ]


def _interrupt_after_take(experiment: Experiment) -> None:
    """Interrupt the child once its adoption took the row, before it launches anything."""
    original = phase_ops.adopt_kept_attempts

    def adopt(config: Experiment, adopting: Phase, *args: object, **kwargs: object) -> object:
        adoption = original(config, adopting, *args, **kwargs)
        if adopting.name == "c":
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        return adoption

    with patch.object(phase_ops, "adopt_kept_attempts", adopt), pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment)


def _lender_attempts(winner: Winner) -> set[str | None]:
    """Name the attempts a winner stands on: its group's members, or its own."""
    if winner.repeats is None:
        return {winner.attempt_id}
    return {member["attempt_id"] for member in winner.repeats["members"]}


def _mcp_phases(experiment: Experiment) -> dict[object, JsonObject]:
    """Read each phase's entry of the MCP status payload, by phase name."""
    phases = status_payload(
        "srv",
        run_result_snapshot(
            read_result(experiment)[0], [], represented_config_fingerprint=None
        ).status,
        {"run_id": "run-1"},
        tracking_delivery=None,
        result_source="current_shared_study",
        elapsed_seconds=None,
    )["phases"]
    assert isinstance(phases, list)
    return {item["phase"]: item for item in phases if isinstance(item, dict)}


def test_the_starter_trains_three_trials_and_takes_the_depth_winner_at_its_base_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The packaged starter trains two depths and one learning rate; its base rate's row is the depth winner's, with the depth winner's value and directory."""
    config = tmp_path / "starter.yaml"
    assert invoke_cli_boundary(["init", "-o", str(config)], monkeypatch) == 0
    text = config.read_text(encoding="utf-8")
    assert "phasesweep-fake-train" in text
    config.write_text(
        text.replace("phasesweep-fake-train", str(console_script("phasesweep-fake-train"))),
        encoding="utf-8",
    )
    experiment = load_experiment(config)

    winners = run_experiment(experiment)

    assert len(list(_experiment_dir(experiment).glob("*/trial_*"))) == 3
    (study,) = _studies(experiment, "learning_rate")
    (taken,) = _taken(study, "depth")
    depth = winners["depth"]
    assert taken.params == {"optimizer.lr": 0.0001}
    assert (taken.value, taken.user_attrs[ATTEMPT_ID_ATTR]) == (depth.metric, depth.attempt_id)
    assert taken.user_attrs[TRIAL_DIR_ATTR].endswith(f"depth/{Path(str(depth.trial_dir)).name}")


def _stop_at_take(number: int) -> AbstractContextManager[object]:
    """Shut the run down as it is about to write its ``number``-th take to the ledger, counted from one."""
    write = reread_ops._write_adopted
    calls = itertools.count(1)

    def stop(
        study: optuna.Study, phase: Phase, step: reread_ops.Adopt, *, launch_follows: bool
    ) -> None:
        if step.candidate.lent and next(calls) == number:
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        write(study, phase, step, launch_follows=launch_follows)

    return patch.object(reread_ops, "_write_adopted", stop)


def test_the_take_is_the_first_row_and_only_the_other_cell_trains(tmp_path: Path) -> None:
    """A child grid takes its starting cell before anything launches, so only the other cell trains; the phase's opening line and its count of this run's attempts name that one launch."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer)

    winners = run_experiment(experiment)

    assert count_launches(launches) == 4
    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert (taken.number, taken.params) == (0, {"y": 0})
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    rows = study.get_trials(deepcopy=False)
    assert [row.params for row in rows] == [{"y": 0}, {"y": 1}]
    assert "c  1 trial to run" in run_log_text(experiment)
    payload = inspect_status(experiment, validate_ledger(experiment)).payload["phases"]
    assert isinstance(payload, list)
    (child,) = [item for item in payload if isinstance(item, dict) and item["name"] == "c"]
    generation_trials = child["generation_trials"]
    assert isinstance(generation_trials, dict)
    assert generation_trials == {"COMPLETE": 1}


@pytest.mark.parametrize("after", [(0, 1, 2), (0, 1, 2, 3)], ids=["same-grid", "grown-grid"])
def test_a_stop_right_after_a_take_keeps_it_and_trains_every_other_cell_once(
    tmp_path: Path, after: tuple[int, ...]
) -> None:
    """The taken row survives a stop before the first launch. The next run trains each remaining cell once, those a grown grid adds included."""
    trainer, launches = _trainer(tmp_path)

    def grid(choices: tuple[int, ...]) -> Experiment:
        child: JsonObject = {
            "n_trials": len(choices),
            "search_space": {"y": {"type": "categorical", "choices": list(choices)}},
        }
        return _experiment(tmp_path, trainer, child=child)

    _interrupt_after_take(grid((0, 1, 2)))
    assert count_launches(launches) == 3

    winners = run_experiment(grid(after))

    (study,) = _studies(grid(after))
    rows = study.get_trials(deepcopy=False)
    assert sorted(row.params["y"] for row in rows) == list(after)
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    assert count_launches(launches) == 3 + len(after) - 1


def test_a_partial_grid_widened_after_its_take_draws_the_open_trials_from_the_wider_grid(
    tmp_path: Path,
) -> None:
    """The child stops with its take alone and its grid then widens under the same target. The trials still to run are drawn from the wider grid, so they reach the added cells."""
    trainer, launches = _trainer(tmp_path)

    def grid(high: int) -> Experiment:
        child: JsonObject = {
            "n_trials": 3,
            "allow_partial_grid": True,
            "search_space": {"y": {"type": "int", "low": 0, "high": high}},
        }
        return _experiment(tmp_path, trainer, child=child)

    _interrupt_after_take(grid(2))
    run_experiment(grid(40))

    (study,) = _studies(grid(40))
    taken, *trained = [row.params["y"] for row in study.get_trials(deepcopy=False)]
    assert taken == 0
    assert len(trained) == 2 and max(trained) > 2
    assert count_launches(launches) == 3 + 2


def _stderr_shape(captured: str) -> list[str]:
    """Replace each progress line's clock with a placeholder, so lines compare exactly."""
    return [re.sub(r"^\d\d:\d\d:\d\d", "##:##:##", line) for line in captured.splitlines()]


def _wide_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep progress lines on one row and paths off the invoking HOME."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_a_take_reads_as_a_take_on_every_surface_and_a_phase_without_one_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fresh run says in the child's opening line, its own trial line, the closing headline and phase line, the trial table and its heading, trials.csv and the MCP status which trial a parent's winner filled; the parent, which took nothing, shows none of it."""
    _wide_terminal(tmp_path, monkeypatch)
    trainer, _ = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shape = _stderr_shape(capsys.readouterr().err)
    assert "##:##:##  p  3 trials to run, 1 at a time" in shape
    assert "##:##:##  c  1 trial to run, 1 at a time, 1 taken from p" in shape
    assert "##:##:##  c  trial 0  COMPLETE  loss 0.25  1/2  y=0  taken from p trial 1" in shape
    (headline,) = [line for line in shape if line.startswith("Finished in ")]
    assert re.fullmatch(
        r"Finished in \d+\.\ds: 2 phases, 5 trials \(1 taken from a parent's winner\), "
        r"0 from a previous run",
        headline,
    )
    assert "  p  3 complete" in shape
    assert "  c  2 complete, 1 of them taken from a parent's winner" in shape
    log = run_log_text(experiment)
    assert re.search(
        r"Run finished: experiment \w+, pid \d+, 2 phases, "
        r"5 trials \(1 taken from a parent's winner\), 0 from a previous run, ",
        log,
    )

    shown = invoke_cli(["status", str(config), "--trials"]).output
    assert "p: 3 of 3 trials, loss (lower is better)" in shown
    assert "c: 2 of 2 trials (1 taken from p), loss (lower is better)" in shown
    assert re.search(r"\b0\s+0\.25\s+0\s+COMPLETE\s+\S+\s+p trial 1$", shown, re.MULTILINE)
    assert re.search(r"\btrial\s+loss\s+y\s+state\s+time\s+taken from$", shown, re.MULTILINE)
    assert shown.count("taken from") == 2
    root = _experiment_dir(experiment)
    taken_csv = list(csv.DictReader((root / "c" / "trials.csv").open(encoding="utf-8")))
    assert {row["number"]: row["taken_from"] for row in taken_csv} == {"0": "p trial 1", "1": ""}
    assert "taken_from" not in (root / "p" / "trials.csv").read_text(encoding="utf-8")

    by_phase = _mcp_phases(experiment)
    assert {
        name: (
            item["taken_trials"],
            item["attempts_this_run"],
            item["finished_trials_this_run"],
            item["finished_trials_before_run"],
            item["target_already_satisfied"],
        )
        for name, item in by_phase.items()
    } == {"p": (0, 3, 3, 0, False), "c": (1, 1, 1, 0, False)}


def test_a_child_that_only_takes_names_its_new_study_and_its_trial_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the parent's new winner starts a new child study that one take fills, the dry run and the run both say why the study is new, and the run lists the ``trials.csv`` it wrote without a launch."""
    _wide_terminal(tmp_path, monkeypatch)
    trainer, launches = _trainer(tmp_path)
    child: JsonObject = {
        "n_trials": 1,
        "search_space": {"y": {"type": "categorical", "choices": [0]}},
    }

    def experiment(*xs: int, parent_only: bool = False) -> Experiment:
        parent: JsonObject = {
            "n_trials": len(xs),
            "search_space": {"x": {"type": "categorical", "choices": list(xs)}},
        }
        return _experiment(tmp_path, trainer, parent=parent, child=child, parent_only=parent_only)

    run_experiment(experiment(0, 1))
    grown = experiment(0, 1, 2)
    run_experiment(experiment(0, 1, 2, parent_only=True))
    config = write_experiment_config(tmp_path / "exp.yaml", grown)
    capsys.readouterr()
    note = "inherits x: 2, so it starts a new study; the earlier study keeps its 1 trial."

    assert note in invoke_cli(["run", str(config), "--dry-run"]).output
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shown = capsys.readouterr().err
    assert f"  c  {note}" in shown
    assert "/c/trials.csv" in shown.partition("\nWritten\n")[2]
    assert count_launches(launches) == 3


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "resumed"])
def test_a_take_prints_after_the_phase_start_line_that_counts_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resumed: bool,
) -> None:
    """A child prints its opening line, then the take's trial line, then its launch; also on a run resumed after a stop just before the take was written."""
    _wide_terminal(tmp_path, monkeypatch)
    trainer, _ = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, child={"sampler": {"type": "grid", "seed": 1}})
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    if resumed:
        with _stop_at_take(1), pytest.raises(PhaseSweepShutdown):
            run_experiment(experiment)
        (stopped,) = _studies(experiment)
        assert not stopped.get_trials(deepcopy=False)
        capsys.readouterr()

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    child = [
        line for line in _stderr_shape(capsys.readouterr().err) if line.startswith("##:##:##  c  ")
    ]
    assert child[:3] == [
        "##:##:##  c  1 trial to run, 1 at a time, 1 taken from p",
        "##:##:##  c  trial 0  COMPLETE  loss 0.25  1/2  y=0  taken from p trial 1",
        "##:##:##  c  trial 1  RUNNING  y=1",
    ]
    assert child[3].startswith("##:##:##  c  trial 1  COMPLETE  loss 1.25  ")


def test_mcp_status_counts_a_run_whose_only_work_was_a_take_apart_from_earlier_trials(
    tmp_path: Path,
) -> None:
    """After a run of the parent alone, a child whose one cell is the take trains nothing: MCP counts that trial as taken, none as finished before the run or in it, and says no trial needed training."""
    trainer, launches = _trainer(tmp_path)
    child: JsonObject = {
        "n_trials": 1,
        "search_space": {"y": {"type": "categorical", "choices": [0]}},
    }
    run_experiment(_experiment(tmp_path, trainer, child=child, parent_only=True))
    experiment = _experiment(tmp_path, trainer, child=child)
    run_experiment(experiment)
    assert count_launches(launches) == 3

    item = _mcp_phases(experiment)["c"]
    assert (
        item["finished_trials_total"],
        item["finished_trials_before_run"],
        item["finished_trials_this_run"],
        item["taken_trials"],
        item["target_already_satisfied"],
    ) == (1, 0, 0, 1, True)


def test_a_phase_that_takes_nothing_prints_no_take_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child whose sampler cannot take keeps today's opening line, headline, table and csv."""
    _wide_terminal(tmp_path, monkeypatch)
    trainer, _ = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, child={"sampler": {"type": "tpe", "seed": 0}})
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    err = capsys.readouterr().err
    shape = _stderr_shape(err)
    assert "##:##:##  c  2 trials to run, 1 at a time" in shape
    assert re.search(r"Finished in \d+\.\ds: 2 phases, 5 trials, 0 from a previous run", err)
    assert "taken" not in err
    assert "taken" not in invoke_cli(["status", str(config), "--trials"]).output
    assert "taken_from" not in (_experiment_dir(experiment) / "c" / "trials.csv").read_text(
        encoding="utf-8"
    )
    assert "taken_trials" not in invoke_cli(["status", str(config)]).output


def test_a_parent_only_stage_then_the_full_config_counts_the_take_apart_from_the_previous_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The take keeps the parent's generation, so after a run of the parent alone it is counted as taken and not as a trial from a previous run; only the replayed parent's three are."""
    _wide_terminal(tmp_path, monkeypatch)
    trainer, _ = _trainer(tmp_path)
    parent_config = write_experiment_config(
        tmp_path / "parent.yaml", _experiment(tmp_path, trainer, parent_only=True)
    )
    config = write_experiment_config(tmp_path / "exp.yaml", _experiment(tmp_path, trainer))
    assert invoke_cli_boundary(["run", str(parent_config)], monkeypatch) == 0
    capsys.readouterr()

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shape = _stderr_shape(capsys.readouterr().err)
    assert (
        "##:##:##  p  nothing to run, 3 trials already finished, replaying the recorded result"
        in shape
    )
    assert "##:##:##  c  1 trial to run, 1 at a time, 1 taken from p" in shape
    (headline,) = [line for line in shape if line.startswith("Finished in ")]
    assert re.fullmatch(
        r"Finished in \d+\.\ds: 2 phases, 5 trials \(1 taken from a parent's winner\), "
        r"3 from a previous run",
        headline,
    )


def test_a_taken_cell_that_wins_the_child_publishes_and_carries(tmp_path: Path) -> None:
    """The taken cell wins the child; its publication names the parent's directory, show-winners resolves it, and a run from the child verifies the carried parent winner and the child's own."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    winners = run_experiment(experiment)

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert winners["c"].trial_dir == winners["p"].trial_dir
    assert str(winners["c"].trial_dir).startswith("p/")
    # The child's winner is the parent's own row, so it is not compared with itself.
    advisory = (
        "no trial beat the configuration it inherited: the winner, loss 0.25, is p winner "
        f"trial {winners['p'].trial_number}, taken at y=0 instead of training it again"
    )
    assert winners["c"].advisory_facts == (advisory,)
    shown = invoke_cli(["show-winners", str(config)]).output
    assert advisory in shown.replace("\n  ", " ")
    assert str(_experiment_dir(experiment) / str(winners["c"].trial_dir)) in shown
    carried = run_experiment(experiment, from_phase="c")
    assert carried["c"].attempt_id == winners["c"].attempt_id
    assert count_launches(launches) == 4


@pytest.mark.parametrize("child_gates", [[], [_BOUND]], ids=["ungated-child", "strict-subset"])
def test_a_child_whose_gates_are_among_its_parents_takes_publishes_and_carries(
    tmp_path: Path, child_gates: list[JsonObject]
) -> None:
    """A gated parent lends to a child with none of its gates or only some: the taken row records a verdict for each of the child's gates alone, the taken cell wins and publishes them, show-winners reads them, and a run from the child verifies it without training."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, parent=_GATED, child={"gates": child_gates})

    winners = run_experiment(experiment)

    assert count_launches(launches) == 4
    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    verdicts = json.loads(str(taken.user_attrs[GATES_ATTR]))
    assert [verdict["type"] for verdict in verdicts] == [gate["type"] for gate in child_gates]
    assert [gate["type"] for gate in winners["p"].gates] == ["required_file", "json_scalar_bound"]
    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert winners["c"].gates == verdicts
    shown = {phase.name: phase.winner for phase in read_winners(experiment).phases}
    assert shown["c"] is not None
    assert shown["c"].gates_passed is (True if child_gates else None)
    carried = run_experiment(experiment, from_phase="c")
    assert carried["c"].attempt_id == winners["c"].attempt_id
    assert count_launches(launches) == 4


@pytest.mark.parametrize("child_values", [[1, 2], [2, 1]], ids=["same-order", "reordered"])
def test_each_repeat_member_fills_the_slot_its_own_repeat_value_owns(
    tmp_path: Path, child_values: list[int]
) -> None:
    """Every member of the parent's winning group is taken by the child draw at its own repeat value, whatever order the child lists the values in, so the taken group is complete and no member sits in another value's slot."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(
        tmp_path,
        trainer,
        trainer_config={"y": 0, "seed": "{trial_id}"},
        parent={**_REPEATS, "n_trials": 6},
        child={
            "repeats": {"key": "seed", "values": child_values},
            "n_trials": 4,
        },
    )

    winners = run_experiment(experiment)

    (study,) = _studies(experiment)
    taken = _taken(study)
    lent = {
        row.user_attrs[ATTEMPT_ID_ATTR]: row.params["seed"]
        for row in _studies(experiment, "p")[0].get_trials(deepcopy=False)
    }
    assert {row.user_attrs[ATTEMPT_ID_ATTR] for row in taken} == _lender_attempts(winners["p"])
    assert all(row.params["seed"] == lent[row.user_attrs[ATTEMPT_ID_ATTR]] for row in taken)
    assert sorted(row.params["seed"] for row in taken) == [1, 2]
    assert all(row.params["y"] == 0 for row in taken)
    assert count_launches(launches) == 6 + 4 - 2
    # The child's winning group is the taken one, so its advisory says so.
    assert winners["c"].advisory_facts == (
        "no trial beat the configuration it inherited: the winner, "
        f"loss {winners['p'].metric:g}, is p winner trial {winners['p'].trial_number}, "
        "taken at y=0 instead of training it again",
    )


_IF_SELECTED = (
    "c  a draw at y=0 would take p's winner instead of training it, if the run selects the values p "
    "trained with"
)


@pytest.mark.parametrize(
    ("child", "verdict", "note"),
    [
        ({}, "c  would launch 1 trial and take 1 from p's winner", None),
        (
            {
                "n_trials": 2,
                "allow_partial_grid": True,
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
            },
            "c  would launch 1 trial and take 1 from p's winner",
            None,
        ),
        (
            {"search_space": {"y": {"type": "categorical", "choices": [1, 2]}}},
            "c  would launch 2 trials",
            None,
        ),
        ({"sampler": {"type": "tpe", "seed": 0}}, "c  would launch 2 trials", None),
        ({"fixed_overrides": {"x": 1}}, "c  would launch 2 trials", _IF_SELECTED),
        ({"fixed_overrides": {"x": 2}}, "c  would launch 2 trials", _IF_SELECTED),
        ({"fixed_overrides": {"x": 4}}, "c  would launch 2 trials", _IF_SELECTED),
    ],
    ids=["full-grid", "partial-grid", "start-not-searched", "tpe", "fixes-1", "fixes-2", "fixes-4"],
)
def test_a_dry_run_before_the_parent_runs_counts_a_certain_take(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    child: JsonObject,
    verdict: str,
    note: str | None,
) -> None:
    """Before a parent with gates the child lacks runs, a grid's take is certain and counted, also when the grid is partial. A phase that cannot draw the parent's configuration, or whose sampler never takes, says nothing. One that fixes the key the parent searches keeps its count at any value, since which one the parent selects is unknown, and says what the take depends on."""
    trainer, _ = _trainer(tmp_path)
    caplog.set_level(logging.INFO)

    run_experiment(_experiment(tmp_path, trainer, parent=_GATED, child=child), dry_run=True)

    lines = plan_lines(caplog)
    assert verdict in lines
    assert [line for line in lines if "would take" in line] == ([] if note is None else [note])
    assert ("take 1 from a parent's winner" in plan_total(caplog)) == ("and take 1" in verdict)


def test_a_dry_run_of_a_new_sweep_counts_a_child_whose_only_cell_is_taken(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A child grid holds only the configuration it inherits, so it takes its parent's winner and launches nothing. A dry run before the first run says so instead of finding the child without a result."""
    trainer, launches = _trainer(tmp_path)
    only: JsonObject = {
        "n_trials": 1,
        "search_space": {"y": {"type": "categorical", "choices": [0]}},
    }
    experiment = _experiment(tmp_path, trainer, child=only)

    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)

    assert "c  would take 1 trial from p's winner and launch none" in plan_lines(caplog)
    run_experiment(experiment)
    assert count_launches(launches) == 3


@pytest.mark.parametrize(
    ("baseline", "draw"),
    [
        (0.3, 0.3),
        (0.1 + 0.2, 0.3),
        (math.nextafter(0.4, 1), 0.4),
        (0.3001, None),
    ],
    ids=["exact", "arithmetic", "endpoint", "off-grid"],
)
def test_an_inherited_float_matches_its_stepped_draw(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    baseline: float,
    draw: float | None,
) -> None:
    """Preview and execution agree on roundoff. A take keeps the sampler's float and the parent's original measurement through a re-read."""
    trainer, launches = _trainer(tmp_path)

    def config(key: str = "loss") -> Experiment:
        return _experiment(
            tmp_path,
            trainer,
            trainer_config={"y": baseline},
            parent={"n_trials": 1, "search_space": {"x": {"type": "categorical", "choices": [2]}}},
            child={
                "n_trials": 3,
                "sampler": {"type": "grid", "seed": 0},
                "search_space": {"y": {"type": "float", "low": 0.2, "high": 0.4, "step": 0.1}},
            },
            key=key,
        )

    experiment = config()
    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)
    total = plan_total(caplog)
    expected = 4 if draw is None else 3
    assert f"would launch {expected - count_launches(launches)} trials" in total
    if draw is None:
        assert "would take" not in caplog.text
        assert f"does not contain {baseline}" in caplog.text
    else:
        assert "does not contain" not in caplog.text
    winners = run_experiment(experiment)
    assert count_launches(launches) == expected
    assert float(launches.read_text().splitlines()[0].split()[1]) == baseline
    (study,) = _studies(experiment)
    if draw is None:
        assert not _taken(study)
        return
    (taken,) = _taken(study)
    assert taken.params == {"y": draw}
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    run_experiment(config("loss2"))
    assert count_launches(launches) == expected


def test_a_dry_run_counts_no_take_from_a_parent_that_launches_under_another_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wandb_worker_sdk: Callable[[str], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only the parent has a W&B gate, which sets ``WANDB_PROJECT`` itself, while the child tracks the listed one. The child cannot take the parent's winner, so the dry run counts every trainer the run launches."""
    switchable_wandb(wandb_worker_sdk, tmp_path)
    monkeypatch.setenv("WANDB_PROJECT", "p")
    trainer, launches = _trainer(tmp_path)
    gate: JsonObject = {
        "type": "wandb_summary_required",
        "base_url": "http://localhost",
        "entity": "e",
        "project": "p",
        "keys": ["x"],
        "poll_seconds": 0.05,
    }
    experiment = _experiment(
        tmp_path,
        trainer,
        parent={"gates": [gate]},
        execution=ExecutionContext(inherit_env=["WANDB_PROJECT"]),
    )
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    lines = plan_lines(caplog)
    total = plan_total(caplog)
    run_experiment(experiment)

    assert "c  would launch 2 trials" in lines
    assert f"would launch {count_launches(launches)} trials across 2 phases" in total
    assert not any("would take" in line for line in lines) and "take" not in total


@pytest.mark.parametrize(
    ("child", "verdict", "total"),
    [
        (
            {},
            "c  would launch 1 trial and take 1 from p's winner",
            "would launch 1 trial across 1 phase (1 other phase replays) "
            "and take 1 from a parent's winner",
        ),
        (
            {"n_trials": 1, "search_space": {"y": {"type": "categorical", "choices": [0]}}},
            "c  would take 1 trial from p's winner and launch none",
            "would launch 0 trials across 0 phases (1 other phase replays) "
            "and take 1 from a parent's winner",
        ),
    ],
    ids=["launch-and-take", "take-only"],
)
def test_a_dry_run_after_the_parent_alone_ran_takes_without_refusing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    child: JsonObject,
    verdict: str,
    total: str,
) -> None:
    """After a run of the parent alone, which has gates the child lacks, a dry run of both phases replays the parent and counts the child's take, refusing nothing; the run then launches only what the dry run counted."""
    trainer, launches = _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, parent=_GATED, parent_only=True))
    experiment = _experiment(tmp_path, trainer, parent=_GATED, child=child)
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)

    verdicts = [line for line in plan_lines(caplog) if "study:" not in line]
    assert verdicts[:2] == [
        "p  target met (3 of 3 trials recorded): would replay its existing result",
        verdict,
    ]
    assert plan_total(caplog) == total
    assert count_launches(launches) == 3
    winners = run_experiment(experiment)
    assert count_launches(launches) == 3 + experiment.phase("c").n_trials - 1
    (study,) = _studies(experiment)
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in _taken(study)] == [winners["p"].attempt_id]


def test_a_dry_run_says_what_a_take_beside_a_second_unrun_parent_depends_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The child combines the parent's winner with another phase's selection. Its draw is the parent's configuration only if that phase keeps the base value, so the dry run counts both cells and names the condition. The run selects that value and takes one of them."""
    trainer, launches = _trainer(tmp_path)
    built = _experiment(tmp_path, trainer, trainer_config={"y": 0, "z": 0})
    parent, child = built.phases
    other = Phase.model_validate(
        {
            **parent.model_dump(exclude_unset=True),
            "name": "q",
            "n_trials": 1,
            "search_space": {"z": {"type": "categorical", "choices": [0]}},
        }
    )
    combined = child.model_copy(update={"inherits": ["p", "q"]})
    experiment = built.model_copy(update={"phases": [parent, other, combined]})
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)

    lines = plan_lines(caplog)
    assert "c  would launch 2 trials" in lines
    assert [line for line in lines if "would take" in line] == [_IF_SELECTED]
    winners = run_experiment(experiment)
    assert count_launches(launches) == 3 + 1 + 1
    assert winners["c"].attempt_id == winners["p"].attempt_id


@pytest.mark.parametrize("together", [True, False])
def test_a_grid_grown_to_its_start_takes_that_cell_under_a_changed_metric(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, together: bool
) -> None:
    """The inherited start value joins a child's grid whose other cells are trained, and the metric changes in the same edit or a later one. The new reading's study starts with that cell, so nothing trains, and the dry run counts the take although the parent has yet to be re-read."""
    trainer, launches = _trainer(tmp_path)
    parent: JsonObject = {"search_space": {}, "fixed_overrides": {"x": 2}, "n_trials": 1}

    def experiment(key: str, choices: list[int]) -> Experiment:
        space: JsonObject = {"y": {"type": "categorical", "choices": [*choices]}}
        child: JsonObject = {"search_space": space, "n_trials": len(choices)}
        return _experiment(tmp_path, trainer, key=key, parent=parent, child=child)

    run_experiment(experiment("loss", [1, 2]))
    if not together:
        run_experiment(experiment("loss", [1, 2, 0]))
    caplog.set_level(logging.INFO)

    run_experiment(experiment("loss2", [1, 2, 0]), dry_run=True)

    assert "c  would take 1 trial from p's winner and launch none (2 already finished)" in (
        plan_lines(caplog)
    )
    run_experiment(experiment("loss2", [1, 2, 0]))
    assert count_launches(launches) == 3


def test_a_dry_run_judges_a_take_by_the_environment_the_phase_trained_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every trial ran under one value of a tracked variable, and a new metric is then read from a shell with another. Nothing trains, so the run refuses nothing and the child takes its parent's re-read winner; the dry run says what the take depends on and refuses nothing either."""
    trainer, launches = _trainer(tmp_path)
    parent: JsonObject = {"search_space": {}, "fixed_overrides": {"x": 2}, "n_trials": 1}

    def experiment(key: str) -> Experiment:
        tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])
        return _experiment(tmp_path, trainer, key=key, parent=parent, execution=tracked)

    monkeypatch.setenv("TAKE_PROBE", "a")
    run_experiment(experiment("loss"))
    monkeypatch.setenv("TAKE_PROBE", "b")

    with caplog.at_level(logging.INFO):
        run_experiment(experiment("loss2"), dry_run=True)
    run_experiment(experiment("loss2"))

    assert (
        "c  a draw at y=0 would take p's winner instead of training it, "
        "if it ran under this trainer environment"
    ) in plan_lines(caplog)
    assert count_launches(launches) == 1 + 1


def test_a_dry_run_promises_no_take_from_a_parent_measured_in_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The parent trained under another value of a tracked variable and only re-reads for a new metric, so its winner is unknown to the dry run and lends nothing. The dry run counts both cells, says what a take depends on, and the run launches both."""
    trainer, launches = _trainer(tmp_path)

    def experiment(key: str, *, parent_only: bool = False) -> Experiment:
        return _experiment(
            tmp_path,
            trainer,
            key=key,
            parent_only=parent_only,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )

    monkeypatch.setenv("TAKE_PROBE", "a")
    run_experiment(experiment("loss", parent_only=True))
    monkeypatch.setenv("TAKE_PROBE", "b")
    caplog.set_level(logging.INFO)

    run_experiment(experiment("loss2"), dry_run=True)

    lines = plan_lines(caplog)
    assert "c  would launch 2 trials" in lines
    (note,) = [line for line in lines if "would take" in line]
    assert note == (
        "c  a draw at y=0 would take p's winner instead of training it, if it ran under this "
        "trainer environment"
    )
    before = count_launches(launches)
    run_experiment(experiment("loss2"))
    assert count_launches(launches) == before + 2


@pytest.mark.parametrize("inherits", [["c"], ["p", "c"]], ids=["child", "parent-and-child"])
def test_a_grandchild_takes_the_row_its_parent_took(tmp_path: Path, inherits: list[str]) -> None:
    """The child's winner is the parent's, and the grandchild's start is that same configuration: it takes the one measurement once, from the directory the parent trained in, whether it inherits the child alone or both phases that hold it."""
    trainer, launches = _trainer(tmp_path)
    phases = [
        *_phases(None, None),
        Phase.model_validate(
            {
                "name": "g",
                "inherits": inherits,
                "n_trials": 2,
                "gpu_policy": "none",
                "sampler": {"type": "grid"},
                "search_space": {"z": {"type": "categorical", "choices": [0, 1]}},
            }
        ),
    ]
    base = _experiment(tmp_path, trainer, trainer_config={"y": 0, "z": 0})
    experiment = base.model_copy(update={"phases": phases})

    winners = run_experiment(experiment)

    assert count_launches(launches) == 3 + 1 + 1
    (study,) = _studies(experiment, "g")
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["c"].attempt_id == winners["p"].attempt_id
    before = count_launches(launches)
    assert run_experiment(experiment)["g"].metric == winners["g"].metric
    assert count_launches(launches) == before


def test_a_dry_run_counts_a_take_whose_trainer_phase_was_renamed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After the parent is renamed, the child still holds the row the old name trained. A new phase after the child takes that row, and the dry run counts one launch, as the run makes."""
    trainer, launches = _trainer(tmp_path)
    base = _experiment(tmp_path, trainer, trainer_config={"y": 0, "z": 0})
    first = run_experiment(base)
    parent, child = base.phases
    renamed = [
        parent.model_copy(update={"name": "q"}),
        child.model_copy(update={"inherits": ["q"]}),
    ]
    run_experiment(base.model_copy(update={"phases": renamed}))
    added = Phase.model_validate(
        {
            "name": "g",
            "inherits": ["c"],
            "n_trials": 2,
            "gpu_policy": "none",
            "sampler": {"type": "grid"},
            "search_space": {"z": {"type": "categorical", "choices": [0, 1]}},
        }
    )
    grown = base.model_copy(update={"phases": [*renamed, added]})
    before = count_launches(launches)
    caplog.set_level(logging.INFO)
    caplog.clear()

    run_experiment(grown, dry_run=True)

    assert plan_total(caplog).startswith("would launch 1 trial across 1 phase")
    assert run_experiment(grown)["c"].attempt_id == first["p"].attempt_id
    assert count_launches(launches) == before + 1
    (row,) = _taken(_studies(grown, "g")[0])
    assert row.user_attrs[TAKEN_FROM_ATTR] == {"phase": "p", "trial": first["p"].trial_number}


def test_pruning_without_an_interrupted_child_keeps_the_directory_it_took(tmp_path: Path) -> None:
    """A child can take a row before it has a saved config and still need it after a parent-only prune."""
    trainer, launches = _trainer(tmp_path)
    parent: JsonObject = {
        "n_trials": 3,
        "search_space": {"x": {"type": "categorical", "choices": [1, 2, 5]}},
    }
    alone = _experiment(tmp_path, trainer, parent=parent, parent_only=True)
    assert run_experiment(alone)["p"].params == {"x": 2}
    chain = _experiment(tmp_path, trainer, parent=parent, child={"fixed_overrides": {"x": 1}})
    # A lower bound rules out x=2, so the parent selects the child's fixed x=1.
    bounded = chain.model_copy(update={"metric": chain.metric.model_copy(update={"min": 0.7})})
    _interrupt_after_take(bounded)
    (taken,) = _taken(_studies(chain)[0])
    config = write_experiment_config(tmp_path / "parent.yaml", alone)
    invoke_cli(["prune", str(config), "--confirm"])
    assert Path(taken.user_attrs[TRIAL_DIR_ATTR]).is_dir()
    assert len(list((_experiment_dir(chain) / "p").glob("trial_*"))) == 2
    assert run_experiment(chain)["c"].attempt_id == taken.user_attrs[ATTEMPT_ID_ATTR]
    assert count_launches(launches) == 4


def test_a_shutdown_between_two_repeat_members_takes_the_other_on_the_next_run(
    tmp_path: Path,
) -> None:
    """A shutdown right after the first member of the parent's winning group is taken leaves that row; the next run takes the second member in its own slot and trains neither, and the whole group then lends nothing more."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(
        tmp_path,
        trainer,
        parent={**_REPEATS, "n_trials": 6},
        child={**_REPEATS, "n_trials": 4},
    )
    with _stop_at_take(2), pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment)
    (stopped,) = _studies(experiment)
    assert len(_taken(stopped)) == 1

    winners = run_experiment(experiment)

    assert count_launches(launches) == 6 + 4 - 2
    (study,) = _studies(experiment)
    rows = study.get_trials(deepcopy=False)
    assert len(rows) == 4
    taken = _taken(study)
    assert {row.user_attrs[ATTEMPT_ID_ATTR] for row in taken} == _lender_attempts(winners["p"])
    assert sorted(row.params["seed"] for row in taken) == [1, 2]
    lending = lent_attempts(
        experiment,
        experiment.phase("c"),
        winners,
        lambda name: _studies(experiment, name),
        _environment_identity(experiment, "c", require_wandb_online=False),
    )
    assert lending is not None
    assert reread_ops.kept_attempts(experiment, experiment.phase("c"), study, (), lending)[0] == []


def _improving_trainer(tmp_path: Path) -> Path:
    """Write a better score on each successive trial and a separate value a child can gate on."""
    return write_trainer(
        tmp_path,
        """
        import json, os
        from pathlib import Path
        loss = 1 / (1 + int(os.environ["PHASESWEEP_TRIAL_ID"]))
        directory = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        (directory / "r.json").write_text(json.dumps({"loss": loss}))
        (directory / "other.json").write_text(json.dumps({"size": 1}))
        """,
    )


def test_a_group_taken_across_two_parent_winners_reports_both_scores(tmp_path: Path) -> None:
    """A stop between takes and a better parent group leave the child with one member of each."""
    trainer = _improving_trainer(tmp_path)

    def experiment(target: int) -> Experiment:
        return _experiment(
            tmp_path,
            trainer,
            parent={
                **_REPEATS,
                "search_space": {"x": {"type": "categorical", "choices": [2]}},
                "sampler": {"type": "random", "seed": 0},
                "n_trials": target,
            },
            child={
                **_REPEATS,
                "search_space": {"y": {"type": "categorical", "choices": [0]}},
                "n_trials": 2,
            },
        )

    with _stop_at_take(2), pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment(2))
    resumed = experiment(4)
    winners = run_experiment(resumed)
    parent, child = winners["p"], winners["c"]
    assert len(_lender_attempts(parent) & _lender_attempts(child)) == 1
    assert child.metric == 0.625
    expected = (
        "winner loss 0.625 is that configuration measured again, p winner trial 3 measured 0.291667"
    )
    assert expected in child.advisory_facts[0]
    _, views = read_result(resumed)
    assert expected in (views[-1].inherited_advisory or "")


def test_a_child_reports_what_happened_to_the_attempt_it_took(tmp_path: Path) -> None:
    """The parent's winner is the rerun of an interrupted trial, so the child whose winner is that attempt says so too: in ``show-winners`` and in the counts ``status`` and MCP read."""
    trainer, launches = _trainer(tmp_path, hold_x=2.0)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    with held_run(tmp_path, config):
        pass

    winners = run_experiment(experiment)

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert count_launches(launches) == 5
    parent, child = invoke_cli(["show-winners", str(config)]).output.split("=== c ===")
    assert "# interrupted: 1 of 3 results came from a rerun, the winner among them" in parent
    assert "# interrupted: 1 of 2 results came from a rerun, the winner among them" in child
    status = yaml.safe_load(invoke_cli(["status", str(config)]).output)
    assert [phase["interrupted_reruns"] for phase in status["phases"]] == [1, 1]


def test_a_take_from_an_earlier_winner_is_compared_with_the_parents_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repeated draw of the parent's configuration scores better and becomes its winner. The child inherits the same values, so it keeps the earlier winner it took and says what the new one measured instead of calling its own row that trial."""
    _wide_terminal(tmp_path, monkeypatch)
    trainer, _ = write_counting_trainer(tmp_path)

    def experiment(n_trials: int) -> Experiment:
        parent: JsonObject = {
            "n_trials": n_trials,
            "sampler": {"type": "random", "seed": 0},
            "search_space": {"x": {"type": "categorical", "choices": [2]}},
        }
        return _experiment(tmp_path, trainer, parent=parent)

    run_experiment(experiment(1))
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(2))
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    assert (
        "no trial beat the configuration it inherited: winner loss 1 is that configuration "
        "measured again, p winner trial 1 measured 0.333333 at y=0" in capsys.readouterr().err
    )


def test_an_interrupted_child_launch_reruns_alone_beside_the_take(tmp_path: Path) -> None:
    """SIGINT while the child trains its other cell keeps the take; the next run launches only that cell again and refuses nothing."""
    trainer, launches = _trainer(tmp_path, hold_y=1.0)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    with held_run(tmp_path, config) as command:
        pass
    interrupted = count_launches(launches)
    assert interrupted == 4

    rerun = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "COLUMNS": "500", "HOME": str(tmp_path / "home")},
    )

    assert rerun.returncode == 0, rerun.stderr
    assert count_launches(launches) == interrupted + 1
    (study,) = _studies(experiment)
    assert len(_taken(study)) == 1
    shape = _stderr_shape(rerun.stderr)
    assert "##:##:##  c  1 trial to run, 1 of them a rerun, 1 at a time, 1 taken from p" in shape
    (headline,) = [line for line in shape if line.startswith("Finished in ")]
    # The parent's three trials are from the earlier run; the take is counted as taken, not earlier.
    assert re.fullmatch(
        r"Finished in \d+\.\ds: 2 phases, 5 trials \(1 taken from a parent's winner\), "
        r"3 from a previous run",
        headline,
    )


@pytest.mark.parametrize(
    ("passthrough", "takes"), [(False, False), (True, True)], ids=["tracked", "passed-through"]
)
def test_a_changed_environment_between_stages_trains_the_cell_without_refusing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passthrough: bool, takes: bool
) -> None:
    """A tracked variable that changed since the parent trained makes the child train its starting cell, with no refusal; a change to a passed-through variable alone still takes."""
    trainer, launches = _trainer(tmp_path)

    def stage(value: str, *, parent_only: bool) -> Experiment:
        # An inherited variable is tracked by the environment cohort but kept out of the study's
        # fingerprint, so the parent's study still replays when it changes.
        monkeypatch.setenv("TAKE_PROBE", value)
        execution = (
            ExecutionContext(passthrough_env=["TAKE_PROBE"])
            if passthrough
            else ExecutionContext(inherit_env=["TAKE_PROBE"])
        )
        return _experiment(tmp_path, trainer, parent_only=parent_only, execution=execution)

    run_experiment(stage("a", parent_only=True))
    experiment = stage("b", parent_only=False)

    run_experiment(experiment)

    (study,) = _studies(experiment)
    assert len(_taken(study)) == (1 if takes else 0)
    assert count_launches(launches) == 3 + (1 if takes else 2)


def test_a_dry_run_carries_a_known_take_into_the_next_phase(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A phase filled by a recorded winner hands the next phase that winner, so its preview knows the draws it takes."""
    trainer, launches = _trainer(tmp_path)
    base: JsonObject = {"y": 0, "z": 0}
    initial = _experiment(tmp_path, trainer, trainer_config=base, parent_only=True)
    parent = run_experiment(initial)["p"]
    child: JsonObject = {
        "n_trials": 1,
        "search_space": {"y": {"type": "categorical", "choices": [0]}},
    }
    chain = _experiment(tmp_path, trainer, trainer_config=base, child=child)
    grandchild = Phase.model_validate(
        {
            **chain.phase("c").model_dump(),
            "name": "g",
            "inherits": ["c"],
            "allow_partial_grid": True,
            "search_space": {"z": {"type": "categorical", "choices": [0, 1]}},
        }
    )
    chain = chain.model_copy(update={"phases": [*chain.phases, grandchild]})
    with caplog.at_level(logging.INFO):
        run_experiment(chain, dry_run=True)
    assert "g  would take 1 trial from c's winner and launch none" in plan_lines(caplog)
    assert not _studies(chain)
    assert run_experiment(chain)["g"].attempt_id == parent.attempt_id
    assert count_launches(launches) == 3


def test_a_dry_run_leaves_a_phase_open_whose_crash_an_inserted_parent_replaces(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The middle phase crashed at the base value, and a parent that trains exactly that configuration is inserted before it. The run takes the parent's result there, which changes the middle phase's winner and so what the last phase trains, and the dry run counts the take and leaves the last phase open."""
    trainer, launches = _trainer(tmp_path, fail_y=0)
    base: JsonObject = {"x": 2, "y": 0, "z": 0}
    parent: JsonObject = {"search_space": {}, "fixed_overrides": {"x": 2}, "n_trials": 1}
    chain = _experiment(tmp_path, trainer, trainer_config=base, parent=parent)
    middle = chain.phase("c")
    last = Phase.model_validate(
        {
            **middle.model_dump(),
            "name": "g",
            "inherits": ["c"],
            "search_space": {"z": {"type": "categorical", "choices": [0, 1]}},
        }
    )
    alone = [middle.model_copy(update={"inherits": []}), last]
    assert run_experiment(chain.model_copy(update={"phases": alone}))["c"].params == {"y": 1}
    _trainer(tmp_path)
    before = count_launches(launches)
    edited = chain.model_copy(update={"phases": [*chain.phases, last]})

    with caplog.at_level(logging.INFO):
        run_experiment(edited, dry_run=True)

    lines = plan_lines(caplog)
    assert "c  would take 1 trial from p's winner and launch none (1 already finished)" in lines
    assert "g  launch count unresolved" in lines
    assert run_experiment(edited)["c"].params == {"y": 0}
    assert count_launches(launches) - before == 2


@pytest.mark.parametrize("trained", [[], [1, 2]], ids=["new-grid", "grown-grid"])
def test_a_partial_grid_draws_the_cell_it_inherits_next(tmp_path: Path, trained: list[int]) -> None:
    """One more trial of a partial grid is the take, in a new study and in one whose grid gains the starting cell among others, so nothing launches for it."""
    trainer, launches = _trainer(tmp_path)

    def grid(choices: list[int], n_trials: int) -> Experiment:
        child: JsonObject = {
            "n_trials": n_trials,
            "allow_partial_grid": True,
            "search_space": {"y": {"type": "categorical", "choices": [*choices]}},
        }
        return _experiment(tmp_path, trainer, child=child)

    if trained:
        run_experiment(grid(trained, len(trained)))
    experiment = grid([*trained, 0, 3, 4], len(trained) + 1)
    run_experiment(experiment)

    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert (taken.number, taken.params) == (len(trained), {"y": 0})
    assert count_launches(launches) == 3 + len(trained)


def test_a_parent_lends_only_its_winner_not_its_failed_or_interrupted_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent with a failed trial and an interrupted attempt at the winning cell lends only the winner's attempt."""
    trainer, launches = _trainer(tmp_path, fail_x=1.0, hold_x=2.0)
    deadline: JsonObject = {"timeout_seconds_per_phase": 600}
    # The parent's grid draws x=4, then x=2 (trial 1), then x=1.
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=tmp_path / "started")
    with pytest.raises(PhaseTimeoutError):
        run_experiment(_experiment(tmp_path, trainer, parent=deadline, parent_only=True))
    assert killed_while_training(cut)
    experiment = _experiment(tmp_path, trainer, parent=deadline)

    winners = run_experiment(experiment)

    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    assert count_launches(launches) == 4 + 1


@pytest.mark.parametrize(
    "case",
    [
        "phase-in-command",
        "child-fixed-override",
        "child-gate-the-parent-lacks",
        "child-gate-with-other-bounds",
        "child-repeats",
        "trainer-default",
        "seeded-random",
        "tpe",
        "cmaes",
    ],
)
def test_no_take_when_the_child_differs_or_its_sampler_cannot_lend(
    tmp_path: Path, case: str
) -> None:
    """Each difference alone leaves the child training its starting cell, with no refusal: a command reading the phase, a fixed override that changes the input, a gate the parent lacks, the parent's gate with other bounds, other repeats, a searched key left to the trainer's default, and a sampler that is no grid, also when it draws that cell as the seeded random one does."""
    trainer, launches = _trainer(tmp_path)
    parent: JsonObject = {}
    child: JsonObject = {}
    trainer_config: JsonObject | None = None
    if case == "child-fixed-override":
        child = {"fixed_overrides": {"z": 1}}
    elif case == "child-gate-the-parent-lacks":
        parent, child = {"gates": [_FILE]}, {"gates": [_BOUND]}
    elif case == "child-gate-with-other-bounds":
        parent, child = {"gates": [_BOUND]}, {"gates": [{**_BOUND, "max": 50.0}]}
    elif case == "child-repeats":
        child = {**_REPEATS, "n_trials": 4}
    elif case == "trainer-default":
        trainer_config = {}
    elif case == "seeded-random":
        # Seed 0 draws y=0 first.
        child = {"sampler": {"type": "random", "seed": 0}}
    elif case == "tpe":
        child = {"sampler": {"type": "tpe", "seed": 0}}
    elif case == "cmaes":
        child = {
            "sampler": {"type": "cmaes", "seed": 0},
            "search_space": {"y": {"type": "float", "low": 0.0, "high": 1.0}},
        }
    experiment = _experiment(
        tmp_path,
        trainer,
        parent=parent,
        child=child,
        trainer_config=trainer_config,
        tag_phase=case == "phase-in-command",
    )

    run_experiment(experiment)

    (study,) = _studies(experiment)
    assert not _taken(study)
    assert count_launches(launches) == 3 + experiment.phase("c").n_trials


@pytest.mark.parametrize("shell", ["same", "other"])
def test_a_changed_metric_takes_the_parents_winner_as_the_parent_re_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    """A changed metric key re-reads the parent and gives the child the winner again under it, also from a shell where a tracked variable has another value, since nothing launches. The earlier study keeps the value it took."""
    trainer, launches = _trainer(tmp_path)
    tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])
    monkeypatch.setenv("TAKE_PROBE", "same")
    run_experiment(_experiment(tmp_path, trainer, execution=tracked))
    monkeypatch.setenv("TAKE_PROBE", shell)
    changed = _experiment(tmp_path, trainer, key="loss2", execution=tracked)

    winners = run_experiment(changed)

    assert count_launches(launches) == 4
    before, after = (_taken(study) for study in _studies(changed))
    assert [row.value for row in (*before, *after)] == [0.25, 0.5]
    assert {row.user_attrs[ATTEMPT_ID_ATTR] for row in (*before, *after)} == {
        winners["p"].attempt_id
    }


def test_a_gate_only_the_child_gains_trains_the_parents_configuration_once(tmp_path: Path) -> None:
    """The parent never tested the gate, so it lends the child's new study nothing: the child re-reads its own trials and trains that one configuration in its own directory. Its opening line counts that one launch, and no line claims other inherited values. The study that took the result keeps it, and dropping the gate returns to it without a launch."""
    trainer, launches = _trainer(tmp_path)
    child: JsonObject = {
        "n_trials": 3,
        "search_space": {"y": {"type": "categorical", "choices": [1, 2, 0]}},
    }
    plain = _experiment(tmp_path, trainer, child=child)
    first = run_experiment(plain)
    gated = _experiment(tmp_path, trainer, child={**child, "gates": [_FILE]})

    winners = run_experiment(gated)

    assert count_launches(launches) == 5 + 1
    log = run_log_text(gated)
    assert "c  1 trial to run" in log
    assert "starts a new study" not in log
    before, after = _studies(gated)
    assert (len(_taken(before)), len(_taken(after))) == (1, 0)
    assert winners["c"].params == first["c"].params
    assert str(winners["c"].trial_dir).startswith("c/")
    assert run_experiment(plain)["c"].attempt_id == first["c"].attempt_id
    assert count_launches(launches) == 5 + 1


def test_a_child_keeps_its_own_result_at_the_cell_its_parent_measured(tmp_path: Path) -> None:
    """The child trained its starting cell itself under a gate the parent lacks. Without the gate the parent's winner fits that cell too, but the child re-reads its own trial there and nothing launches."""
    trainer, launches = _trainer(tmp_path)
    own = run_experiment(_experiment(tmp_path, trainer, child={"gates": [_FILE]}))

    winners = run_experiment(_experiment(tmp_path, trainer))

    assert winners["c"].attempt_id == own["c"].attempt_id != winners["p"].attempt_id
    assert count_launches(launches) == 3 + 2


def test_a_childs_own_crash_does_not_keep_it_from_its_parents_result(tmp_path: Path) -> None:
    """The child's gate made it train its starting cell itself, and that trial crashed. A crash measured nothing, so without the gate the child takes the parent's result there instead of publishing a worse one."""
    trainer, launches = _trainer(tmp_path)
    parent = run_experiment(_experiment(tmp_path, trainer, parent_only=True))["p"]
    _trainer(tmp_path, fail_y=0)
    gated = run_experiment(_experiment(tmp_path, trainer, child={"gates": [_FILE]}))["c"]
    assert gated.params != {"y": 0}
    _trainer(tmp_path)

    winner = run_experiment(_experiment(tmp_path, trainer))["c"]

    assert winner.attempt_id == parent.attempt_id
    assert count_launches(launches) == 3 + 2


def test_a_childs_own_nan_does_not_keep_it_from_its_parents_result(tmp_path: Path) -> None:
    """The child's gate made it train its starting cell itself, and that trial diverged to NaN with exit code 0. Without the gate the child takes the parent's result there and selects it."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        loss = float("nan") if launch > 1 and args.y == 0 else args.y
        out.write_text(json.dumps({"loss": loss}))
        """,
    )
    one_cell: JsonObject = {"search_space": {"x": {"type": "categorical", "choices": [2]}}}
    parent: JsonObject = {**one_cell, "n_trials": 1}
    lent = run_experiment(_experiment(tmp_path, trainer, parent=parent, parent_only=True))["p"]
    gated = _experiment(tmp_path, trainer, parent=parent, child={"gates": [_FILE]})
    assert run_experiment(gated)["c"].params == {"y": 1}

    winner = run_experiment(_experiment(tmp_path, trainer, parent=parent))["c"]

    assert winner.attempt_id == lent.attempt_id
    assert count_launches(launches) == 1 + 2


@pytest.mark.parametrize("crashed", [1, 2])
@pytest.mark.parametrize("seeds", [[1, 2], [2, 1]], ids=["ascending", "descending"])
def test_a_child_takes_only_the_repeat_that_crashed_whatever_the_repeat_order(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, seeds: list[int], crashed: int
) -> None:
    """The child's gate made it train its parent's configuration itself, and one repeat crashed. Without the gate the child takes the parent's result for that repeat, keeps its own for the other and publishes that configuration. Nothing launches, and the dry run says so."""
    trainer, launches = _trainer(tmp_path)
    repeats: JsonObject = {"repeats": {"key": "seed", "values": seeds}}
    one_x: JsonObject = {"x": {"type": "categorical", "choices": [2]}}
    parent: JsonObject = {**repeats, "n_trials": 2, "search_space": one_x}
    child: JsonObject = {**repeats, "n_trials": 4}
    lent = run_experiment(_experiment(tmp_path, trainer, parent=parent, parent_only=True))["p"]
    _trainer(tmp_path, fail_y=0)
    crash = trainer.read_text().replace("args.y == 0", f"(args.y, args.seed) == (0, {crashed})")
    trainer.write_text(crash)
    gated = _experiment(tmp_path, trainer, parent=parent, child={**child, "gates": [_FILE]})
    assert run_experiment(gated)["c"].params == {"y": 1}
    (own,) = [
        row.user_attrs[ATTEMPT_ID_ATTR]
        for row in _studies(gated)[0].get_trials(states=[optuna.trial.TrialState.COMPLETE])
        if row.params["y"] == 0
    ]
    _trainer(tmp_path)
    plain = _experiment(tmp_path, trainer, parent=parent, child=child)

    with caplog.at_level(logging.INFO):
        run_experiment(plain, dry_run=True)
    winner = run_experiment(plain)["c"]

    assert (winner.params, winner.metric) == ({"y": 0}, lent.metric)
    assert plan_total(caplog).startswith("would launch 0 trials")
    assert count_launches(launches) == 2 + 4
    assert winner.repeats is not None and lent.repeats is not None
    members = {member["repeat"]: member["attempt_id"] for member in winner.repeats["members"]}
    lent_members = {member["repeat"]: member["attempt_id"] for member in lent.repeats["members"]}
    assert members == {crashed: lent_members[crashed], 3 - crashed: own}


@pytest.mark.parametrize("accepts", [True, False], ids=["opted-in", "default"])
def test_a_take_alone_is_no_partial_result_and_the_rerun_searches_the_phase(
    tmp_path: Path, accepts: bool
) -> None:
    """A phase deadline cuts the first trial of a child that holds only its take. With or without the opt-in the run stops as a timeout that offers no partial result, and a rerun with more time trains the rest of the grid."""
    trainer, launches = _trainer(tmp_path, hold_y=2)
    child: JsonObject = {
        "n_trials": 4,
        "timeout_seconds_per_phase": 3.0,
        "allow_incomplete_on_timeout": accepts,
        "sampler": {"type": "grid", "seed": 0},
        "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3]}},
    }

    with pytest.raises(PhaseTimeoutError) as stopped:
        run_experiment(_experiment(tmp_path, trainer, child=child))

    assert not stopped.value.partial_selection
    assert count_launches(launches) == 4
    more_time = _experiment(tmp_path, trainer, child={**child, "timeout_seconds_per_phase": 600.0})
    winners = run_experiment(more_time)
    assert count_launches(launches) == 4 + 3
    completion = winners["c"].completion
    assert (completion["finished_trials"], completion["incomplete"]) == (4, False)


def test_a_child_whose_every_trainer_crashed_stops_the_sweep(tmp_path: Path) -> None:
    """The one new value crashes, so nothing shows whether the trainer still works and the taken result does not stand for the phase: the run stops there, as does the same command again. ``status`` and the MCP failure both name the failure, and neither says to launch the same config again. After the fix, the raised target trains that value alone."""
    trainer, launches = _trainer(tmp_path, fail_y=1)
    child: JsonObject = {
        "n_trials": 2,
        "search_space": {"y": {"type": "categorical", "choices": [0, 1]}},
    }
    for _ in range(2):
        with pytest.raises(PhaseSweepError, match="Every trial this phase trained failed") as stop:
            run_experiment(_experiment(tmp_path, trainer, child=child))
        payload = terminal_failure_payload(
            stop.value, run_id="run-1", stage="run", cleanup_confirmed=True
        )
        assert "fix the trainer" in str(payload["remediation"])
    assert count_launches(launches) == 4
    config = write_experiment_config(
        tmp_path / "exp.yaml", _experiment(tmp_path, trainer, child=child)
    )
    shown = " ".join(invoke_cli(["status", str(config)]).output.split())
    assert "Phase 'c' has no feasible winner." in shown
    assert "raise phases[c].n_trials from 2 to 3" in shown
    _trainer(tmp_path)

    winners = run_experiment(_experiment(tmp_path, trainer, child={**child, "n_trials": 3}))

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert count_launches(launches) == 4 + 1


def test_a_child_whose_own_results_were_all_refused_keeps_its_parents(tmp_path: Path) -> None:
    """The one new value trains to the end but leaves no metric, so the trainer works and the parent's result stands. The advisory says that nothing new was measured and how to retry."""
    trainer, _launches = _trainer(tmp_path, fail_y=1)
    trainer.write_text(trainer.read_text().replace("sys.exit(1)", "sys.exit(0)"))
    child: JsonObject = {
        "n_trials": 2,
        "search_space": {"y": {"type": "categorical", "choices": [0, 1]}},
    }
    experiment = _experiment(tmp_path, trainer, child=child)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    winners = run_experiment(experiment)

    assert winners["c"].attempt_id == winners["p"].attempt_id
    fact = (
        "no new configuration was measured, 1 configuration failed: the winner, loss 0.25, is p "
        f"winner trial {winners['p'].trial_number}, taken at y=0 instead of training it again"
    )
    assert winners["c"].advisory_facts == (fact,)
    shown = " ".join(invoke_cli(["show-winners", str(config)]).output.split())
    assert f"{fact}; fix the failure, then raise n_trials and rerun" in shown


def test_an_in_memory_chain_takes_from_the_parent_it_ran(tmp_path: Path) -> None:
    """Phases of an in-memory run share one storage, so the child reads the parent's study and takes its winner."""
    trainer, launches = _trainer(tmp_path)
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        metric=json_key_metric("loss"),
        trainer_config={"y": 0},
        phases=_phases(None, None),
    )

    winners = run_experiment(experiment)

    assert count_launches(launches) == 4
    assert winners["c"].attempt_id == winners["p"].attempt_id
