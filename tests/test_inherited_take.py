"""A child draw that would train its inherited winner's configuration again takes the winner's measurement instead."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import PhaseTimeoutError
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase, validate_ledger
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import inspect_status
from phasesweep.engine.state import ATTEMPT_ID_ATTR, TRIAL_DIR_ATTR, Winner
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    announce_start,
    console_script,
    count_launches,
    cut_trial_at_phase_deadline,
    invoke_cli,
    invoke_cli_boundary,
    json_key_metric,
    killed_while_training,
    make_experiment,
    run_log_text,
    three_cell_grid,
    write_experiment_config,
    write_trainer,
)
from tests.plan_helpers import plan_lines, plan_total

pytestmark = pytest.mark.integration

#: Repeats shared by a parent and a child, so the child's start is the parent's measurement.
_REPEATS: JsonObject = {"repeats": {"key": "seed", "values": [1, 2]}}


def _trainer(
    tmp_path: Path,
    *,
    fail_x: float | None = None,
    hold_x: float | None = None,
    hold_y: float | None = None,
) -> tuple[Path, Path]:
    """Drop a trainer that logs each launch's ``x y seed`` and writes ``loss`` and ``loss2`` for them.

    The loss is lowest at x=2 and y=0, so a parent over x selects x=2 and a child over y selects its starting cell y=0.

    :param Path tmp_path: Directory for the trainer, its launch log and its start flag.
    :param float | None fail_x: An x whose launches exit 1, defaults to none.
    :param float | None hold_x: An x whose first launch announces itself in ``started`` and waits a minute, defaults to none.
    :param float | None hold_y: The same for a y, defaults to none.
    :return tuple[Path, Path]: The trainer script and its launch log.
    """
    launches = tmp_path / "launches.txt"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1.0)
        ap.add_argument("--y", type=float, default=0.0)
        ap.add_argument("--seed", type=float, default=0.0)
        args, _ = ap.parse_known_args()
        with open({str(launches)!r}, "a") as handle:
            handle.write(f"{{args.x}} {{args.y}} {{args.seed}}\\n")
        if args.x == {fail_x!r}:
            sys.exit(1)
        held = args.x == {hold_x!r} or args.y == {hold_y!r}
        if held and not Path({str(started)!r}).exists():
            {announce_start(started)}
            time.sleep(60)
        loss = (args.x - 2.5) ** 2 + args.y + 0.01 * args.seed
        Path(args.out).write_text(json.dumps({{"loss": loss, "loss2": 2 * loss}}))
        """,
    )
    return trainer, launches


def _phases(parent: JsonObject | None, child: JsonObject | None) -> list[Phase]:
    """Build ``three_cell_grid(child=True)`` with field updates on the parent ``p`` and the child ``c``."""
    measuring, inheriting = three_cell_grid(child=True)
    return [
        Phase.model_validate({**measuring.model_dump(exclude_unset=True), **(parent or {})}),
        Phase.model_validate({**inheriting.model_dump(exclude_unset=True), **(child or {})}),
    ]


def _experiment(
    root: Path,
    trainer: Path,
    *,
    parent: JsonObject | None = None,
    child: JsonObject | None = None,
    parent_only: bool = False,
    key: str = "loss",
    trainer_config: JsonObject | None = None,
    execution: ExecutionContext | None = None,
    tag_phase: bool = False,
) -> Experiment:
    """Build the parent-and-child grid under ``root``, whose base config sets the child's ``y`` to 0.

    :param Path root: Directory holding the ledger and the runs.
    :param Path trainer: The trainer script.
    :param JsonObject | None parent: Field updates on the parent ``p``, defaults to none.
    :param JsonObject | None child: Field updates on the child ``c``, defaults to none.
    :param bool parent_only: Configure the parent alone, defaults to False.
    :param str key: The JSON key the objective is read from, defaults to ``loss``.
    :param JsonObject | None trainer_config: The base config, defaults to ``{"y": 0}``.
    :param ExecutionContext | None execution: The environment contract, defaults to the default.
    :param bool tag_phase: Pass the phase name on the trial command, defaults to False.
    :return Experiment: The experiment.
    """
    phases = _phases(parent, child)
    command = f"python {trainer} --out {{trial_dir}}/r.json {{overrides}}"
    return make_experiment(
        persistent=root,
        trial_command=command + (" --tag={phase}" if tag_phase else ""),
        metric=json_key_metric(key),
        trainer_config={"y": 0} if trainer_config is None else trainer_config,
        phases=phases[:1] if parent_only else phases,
        execution=execution,
    )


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


def _lender_attempts(winner: Winner) -> set[str | None]:
    """Name the attempts a winner stands on: its group's members, or its own."""
    if winner.repeats is None:
        return {winner.attempt_id}
    return {member["attempt_id"] for member in winner.repeats["members"]}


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


@pytest.mark.parametrize(
    ("seed", "taken_number"),
    [(1, 0), (None, 1)],
    ids=["before-the-first-launch", "between-batches"],
)
def test_the_take_fills_its_own_grid_position(
    tmp_path: Path, seed: int | None, taken_number: int
) -> None:
    """Whether the starting cell comes first or second in the child's grid order, it is taken at its own position and only the other cell trains; the phase's opening line and its count of this run's attempts name that one launch."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, child={"sampler": {"type": "grid", "seed": seed}})

    winners = run_experiment(experiment)

    assert count_launches(launches) == 4
    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert (taken.number, taken.params) == (taken_number, {"y": 0})
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    assert [row.params for row in study.get_trials(deepcopy=False)] == (
        [{"y": 0}, {"y": 1}] if taken_number == 0 else [{"y": 1}, {"y": 0}]
    )
    assert "c  1 trial to run" in run_log_text(experiment)
    payload = inspect_status(experiment, validate_ledger(experiment)).payload["phases"]
    assert isinstance(payload, list)
    (child,) = [item for item in payload if isinstance(item, dict) and item["name"] == "c"]
    generation_trials = child["generation_trials"]
    assert isinstance(generation_trials, dict)
    assert generation_trials == {"COMPLETE": 1}


def test_a_taken_cell_that_wins_the_child_publishes_and_carries(tmp_path: Path) -> None:
    """The taken cell wins the child; its publication names the parent's directory, show-winners resolves it, and a run from the child verifies the carried parent winner and the child's own."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    winners = run_experiment(experiment)

    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert winners["c"].trial_dir == winners["p"].trial_dir
    assert str(winners["c"].trial_dir).startswith("p/")
    shown = invoke_cli(["show-winners", str(config)]).output
    assert str(_experiment_dir(experiment) / str(winners["c"].trial_dir)) in shown
    carried = run_experiment(experiment, from_phase="c")
    assert carried["c"].attempt_id == winners["c"].attempt_id
    assert count_launches(launches) == 4


@pytest.mark.parametrize(
    "child_sampler",
    [{"type": "grid"}, {"type": "random", "seed": 3}],
    ids=["grid", "seeded-random"],
)
def test_each_repeat_member_fills_the_slot_its_own_repeat_value_owns(
    tmp_path: Path, child_sampler: JsonObject
) -> None:
    """Every member of the parent's winning group is taken by the child draw at its own repeat value, so the taken group is complete and no member sits in another value's slot."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(
        tmp_path,
        trainer,
        parent={**_REPEATS, "n_trials": 6},
        child={**_REPEATS, "n_trials": 4, "sampler": child_sampler},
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
            "c  would launch 2 trials",
            "c  a draw at y=0 would take p's winner instead of training it",
        ),
    ],
    ids=["full-grid", "partial-grid"],
)
def test_a_dry_run_before_the_parent_runs_counts_a_certain_take(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    child: JsonObject,
    verdict: str,
    note: str | None,
) -> None:
    """Before the parent runs, a whole grid's take is certain and counted; a partial grid keeps its count and says which draw would take the parent's winner."""
    trainer, _ = _trainer(tmp_path)
    caplog.set_level(logging.INFO)

    run_experiment(_experiment(tmp_path, trainer, child=child), dry_run=True)

    lines = plan_lines(caplog)
    assert verdict in lines
    if note is None:
        assert not [line for line in lines if "would take" in line]
        assert plan_total(caplog).endswith("and take 1 from a parent's winner")
    else:
        assert note in lines
        assert "take" not in plan_total(caplog)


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
    """After a run of the parent alone, a dry run of both phases replays the parent and counts the child's take, refusing nothing; the run then launches only what the dry run counted."""
    trainer, launches = _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, child=child, parent_only=True))
    experiment = _experiment(tmp_path, trainer, child=child)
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


def test_a_shutdown_right_after_the_take_keeps_it_and_launches_only_the_rest(
    tmp_path: Path,
) -> None:
    """A shutdown just after the taken row is written leaves the row, and the next run launches only the cell still missing."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(tmp_path, trainer, child={"sampler": {"type": "grid", "seed": 1}})
    write = reread_ops._write_adopted

    def write_then_stop(
        study: optuna.Study, step: reread_ops.Adopt, *, launch_follows: bool
    ) -> None:
        write(study, step, launch_follows=launch_follows)
        if step.candidate.lender is not None:
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))

    with (
        patch.object(reread_ops, "_write_adopted", write_then_stop),
        pytest.raises(PhaseSweepShutdown),
    ):
        run_experiment(experiment)
    assert count_launches(launches) == 3

    winners = run_experiment(experiment)

    assert count_launches(launches) == 4
    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    assert len(study.get_trials(deepcopy=False)) == 2


def test_an_interrupted_child_launch_reruns_alone_beside_the_take(tmp_path: Path) -> None:
    """SIGINT while the child trains its other cell keeps the take; the next run launches only that cell again and refuses nothing."""
    trainer, launches = _trainer(tmp_path, hold_y=1.0)
    experiment = _experiment(tmp_path, trainer)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    command = [str(console_script("phasesweep")), "run", str(config)]
    started = tmp_path / "started"
    runner = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ)
    )
    try:
        deadline = time.monotonic() + 60
        while not started.exists():
            assert runner.poll() is None, "the run ended before the child's launch started"
            assert time.monotonic() < deadline, "the child's launch never started"
            time.sleep(0.05)
        runner.send_signal(signal.SIGINT)
        assert runner.wait(timeout=60) != 0
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait()
    interrupted = count_launches(launches)
    assert interrupted == 4

    rerun = subprocess.run(command, capture_output=True, text=True, check=False)

    assert rerun.returncode == 0, rerun.stderr
    assert count_launches(launches) == interrupted + 1
    (study,) = _studies(experiment)
    assert len(_taken(study)) == 1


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


def test_a_partial_grid_whose_draws_miss_the_starting_cell_launches_its_target(
    tmp_path: Path,
) -> None:
    """A partial grid that never draws the starting cell takes nothing and launches its whole target."""
    trainer, launches = _trainer(tmp_path)
    experiment = _experiment(
        tmp_path,
        trainer,
        child={
            "n_trials": 1,
            "allow_partial_grid": True,
            "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
        },
    )

    run_experiment(experiment)

    (study,) = _studies(experiment)
    assert not _taken(study)
    assert [row.params for row in study.get_trials(deepcopy=False)] == [{"y": 2}]
    assert count_launches(launches) == 3 + 1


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

    parent_rows = _studies(experiment, "p")[0].get_trials(deepcopy=False)
    others = {
        row.user_attrs[ATTEMPT_ID_ATTR]
        for row in parent_rows
        if row.user_attrs.get(ATTEMPT_ID_ATTR) != winners["p"].attempt_id
    }
    (study,) = _studies(experiment)
    (taken,) = _taken(study)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    assert not others & {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in study.get_trials()}
    assert count_launches(launches) == 4 + 1


@pytest.mark.parametrize(
    "case",
    [
        "phase-in-command",
        "child-fixed-override",
        "child-gates",
        "child-repeats",
        "trainer-default",
        "continuous-random",
        "tpe",
        "cmaes",
    ],
)
def test_no_take_when_the_child_differs_or_its_sampler_cannot_lend(
    tmp_path: Path, case: str
) -> None:
    """Each difference alone leaves the child training its starting cell: a command reading the phase, a fixed override that changes the input, other gates, other repeats, a searched key left to the trainer's default, and a sampler whose draws are not known before the run."""
    trainer, launches = _trainer(tmp_path)
    child: JsonObject = {}
    trainer_config: JsonObject | None = None
    if case == "child-fixed-override":
        child = {"fixed_overrides": {"z": 1}}
    elif case == "child-gates":
        child = {"gates": [{"type": "required_file", "path": "r.json"}]}
    elif case == "child-repeats":
        child = {**_REPEATS, "n_trials": 4}
    elif case == "trainer-default":
        trainer_config = {}
    elif case == "continuous-random":
        child = {
            "sampler": {"type": "random", "seed": 0},
            "search_space": {"y": {"type": "float", "low": 0.0, "high": 1.0}},
        }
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
        child=child,
        trainer_config=trainer_config,
        tag_phase=case == "phase-in-command",
    )

    run_experiment(experiment)

    (study,) = _studies(experiment)
    assert not _taken(study)
    assert count_launches(launches) == 3 + experiment.phase("c").n_trials


def test_seeded_random_draws_the_same_sequence_with_one_launch_fewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under seeded random on a discrete axis, the child's draws are those of a run that cannot take, with one launch fewer."""
    child: JsonObject = {
        "n_trials": 3,
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
    }
    tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])
    sequences = []
    counts = []
    for name, child_env in (("take", "a"), ("control", "b")):
        root = tmp_path / name
        root.mkdir()
        trainer, launches = _trainer(root)
        monkeypatch.setenv("TAKE_PROBE", "a")
        run_experiment(_experiment(root, trainer, child=child, parent_only=True, execution=tracked))
        # The control's changed tracked value keeps the child from taking the parent's winner.
        monkeypatch.setenv("TAKE_PROBE", child_env)
        experiment = _experiment(root, trainer, child=child, execution=tracked)
        run_experiment(experiment)
        (study,) = _studies(experiment)
        sequences.append([row.params for row in study.get_trials(deepcopy=False)])
        counts.append((len(_taken(study)), count_launches(launches) - 3))

    assert {"y": 0} in sequences[0]
    assert sequences[0] == sequences[1]
    assert counts == [(1, 2), (0, 3)]


@pytest.mark.parametrize("change", ["metric-key", "child-gates"])
def test_a_changed_reading_rereads_the_taken_row_without_retraining(
    tmp_path: Path, change: str
) -> None:
    """A changed metric key re-reads the parent and gives the child the winner again; a change to the child's gates alone re-reads the taken row under them. Neither retrains."""
    trainer, launches = _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer))
    if change == "metric-key":
        changed = _experiment(tmp_path, trainer, key="loss2")
    else:
        changed = _experiment(
            tmp_path, trainer, child={"gates": [{"type": "required_file", "path": "r.json"}]}
        )

    winners = run_experiment(changed)

    assert count_launches(launches) == 4
    newest = _studies(changed)[-1]
    (taken,) = _taken(newest)
    assert taken.user_attrs[ATTEMPT_ID_ATTR] == winners["p"].attempt_id
    assert taken.value == winners["p"].metric
    assert winners["p"].metric == (0.5 if change == "metric-key" else 0.25)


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
