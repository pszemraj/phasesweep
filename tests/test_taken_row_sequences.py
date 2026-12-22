"""What later runs and reads make of a row a child phase took from its parent's winner, whose trial directory stays under the parent."""

from __future__ import annotations

import textwrap
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.errors import NoFeasibleTrialError, StudyFingerprintMismatchError
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase
from phasesweep.engine.prune import plan_prune
from phasesweep.engine.state import ATTEMPT_ID_ATTR, TRIAL_DIR_ATTR, directory_phase
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime.json import JsonObject
from tests.conftest import (
    announce_start,
    count_launches,
    cut_trial_at_phase_deadline,
    held_run,
    invoke_cli,
    invoke_cli_boundary,
    killed_while_training,
    parent_child_experiment,
    phase_trials,
    write_experiment_config,
    write_trainer,
    write_xy_trainer,
)

pytestmark = pytest.mark.integration

_MODEL: JsonObject = {"type": "required_file", "path": "model.bin"}
#: Reads a file neither phase's metric reads.
_OTHER: JsonObject = {"type": "json_scalar_bound", "path": "other.json", "key": "size", "max": 50}
#: One parent cell, so a retry of the parent retrains the attempt the child took.
_ONE_CELL: JsonObject = {"search_space": {"x": {"type": "categorical", "choices": [2]}}}


def _launching_trainer(tmp_path: Path, body: str) -> tuple[Path, Path]:
    """Drop a trainer that logs each launch, then runs ``body`` with ``args.y``, the objective file ``out``, the 1-based ``launch`` and whether the ``saves`` file exists."""
    launches = tmp_path / "launches.txt"
    head = f"""
import argparse, json, os, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--y", type=float, default=0.0)
args, _ = ap.parse_known_args()
with open({str(launches)!r}, "a+") as handle:
    handle.write("launch\\n")
    handle.seek(0)
    launch = len(handle.readlines())
out = Path(args.out)
saves = Path({str(tmp_path / "saves")!r}).exists()
"""
    return write_trainer(tmp_path / "trainer.py", head + textwrap.dedent(body)), launches


def _counting_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Drop a trainer whose every launch scores better than the one before it and records its number in ``other.json``; it writes ``model.bin`` once ``saves`` exists."""
    return _launching_trainer(
        tmp_path,
        """
        loss = args.y + 1 / launch
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        (out.parent / "other.json").write_text(json.dumps({"size": launch}))
        if saves:
            (out.parent / "model.bin").write_text(str(launch))
        """,
    )


def _newest_rows(experiment: Experiment, phase: str) -> list[optuna.trial.FrozenTrial]:
    """Read the rows of a phase's newest study."""
    storage = _resolve_storage(experiment.resolved_storage)
    return studies_of_phase(storage, experiment.experiment, phase)[-1].get_trials(deepcopy=False)


def test_a_taken_row_that_fails_a_later_gate_retries_in_the_childs_own_directory(
    tmp_path: Path,
) -> None:
    """A gate the child gains later rejects every row, the taken one included. Raising ``n_trials`` retries both cells once, the taken cell in a directory of the child, and the parent's directory keeps what its winner trained."""
    trainer, launches = _counting_trainer(tmp_path)

    def experiment(n_trials: int, *gates: JsonObject) -> Experiment:
        child: JsonObject = {"n_trials": n_trials, "gates": list(gates)}
        return parent_child_experiment(
            tmp_path, trainer, parent={**_ONE_CELL, "n_trials": 1}, child=child
        )

    first = run_experiment(experiment(2))
    trained = tmp_path / "runs" / "t" / str(first["p"].trial_dir) / "other.json"
    kept = trained.read_bytes()
    (tmp_path / "saves").touch()
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment(2, _MODEL))
    assert count_launches(launches) == 2

    winners = run_experiment(experiment(4, _MODEL))

    assert count_launches(launches) == 4
    assert winners["c"].params == {"y": 0}
    retried = [row for row in _newest_rows(experiment(4, _MODEL), "c") if row.value is not None]
    assert {directory_phase(row) for row in retried if row.number > 1} == {"c"}
    assert trained.read_bytes() == kept


def test_a_running_launch_beside_a_take_reads_as_running(tmp_path: Path) -> None:
    """While the child trains its other cell, ``status``, ``status --trials`` and the dry run count the take and the running trial and find nothing wrong with the taken row's directory."""
    trainer, _ = write_xy_trainer(tmp_path, hold_y=1.0)
    config = write_experiment_config(
        tmp_path / "exp.yaml", parent_child_experiment(tmp_path, trainer)
    )

    with held_run(tmp_path, config):
        shown = [
            invoke_cli([*command, str(config), *options])
            for command, options in ((["status"], []), (["status"], ["--trials"]))
        ]
        preview = invoke_cli(["run", str(config), "--dry-run"])

    assert [result.exit_code for result in (*shown, preview)] == [0, 0, 0]
    assert "c: 1 of 2 trials (1 taken from p, 1 running)" in shown[1].output
    assert "would launch 1 trial, 1 of them a rerun (1 already finished)" in preview.output
    for result in (*shown, preview):
        assert "evidence directory" not in result.output


def test_a_refused_environment_adds_no_take_to_the_childs_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child started under another value of a tracked variable than its parent. A run under the parent's value is refused before it takes the parent's winner, so the child's value still continues its study."""
    trainer, launches = write_xy_trainer(tmp_path)
    tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])

    def experiment(n_trials: int, *, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            child={"n_trials": n_trials, "allow_partial_grid": True},
            parent_only=parent_only,
            execution=tracked,
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    run_experiment(experiment(1, parent_only=True))
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(1))
    before = [row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(experiment(1), "c")]

    monkeypatch.setenv("TAKE_PROBE", "parent")
    with pytest.raises(StudyFingerprintMismatchError, match="different trainer environment"):
        run_experiment(experiment(2))

    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(experiment(2), "c")] == before
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(2))
    assert count_launches(launches) == 3 + 2


def test_a_take_never_mixes_two_environments_across_a_reading_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child trained one cell under another value than its parent. A metric change addresses a new study, still empty, so the run judges the child's kept trial as well and is refused under the parent's value instead of ranking the two values together."""
    trainer, launches = _launching_trainer(
        tmp_path,
        """
        loss = args.y + (5 if os.environ["TAKE_PROBE"] == "parent" else 0)
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        """,
    )

    def experiment(n_trials: int, key: str, *, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child={"n_trials": n_trials, "allow_partial_grid": True},
            key=key,
            parent_only=parent_only,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    run_experiment(experiment(1, "loss", parent_only=True))
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(1, "loss"))
    monkeypatch.setenv("TAKE_PROBE", "parent")

    with pytest.raises(StudyFingerprintMismatchError, match="different trainer environment"):
        run_experiment(experiment(2, "loss2"))

    assert count_launches(launches) == 2


def test_a_kept_take_behind_untrained_draws_refuses_a_launch_under_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under one value the child took its parent's winner, then its first own trials crashed until the phase aborted. A corrected metric addresses a new study whose next draw is one of the crashed cells, with the take kept for a later draw. The run under another value is refused before that draw trains, so the two never share a ranking."""
    trainer, launches = _launching_trainer(
        tmp_path,
        """
        parent = os.environ["TAKE_PROBE"] == "parent"
        if parent and args.y:
            raise SystemExit(1)
        loss = args.y + (5 if parent else 0)
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        """,
    )

    def experiment(key: str, limit: int) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child={
                "n_trials": 4,
                "max_consecutive_failures": limit,
                # This seed draws y=2 and y=3 before the parent's y=0.
                "sampler": {"type": "grid", "seed": 0},
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3]}},
            },
            key=key,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    with pytest.raises(PhaseSweepError, match="aborted"):
        run_experiment(experiment("loss", 2))
    assert count_launches(launches) == 3
    monkeypatch.setenv("TAKE_PROBE", "child")

    for _ in range(2):
        with pytest.raises(StudyFingerprintMismatchError, match="different trainer environment"):
            run_experiment(experiment("loss2", 9))

    assert count_launches(launches) == 3


@pytest.mark.parametrize(
    "gates",
    [[], [{"type": "required_file", "path": "r.json"}]],
    ids=["populated", "new-reading"],
)
def test_a_raised_target_never_ranks_a_kept_take_with_draws_trained_under_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gates: list[JsonObject]
) -> None:
    """Raising the target would rank a take from an aborted run with two draws trained under another environment. Status and prune explain why the run would refuse, even when a new gate addresses an absent or empty study."""
    trainer, launches = _launching_trainer(
        tmp_path,
        """
        parent = os.environ["TAKE_PROBE"] == "parent"
        if parent and args.y:
            raise SystemExit(1)
        loss = 1 if parent else 5 + args.y
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        """,
    )

    def experiment(key: str, n_trials: int, limit: int, *checks: JsonObject) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child={
                "n_trials": n_trials,
                "gates": list(checks),
                "allow_partial_grid": True,
                "max_consecutive_failures": limit,
                # This seed draws the parent's y=0 last.
                "sampler": {"type": "grid", "seed": 0},
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3]}},
            },
            key=key,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    with pytest.raises(PhaseSweepError, match="aborted"):
        run_experiment(experiment("loss", 4, 1))
    monkeypatch.setenv("TAKE_PROBE", "child")
    shorter = experiment("loss2", 3, 2)
    assert run_experiment(shorter)["c"].metric == 12
    assert count_launches(launches) == 4

    raised = experiment("loss2", 4, 2, *gates)
    config = write_experiment_config(tmp_path / "exp.yaml", raised)
    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match="environments for `TAKE_PROBE`"):
            run_experiment(raised, dry_run=dry_run)
        for options in ([], ["--trials"]):
            shown = " ".join(invoke_cli(["status", str(config), *options]).output.split())
            assert "different recorded trainer environments for `TAKE_PROBE`" in shown
            assert "Run the same configuration to reuse" not in shown

    with pytest.raises(StudyFingerprintMismatchError, match="environments for `TAKE_PROBE`"):
        plan_prune(raised)
    assert [entry.params for entry in plan_prune(shorter).deletions] == [{"y": 3}]
    assert run_experiment(shorter)["c"].metric == 12
    assert count_launches(launches) == 4


def test_an_accepted_partial_child_replays_beside_the_take_of_a_new_parent_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's timed-out grid was accepted with one cell cut and one never drawn. A new metric picks the parent's other trial, whose take stands for the earlier one, so the partial result replays without a launch and an unchanged config replays again."""
    started = tmp_path / "started"
    trainer, launches = _launching_trainer(
        tmp_path,
        f"""
        if launch == 4:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": args.y + launch / 100, "loss2": args.y - launch / 100}}))
        """,
    )

    def experiment(key: str) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 2, "sampler": {"type": "random", "seed": 0}},
            child={
                "n_trials": 4,
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3]}},
                "timeout_seconds_per_phase": 60.0,
                "allow_incomplete_on_timeout": True,
            },
            key=key,
        )

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    first = run_experiment(experiment("loss"))
    assert killed_while_training(cut)
    assert (first["p"].trial_number, first["c"].attempt_id) == (0, first["p"].attempt_id)

    for _ in range(2):
        winners = run_experiment(experiment("loss2"))
        assert winners["p"].trial_number == 1
        assert winners["c"].attempt_id == winners["p"].attempt_id

    assert count_launches(launches) == 4


def test_a_parent_retried_without_its_child_configured_keeps_what_the_child_read(
    tmp_path: Path,
) -> None:
    """The child is left out of the run that retries the parent in the directory the child took. Configured again under a tighter gate, the child still reads the file of the attempt it took, not the retry's."""
    trainer, launches = _launching_trainer(
        tmp_path,
        """
        out.write_text(json.dumps({"loss": args.y + launch / 100}))
        (out.parent / "other.json").write_text(json.dumps({"size": 99 if saves else 1}))
        if saves:
            (out.parent / "model.bin").write_text("m")
        """,
    )

    def experiment(*gates: JsonObject, retry: bool, parent_only: bool = False) -> Experiment:
        parent: JsonObject = {**_ONE_CELL, "n_trials": 1}
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**parent, "n_trials": 2, "gates": [_MODEL]} if retry else parent,
            child={"gates": list(gates)},
            parent_only=parent_only,
        )

    # The child gains its gate after the take, so only its own study names the file.
    first = run_experiment(experiment(retry=False))
    run_experiment(experiment(_OTHER, retry=False))
    (tmp_path / "saves").touch()
    run_experiment(experiment(_OTHER, retry=True, parent_only=True))

    winners = run_experiment(experiment({**_OTHER, "max": 40}, retry=True))

    assert winners["c"].attempt_id == first["c"].attempt_id == first["p"].attempt_id
    assert count_launches(launches) == 3


def test_a_child_uses_the_verdict_its_parent_recorded_before_the_directory_was_reused(
    tmp_path: Path,
) -> None:
    """The parent's gate on ``model.bin`` passed before a retry overwrote the file. When the child gains that gate, the parent's verdict stands for the row the child took; the child's own cell is tested in its own directory."""
    trainer, launches = _launching_trainer(
        tmp_path,
        """
        out.write_text(json.dumps({"loss": 1 + args.y / 2}))
        (out.parent / "model.bin").write_text(str(launch))
        if saves:
            (out.parent / "second.bin").write_text("m")
        """,
    )
    second: JsonObject = {"type": "required_file", "path": "second.bin"}

    def experiment(gate: JsonObject, *, n_parent: int, child: JsonObject) -> Experiment:
        parent: JsonObject = {**_ONE_CELL, "n_trials": n_parent, "gates": [gate]}
        return parent_child_experiment(tmp_path, trainer, parent=parent, child=child)

    first = run_experiment(experiment(_MODEL, n_parent=1, child={}))
    (tmp_path / "saves").touch()
    run_experiment(experiment(second, n_parent=2, child={}))

    winners = run_experiment(experiment(second, n_parent=2, child={"gates": [_MODEL]}))

    assert winners["c"].params == first["c"].params == {"y": 0}
    assert winners["c"].metric == 1
    assert count_launches(launches) == 3


def test_a_metric_goal_change_previews_a_taken_row_as_the_run_reads_it(tmp_path: Path) -> None:
    """With a parent that searches nothing, only ``metric.goal`` changes. The dry run finds the taken row's directory under the parent, as the run does, and neither launches anything."""
    trainer, launches = write_xy_trainer(tmp_path)
    experiment = parent_child_experiment(
        tmp_path, trainer, parent={"n_trials": 1, "search_space": {}, "fixed_overrides": {"x": 2}}
    )
    run_experiment(experiment)
    changed = experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"goal": "maximize"})}
    )
    config = write_experiment_config(tmp_path / "exp.yaml", changed)

    preview = invoke_cli(["run", str(config), "--dry-run"])

    assert preview.exit_code == 0
    assert "would launch 0 trials across 0 phases" in preview.output
    assert run_experiment(changed)["c"].params == {"y": 1}
    assert count_launches(launches) == 2


def test_a_refused_target_leaves_no_take_behind(tmp_path: Path) -> None:
    """A target above the grid is refused before the parent's winner is taken, so the config the refusal asks to restore still runs."""
    trainer, launches = write_xy_trainer(tmp_path)

    def experiment(n_trials: int) -> Experiment:
        # This seed draws y=1 first, so the first trial leaves the parent's cell for a take.
        child: JsonObject = {
            "n_trials": n_trials,
            "allow_partial_grid": True,
            "sampler": {"type": "grid", "seed": 0},
        }
        return parent_child_experiment(
            tmp_path, trainer, parent={**_ONE_CELL, "n_trials": 1}, child=child
        )

    first = run_experiment(experiment(1))
    assert first["c"].params == {"y": 1}
    with pytest.raises(PhaseSweepError, match="n_trials"):
        run_experiment(experiment(3))

    assert [row.params for row in phase_trials(experiment(1), "c")] == [{"y": 1}]
    assert run_experiment(experiment(1))["c"].attempt_id == first["c"].attempt_id
    assert count_launches(launches) == 2


def test_a_parent_that_retrains_in_a_taken_directory_keeps_what_the_child_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The child alone gates on ``other.json``. When a new parent gate retries the parent's trial in the directory the child took, the child says its checkpoint was reused, and a later metric change still re-reads the taken row's own files."""
    monkeypatch.setenv("COLUMNS", "500")
    trainer, launches = _counting_trainer(tmp_path)

    def experiment(n_parent: int, *, key: str = "loss", gated: bool = True) -> Experiment:
        parent: JsonObject = {**_ONE_CELL, "n_trials": n_parent}
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**parent, "gates": [_MODEL]} if gated else parent,
            child={"gates": [_OTHER]} if n_parent > 1 or not gated else None,
            key=key,
        )

    first = run_experiment(
        parent_child_experiment(tmp_path, trainer, parent={**_ONE_CELL, "n_trials": 1})
    )
    run_experiment(experiment(1, gated=False))
    assert count_launches(launches) == 2
    (tmp_path / "saves").touch()
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(2))
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shown = capsys.readouterr().err
    assert count_launches(launches) == 3
    (parent,) = [row for row in _newest_rows(experiment(2), "p") if row.value is not None]
    assert (
        Path(str(parent.user_attrs[TRIAL_DIR_ATTR])).name == str(first["p"].trial_dir).split("/")[1]
    )
    assert "was reused by a later attempt" in shown.partition("  c  ")[2]

    winners = run_experiment(experiment(2, key="loss2"))

    assert count_launches(launches) == 3
    assert winners["c"].attempt_id == first["p"].attempt_id
    assert winners["c"].metric == pytest.approx(2 * first["p"].metric)


def test_a_child_names_the_parents_new_attempt_in_the_directory_it_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The parent's winner is retried in place under a new gate and scores better. The child keeps the first attempt it took and says what the new one measured: the two share a directory and are not one measurement."""
    monkeypatch.setenv("COLUMNS", "500")
    trainer, launches = _counting_trainer(tmp_path)
    parent: JsonObject = {**_ONE_CELL, "n_trials": 1}
    run_experiment(parent_child_experiment(tmp_path, trainer, parent=parent))
    (tmp_path / "saves").touch()
    retried = parent_child_experiment(
        tmp_path, trainer, parent={**parent, "n_trials": 2, "gates": [_MODEL]}
    )
    config = write_experiment_config(tmp_path / "exp.yaml", retried)
    capsys.readouterr()

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    assert count_launches(launches) == 3
    assert (
        "winner loss 1 is that configuration measured again, p winner trial 1 measured 0.333333"
        in capsys.readouterr().err
    )
