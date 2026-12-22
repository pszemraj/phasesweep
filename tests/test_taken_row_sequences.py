"""What later runs and reads make of a row a child phase took from its parent's winner, whose trial directory stays under the parent."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.errors import NoFeasibleTrialError, StudyFingerprintMismatchError
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase
from phasesweep.engine.state import ATTEMPT_ID_ATTR, TRIAL_DIR_ATTR, directory_phase
from phasesweep.runtime.json import JsonObject
from tests.conftest import (
    count_launches,
    held_run,
    invoke_cli,
    invoke_cli_boundary,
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


def _counting_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Drop a trainer whose every launch scores better than the one before it and records its number in ``other.json``; it writes ``model.bin`` once ``saves`` exists."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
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
        loss = args.y + 1 / launch
        out.write_text(json.dumps({{"loss": loss, "loss2": 2 * loss}}))
        (out.parent / "other.json").write_text(json.dumps({{"size": launch}}))
        if Path({str(tmp_path / "saves")!r}).exists():
            (out.parent / "model.bin").write_text(str(launch))
        """,
    )
    return trainer, launches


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
