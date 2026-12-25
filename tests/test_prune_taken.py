"""``phasesweep prune`` keeps a parent's trial directory while a child phase that took its measurement still needs it."""

from __future__ import annotations

from pathlib import Path

import pytest

import phasesweep.engine.prune as prune_ops
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import PhaseTrialsFailedError
from phasesweep.engine.optuna import taken_from
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_winner_path,
    _trial_dir_reference,
)
from phasesweep.engine.state import TRIAL_DIR_ATTR
from phasesweep.runtime.json import JsonObject
from tests.conftest import (
    addressed_phase_study,
    count_launches,
    invoke_cli,
    json_key_metric,
    make_experiment,
    parent_child_experiment,
    parent_child_phases,
    phase_trials,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
    write_xy_trainer,
)
from tests.ledger_fixtures import published_generation_id

pytestmark = pytest.mark.integration

#: The parent's first grid, whose winner x=2 the child takes.
_TWO_CELLS: JsonObject = {
    "n_trials": 2,
    "search_space": {"x": {"type": "categorical", "choices": [1.0, 2.0]}},
}
#: The same grid grown by a cell that beats x=2.
_THREE_CELLS: JsonObject = {
    "n_trials": 3,
    "search_space": {"x": {"type": "categorical", "choices": [1.0, 2.0, 2.5]}},
}


def _plan(experiment: Experiment) -> dict[str, str | None]:
    """Map every judged directory's ``<phase>/<name>`` to why prune keeps it, ``None`` when it deletes it."""
    return {
        _trial_dir_reference(entry.path): entry.kept
        for phase in prune_ops.plan_prune(experiment).phases
        for entry in phase.entries
    }


def _parent_reference(experiment: Experiment, x: float) -> str:
    """Name the directory of the parent's trial at ``x``."""
    (row,) = [row for row in addressed_phase_study(experiment).trials if row.params["x"] == x]
    return _trial_dir_reference(Path(str(row.user_attrs[TRIAL_DIR_ATTR])))


def test_prune_keeps_checkpoints_for_pending_takes(tmp_path: Path) -> None:
    """A new gated phase that searches a finished phase's values takes its losers with their files."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--x", type=int, required=True)
        parser.add_argument("--mode", type=int, required=True)
        args = parser.parse_args()
        with Path({str(launches)!r}).open("a", encoding="utf-8") as log:
            log.write(f"{{args.x}}\\n")
        args.out.write_text(json.dumps({{"loss": 5 - args.x}}), encoding="utf-8")
        (args.out.parent / "best.ckpt").write_bytes(bytes([args.x]))
        """,
    )
    coarse = Phase.model_validate(
        {
            "name": "p",
            "sampler": {"type": "grid"},
            "n_trials": 4,
            "search_space": {"x": {"type": "categorical", "choices": [1, 2, 3, 4]}},
            "gpu_policy": "none",
        }
    )
    narrow = Phase.model_validate(
        {
            **coarse.model_dump(),
            "name": "narrow",
            "n_trials": 2,
            "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
            "gates": [{"type": "required_file", "path": "best.ckpt"}],
        }
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"mode": 0},
        metric=json_key_metric("loss"),
        phases=[coarse],
    )
    assert run_experiment(experiment)["p"].params == {"x": 4}
    added = experiment.model_copy(update={"phases": [coarse, narrow]})
    root = _experiment_dir(experiment)
    one, two, three = [root / _parent_reference(experiment, x) for x in (1.0, 2.0, 3.0)]
    config = write_experiment_config(tmp_path / "exp.yaml", added)

    invoke_cli(["prune", str(config), "--confirm"])

    assert (one / "best.ckpt").read_bytes() == b"\x01"
    assert (two / "best.ckpt").read_bytes() == b"\x02"
    assert not three.exists()
    winner = run_experiment(added)["narrow"]
    assert count_launches(launches) == 4
    assert root / str(winner.trial_dir) == two

    invoke_cli(["prune", str(config), "--confirm"])

    assert not one.exists()
    assert not three.exists()
    assert (two / "best.ckpt").read_bytes() == b"\x02"


def test_prune_deletes_the_losers_of_a_parent_with_trials_left(tmp_path: Path) -> None:
    """A child can take only the trial its parent selects, so a parent with a raised target keeps its winner's directory and not every trial the child's space could hold."""
    trainer, _ = write_xy_trainer(tmp_path)
    parent: JsonObject = {
        "n_trials": 3,
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"x": {"type": "float", "low": 0.0, "high": 4.0}},
    }
    winners = run_experiment(parent_child_experiment(tmp_path, trainer, parent=parent))
    raised = parent_child_experiment(tmp_path, trainer, parent={**parent, "n_trials": 4})

    plan = _plan(raised)

    kept = {name for name, reason in plan.items() if name.startswith("p/") and reason is not None}
    assert kept == {winners["p"].trial_dir}


def test_prune_keeps_what_a_child_may_take_from_outside_its_parents(tmp_path: Path) -> None:
    """The last phase searches the first one's ``x`` again at the ``y`` its parent has yet to select, so the trials it may take stay and the third one goes."""
    trainer, launches = write_xy_trainer(tmp_path)
    before = parent_child_experiment(
        tmp_path,
        trainer,
        parent=_THREE_CELLS,
        child={"inherits": []},
        trainer_config={"x": 2.5, "y": 0},
        parent_only=True,
    )
    run_experiment(before)
    rates, shifts = parent_child_phases(_THREE_CELLS, {"inherits": []})
    last = Phase.model_validate(
        {**rates.model_dump(), **_TWO_CELLS, "name": "last", "inherits": [shifts.name]}
    )
    added = before.model_copy(update={"phases": [rates, shifts, last]})
    config = write_experiment_config(tmp_path / "exp.yaml", added)
    root = _experiment_dir(added)
    kept = [root / _parent_reference(added, x) for x in (1.0, 2.0)]

    invoke_cli(["prune", str(config), "--confirm"])

    assert all(directory.is_dir() for directory in kept)
    trained = count_launches(launches)
    assert root / str(run_experiment(added)["last"].trial_dir) == kept[1]
    assert count_launches(launches) == trained + shifts.n_trials - 1


def test_prune_keeps_the_search_a_phase_moved_from_a_reused_name(tmp_path: Path) -> None:
    """The first phase's ``y`` search moves below a new ``x`` search that takes over its name, and still takes its trials there."""
    trainer, launches = write_xy_trainer(tmp_path)
    draws: JsonObject = {
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"y": {"type": "float", "low": 0.0, "high": 1.0}},
        "n_trials": 3,
    }
    before = parent_child_experiment(
        tmp_path, trainer, parent=draws, trainer_config={"x": 2.5, "y": 0}, parent_only=True
    )
    run_experiment(before)
    kept = [Path(str(row.user_attrs[TRIAL_DIR_ATTR])) for row in phase_trials(before)]
    after = parent_child_experiment(
        tmp_path, trainer, parent=_THREE_CELLS, child=draws, trainer_config={"x": 2.5, "y": 0}
    )

    invoke_cli(["prune", str(write_experiment_config(tmp_path / "exp.yaml", after)), "--confirm"])

    assert all(directory.is_dir() for directory in kept)
    run_experiment(after)
    assert count_launches(launches) == 3 + 3


def _took(experiment: Experiment, phase: str) -> int:
    """Count the trials a phase took from others."""
    return sum(taken_from(row) is not None for row in phase_trials(experiment, phase))


def test_prune_keeps_what_a_refined_search_took_before(tmp_path: Path) -> None:
    """A search is split in two: a new name goes on with it and takes its trials, and the old name searches a narrower range. The new one is then narrowed while its parent has a trial left. Those within its range stay for it."""
    trainer, _ = write_xy_trainer(tmp_path)

    def search(high: float) -> JsonObject:
        space: JsonObject = {"y": {"type": "float", "low": 0.0, "high": high}}
        return {"sampler": {"type": "random", "seed": 0}, "search_space": space, "n_trials": 3}

    parent: JsonObject = {**_THREE_CELLS, "sampler": {"type": "random", "seed": 0}, "n_trials": 2}
    first = parent_child_experiment(tmp_path, trainer, parent=parent, child=search(1.0))
    run_experiment(first)
    fitting = [
        Path(str(row.user_attrs[TRIAL_DIR_ATTR]))
        for row in phase_trials(first, "c")
        if row.params["y"] <= 0.75
    ]
    assert 0 < len(fitting) < 3

    def split(n_trials: int, high: float) -> Experiment:
        rates, narrow = parent_child_phases({**parent, "n_trials": n_trials}, search(0.1))
        coarse = Phase.model_validate({**narrow.model_dump(), **search(high), "name": "coarse"})
        return first.model_copy(update={"phases": [rates, coarse, narrow]})

    run_experiment(split(2, 1.0))
    assert _took(split(2, 1.0), "coarse") == 3
    grown = write_experiment_config(tmp_path / "exp.yaml", split(3, 0.75))

    invoke_cli(["prune", str(grown), "--confirm"])

    assert all(directory.is_dir() for directory in fitting)


def test_prune_keeps_the_directory_a_child_took_after_the_parent_moves_on(
    tmp_path: Path,
) -> None:
    """The child's published winner is the parent's x=2 row; once a grown parent selects x=2.5, prune keeps x=2's directory for the child, deletes only the trials nothing selects, and the next run replays with no launch."""
    trainer, launches = write_xy_trainer(tmp_path)
    before = run_experiment(parent_child_experiment(tmp_path, trainer, parent=_TWO_CELLS))
    assert before["c"].trial_dir == before["p"].trial_dir
    grown = parent_child_experiment(tmp_path, trainer, parent=_THREE_CELLS)
    config = write_experiment_config(tmp_path / "exp.yaml", grown)
    after = run_experiment(grown)
    assert after["p"].trial_dir != before["p"].trial_dir
    assert count_launches(launches) == 2 + 1 + 1 + 1

    plan = _plan(grown)

    taken = str(before["p"].trial_dir)
    assert plan[taken] == "winner under other settings"
    assert plan[str(after["p"].trial_dir)] == "current winner"
    deleted = {reference for reference, kept in plan.items() if kept is None}
    trained_by_child = {reference for reference in plan if reference.startswith("c/")}
    assert len(trained_by_child) == 2
    assert deleted == {_parent_reference(grown, 1.0), *trained_by_child}

    shown = invoke_cli(["prune", str(config), "--confirm"]).output
    assert "winner under other settings" in shown
    winners = run_experiment(grown)

    assert count_launches(launches) == 5
    assert winners["p"].attempt_id == after["p"].attempt_id
    root = _experiment_dir(grown)
    assert (root / str(after["p"].trial_dir)).is_dir()
    assert (root / taken).is_dir()
    assert not any((root / reference).exists() for reference in deleted)


def test_a_corrected_goal_publishes_a_pruned_parent_trial_and_its_child_takes_it(
    tmp_path: Path,
) -> None:
    """Under the wrong goal x=1 won and prune deleted x=2's directory; the corrected goal publishes x=2 from its recorded score, the child takes its result, no input trains twice, and every place that names the directory says it is gone."""
    trainer, launches = write_xy_trainer(tmp_path)
    corrected = parent_child_experiment(tmp_path, trainer, parent=_TWO_CELLS)
    wrong = corrected.model_copy(update={"metric": json_key_metric("loss", "maximize")})
    assert run_experiment(wrong)["p"].params == {"x": 1.0}
    pruned = _parent_reference(wrong, 2.0)
    config = write_experiment_config(tmp_path / "wrong.yaml", wrong)
    invoke_cli(["prune", str(config), "--confirm"])
    root = _experiment_dir(corrected)
    assert not (root / pruned).exists()
    config = write_experiment_config(tmp_path / "exp.yaml", corrected)

    ran = invoke_cli(["run", str(config)], env={"COLUMNS": "300"})

    trained = launches.read_text().splitlines()
    assert len(trained) == len(set(trained)) == 2 + 1 + 1
    assert ran.output.count(f"{pruned}  (pruned or removed)") == 2
    winners = run_experiment(corrected)
    assert (winners["p"].trial_dir, winners["c"].trial_dir) == (pruned, pruned)
    gone = f"directory {Path(pruned).name} was pruned or removed, so its checkpoint is gone."
    for args in (["show-winners", str(config)], ["status", str(config), "--trials"]):
        assert invoke_cli(args, env={"COLUMNS": "300"}).output.count(gone) == 2
    published = published_generation_id(corrected)
    assert published is not None
    for phase in ("p", "c"):
        record = _generation_winner_path(corrected, published, phase).read_text()
        assert record.splitlines()[0].endswith(gone)
    invoke_cli(["prune", str(config), "--confirm"])
    run_experiment(corrected)
    assert count_launches(launches) == len(trained)


def test_prune_keeps_a_gate_file_only_the_borrower_measured(tmp_path: Path) -> None:
    """A new key in a borrowed trial's JSON file can select it after a retry and prune."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if launch > 1:
            (out.parent / "best.ckpt").touch()
        out.write_text(json.dumps({"loss": abs(3 - launch)}))
        (out.parent / "quality.json").write_text(json.dumps({"ok": True, "first": launch == 1}))
        """,
    )

    def sweep(target: int, key: str) -> Experiment:
        """The parent requires a checkpoint and the borrower reads the JSON gate."""
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={"n_trials": target, "gates": [{"type": "required_file", "path": "best.ckpt"}]},
            child={
                "inherits": [],
                "n_trials": 3,
                "search_space": {"x": {"type": "categorical", "choices": [1, 2, 4]}},
                "gates": [
                    {"type": "json_equals", "path": "quality.json", "key": key, "value": True}
                ],
            },
        )

    original = sweep(3, "ok")
    run_experiment(original)
    taken = _trial_dir_reference(Path(phase_trials(original)[0].user_attrs[TRIAL_DIR_ATTR]))
    raised = sweep(4, "ok")
    run_experiment(raised)
    assert count_launches(launches) == 4
    config = write_experiment_config(tmp_path / "exp.yaml", raised)
    invoke_cli(["prune", str(config), "--confirm"])
    assert not (_experiment_dir(raised) / taken).exists()

    assert run_experiment(sweep(4, "first"))["c"].trial_dir == taken
    assert count_launches(launches) == 4


def test_prune_keeps_the_directory_an_unpublished_child_took(tmp_path: Path) -> None:
    """A child that took the parent's x=2 row and aborted on its other cell publishes nothing; prune keeps x=2's directory and the child's failed one, and deletes the parent's x=1. With the parent's grid grown and not run, prune waits for the run that carries its trials."""
    trainer, launches = write_xy_trainer(tmp_path, fail_y=1.0)
    child: JsonObject = {"max_consecutive_failures": 1}
    first = parent_child_experiment(tmp_path, trainer, parent=_TWO_CELLS, child=child)
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(first)
    assert count_launches(launches) == 3
    rows = {
        _trial_dir_reference(Path(str(row.user_attrs[TRIAL_DIR_ATTR]))): row.state.name
        for row in phase_trials(first, "c")
    }
    taken = _parent_reference(first, 2.0)
    assert rows[taken] == "COMPLETE"
    (failed,) = [reference for reference in rows if reference.startswith("c/")]
    plan = _plan(first)

    assert plan[taken] is not None
    assert (plan[failed] or "").startswith("FAIL")
    assert {reference for reference, kept in plan.items() if kept is None} == {
        _parent_reference(first, 1.0)
    }
    with pytest.raises(prune_ops.PruneRefusedError, match="can move 2 finished trials of phase"):
        _plan(parent_child_experiment(tmp_path, trainer, parent=_THREE_CELLS, child=child))
