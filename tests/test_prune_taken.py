"""``phasesweep prune`` keeps a parent's trial directory while a child phase that took its measurement still needs it."""

from __future__ import annotations

import signal
from pathlib import Path

import pytest

import phasesweep.engine.prune as prune_ops
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine import phase as phase_ops
from phasesweep.engine.errors import PhaseTrialsFailedError
from phasesweep.engine.paths import _experiment_dir, _trial_dir_reference
from phasesweep.engine.state import TRIAL_DIR_ATTR
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    count_launches,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    parent_child_experiment,
    parent_child_phases,
    phase_trials,
    write_experiment_config,
    write_launching_trainer,
    write_linked_checkpoint_trainer,
    write_xy_trainer,
)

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
    (row,) = [row for row in phase_trials(experiment, "p") if row.params["x"] == x]
    return _trial_dir_reference(Path(str(row.user_attrs[TRIAL_DIR_ATTR])))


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
    reason = plan[taken]
    assert reason is not None
    assert reason.startswith("for phase c: winner of study t::c::")
    assert plan[str(after["p"].trial_dir)] == "current winner"
    deleted = {reference for reference, kept in plan.items() if kept is None}
    trained_by_child = {reference for reference in plan if reference.startswith("c/")}
    assert len(trained_by_child) == 2
    assert deleted == {_parent_reference(grown, 1.0), *trained_by_child}

    shown = invoke_cli(["prune", str(config), "--confirm"]).output
    assert "for phase c: winner of study t::c::" in shown
    winners = run_experiment(grown)

    assert count_launches(launches) == 5
    assert winners["p"].attempt_id == after["p"].attempt_id
    root = _experiment_dir(grown)
    assert (root / str(after["p"].trial_dir)).is_dir()
    assert (root / taken).is_dir()
    assert not any((root / reference).exists() for reference in deleted)


@pytest.mark.parametrize("omit_child", [False, True])
def test_prune_follows_a_childs_gate_inside_the_parents_checkpoint(
    tmp_path: Path, omit_child: bool
) -> None:
    """A gate added after a take protects the file it read through the original checkpoint's links."""
    trainer = write_linked_checkpoint_trainer(tmp_path)

    def experiment(*gates: JsonObject) -> Experiment:
        child: JsonObject = {
            "n_trials": 1,
            "search_space": {"y": {"type": "categorical", "choices": [0]}},
            "gates": list(gates),
        }
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            trainer_config={"y": 0},
            phases=parent_child_phases(_TWO_CELLS, child),
        )

    run_experiment(experiment())
    gated = experiment(
        {"type": "artifact_size", "path": "checkpoint", "source": "directory", "min_bytes": 5}
    )
    winners = run_experiment(gated)
    assert winners["c"].attempt_id == winners["p"].attempt_id
    weights = _experiment_dir(gated) / str(winners["c"].trial_dir) / "checkpoint" / "weights"
    assert weights.read_bytes() == b"model"
    pruning = gated.model_copy(update={"phases": gated.phases[:1]}) if omit_child else gated
    config = write_experiment_config(tmp_path / "prune.yaml", pruning)
    invoke_cli(["prune", str(config), "--confirm"])
    assert weights.read_bytes() == b"model"
    assert run_experiment(gated)["c"].attempt_id == winners["c"].attempt_id


def test_prune_keeps_the_directory_an_unpublished_child_took(tmp_path: Path) -> None:
    """A child that took the parent's x=2 row and aborted on its other cell publishes nothing; with the parent's grid grown and not run, prune keeps x=2's directory and the child's failed one, and deletes the parent's x=1."""
    trainer, launches = write_xy_trainer(tmp_path, fail_y=1.0)
    # Seeded so the taken cell comes first and is written before the other cell aborts.
    child: JsonObject = {"max_consecutive_failures": 1, "sampler": {"type": "grid", "seed": 1}}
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
    grown = parent_child_experiment(tmp_path, trainer, parent=_THREE_CELLS, child=child)

    plan = _plan(grown)

    assert plan[taken] is not None
    assert (plan[failed] or "").startswith("FAIL")
    assert {reference for reference, kept in plan.items() if kept is None} == {
        _parent_reference(grown, 1.0)
    }


def test_prune_waits_for_a_corrected_goal_to_place_the_trials_a_child_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A score the child took earlier completes a repeat group of its own that had lost a member, and that group wins once the goal is corrected.

    The child takes the parent's (5, 5) and is interrupted before its run records a winner. A higher bound makes the parent's (7, 7) the winner, which the child takes too, before its own group scores 15 and fails its second member. With the goal corrected, the parent's (8, 8) fills the child's first draws, which frees a 5 to replace the failed member. Prune refuses until a run has placed those trials, and afterwards keeps both winning members' checkpoints, one of them in the parent's directory.
    """
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        score = [3, 3, 5, 5, 7, 7, 8, 8, 15, None][launch - 1]
        (out.parent / "model.bin").write_text(str(launch))
        if score is None:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": score}))
        """,
    )

    def experiment(
        goal: str, child: int, floor: float | None = None, *, parent_only: bool = False
    ) -> Experiment:
        shared: JsonObject = {
            "repeats": {"key": "seed", "values": [1, 2]},
            "sampler": {"type": "random", "seed": 0},
        }
        x: JsonObject = {"x": {"type": "categorical", "choices": [2]}}
        y: JsonObject = {"y": {"type": "categorical", "choices": [0]}}
        built = parent_child_experiment(
            tmp_path,
            trainer,
            parent={**shared, "n_trials": 8, "search_space": x},
            child={**shared, "n_trials": child, "search_space": y},
            parent_only=parent_only,
        )
        metric = built.metric.model_copy(update={"goal": goal, "min": floor})
        return built.model_copy(update={"metric": metric})

    adopt = phase_ops.adopt_kept_attempts

    def stop(experiment: Experiment, phase: Phase, *args: object, **kwargs: object) -> object:
        """Interrupt the child once its takes are written."""
        if phase.name == "c":
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        return adopt(experiment, phase, *args, **kwargs)

    run_experiment(experiment("minimize", 6, parent_only=True))
    with monkeypatch.context() as interruption, pytest.raises(PhaseSweepShutdown):
        interruption.setattr(phase_ops, "adopt_kept_attempts", stop)
        run_experiment(experiment("minimize", 6, 4))
    run_experiment(experiment("minimize", 6, 6))
    assert count_launches(launches) == 10
    corrected = experiment("maximize", 7)
    config = write_experiment_config(tmp_path / "exp.yaml", corrected)

    assert invoke_cli_boundary(["prune", str(config), "--confirm"], monkeypatch) == 1
    assert (run_experiment(corrected)["c"].metric, count_launches(launches)) == (10, 10)
    pruned = invoke_cli(["prune", str(config), "--confirm"])
    assert pruned.exit_code == 0, pruned.output

    winner = run_experiment(corrected)["c"]

    assert (winner.metric, count_launches(launches)) == (10, 10)
    assert winner.repeats is not None
    saved = [
        (tmp_path / "runs" / "t" / str(member["trial_dir"]) / "model.bin").read_text()
        for member in winner.repeats["members"]
    ]
    assert saved == ["9", "4"]
