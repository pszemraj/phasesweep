"""``phasesweep prune`` keeps a parent's trial directory while a child phase that took its measurement still needs it."""

from __future__ import annotations

from math import prod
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
from phasesweep.errors import PhaseSweepError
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


def _write_saving_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Drop a trainer that logs each launch, scores a higher ``x`` better and a higher ``y`` or ``mode`` worse, and saves ``best.ckpt``. A file ``broken`` beside it holds a condition under which it crashes."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--x", type=int, required=True)
        parser.add_argument("--y", type=int, default=0)
        parser.add_argument("--mode", type=int, required=True)
        args = parser.parse_args()
        with Path({str(launches)!r}).open("a", encoding="utf-8") as log:
            log.write(f"{{args.x}}\\n")
        broken = Path({str(tmp_path / "broken")!r})
        if broken.exists() and eval(broken.read_text(), vars(args)):
            raise SystemExit(1)
        loss = 5 - args.x + args.y / 2 + args.mode / 4
        args.out.write_text(json.dumps({{"loss": loss}}), encoding="utf-8")
        (args.out.parent / "best.ckpt").write_bytes(bytes([args.x]))
        """,
    )
    return trainer, launches


def test_prune_keeps_checkpoints_for_pending_takes(tmp_path: Path) -> None:
    """A new gated phase that searches a finished phase's values takes its losers with their files."""
    trainer, launches = _write_saving_trainer(tmp_path)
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


def _phase(name: str, space: dict[str, list[int]], **fields: object) -> Phase:
    """Build a grid phase over the listed values, which draws all of them unless ``n_trials`` says otherwise."""
    cells = prod(len(values) for values in space.values())
    return Phase.model_validate(
        {
            "name": name,
            "sampler": {"type": "grid"},
            "n_trials": cells,
            "search_space": {
                key: {"type": "categorical", "choices": values} for key, values in space.items()
            },
            "gpu_policy": "none",
            **fields,
        }
    )


_CHECKPOINT: list[JsonObject] = [{"type": "required_file", "path": "best.ckpt"}]


@pytest.mark.parametrize("gated", [False, True], ids=["score-only", "artifact-gate"])
def test_prune_keeps_a_seeded_draws_unread_artifact(tmp_path: Path, gated: bool) -> None:
    """Pruning before a new phase reuses its seeded draw keeps evidence its gate still reads."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        out.write_text(json.dumps({"loss": -launch}), encoding="utf-8")
        out.with_name("model.bin").write_text(str(launch), encoding="utf-8")
        """,
    )
    original = Phase.model_validate(
        {
            "name": "continuous",
            "sampler": {"type": "random", "seed": 13},
            "n_trials": 3,
            "search_space": {"y": {"type": "float", "low": 0.1, "high": 1.0}},
            "gpu_policy": "none",
        }
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=json_key_metric("loss"), phases=[original]
    )
    run_experiment(experiment)
    recorded = addressed_phase_study(experiment, "continuous").trials[0]
    reference = _trial_dir_reference(Path(str(recorded.user_attrs[TRIAL_DIR_ATTR])))
    checkpoint = _experiment_dir(experiment) / reference / "model.bin"
    assert checkpoint.read_text(encoding="utf-8") == "1"
    renamed = original.model_copy(update={"name": "coarse"})
    run_experiment(experiment.model_copy(update={"phases": [renamed]}))
    entrant = Phase.model_validate(
        {
            **original.model_dump(),
            "n_trials": 1,
            "gates": [{"type": "required_file", "path": "model.bin"}] if gated else [],
        }
    )
    sweep = experiment.model_copy(update={"phases": [renamed, entrant]})
    config = write_experiment_config(tmp_path / "exp.yaml", sweep)

    invoke_cli(["prune", str(config), "--confirm"])

    assert checkpoint.exists() is gated
    winner = run_experiment(sweep)["continuous"]
    assert winner.trial_dir == reference
    assert winner.metric == recorded.value
    assert count_launches(launches) == 3


@pytest.mark.parametrize("case", ["child", "grandchild", "settled beside open"])
def test_prune_keeps_a_parents_loser_that_a_fixed_value_makes_the_childs_draw(
    tmp_path: Path, case: str
) -> None:
    """A gated phase fixes ``x`` to 1 over the parent's search and inherits its ``y``, which the parent's last trial changes, or another parent has yet to run. The parent's trials it can take stay, its other losers go, and prune costs no training."""
    trainer, launches = _write_saving_trainer(tmp_path)
    space = {"x": [1, 2, 3], "y": [0, 1]}
    settled = case == "settled beside open"
    parent = _phase("p", space, **({} if settled else {"n_trials": 5, "allow_partial_grid": True}))
    first = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"x": 3, "y": 0, "mode": 0},
        metric=json_key_metric("loss"),
        phases=[parent],
    )
    selected = (3, 0) if settled else (3, 1)
    assert tuple(run_experiment(first)["p"].params.values()) == selected
    rows = {
        (row.params["x"], row.params["y"]): _trial_dir_reference(
            Path(str(row.user_attrs[TRIAL_DIR_ATTR]))
        )
        for row in phase_trials(first)
    }
    below = {
        "child": [_phase("c", {}, inherits=["p"], fixed_overrides={"x": 1}, gates=_CHECKPOINT)],
        "grandchild": [
            _phase("m", {}, inherits=["p"], fixed_overrides={"x": 1}),
            _phase("c", {}, inherits=["m"], fixed_overrides={"mode": 0}, gates=_CHECKPOINT),
        ],
        "settled beside open": [
            _phase("b", {"mode": [0, 1]}),
            _phase("c", {}, inherits=["p", "b"], fixed_overrides={"x": 1}, gates=_CHECKPOINT),
        ],
    }[case]
    added = first.model_copy(update={"phases": [_phase("p", space), *below]})

    kept = {cell for cell, reference in rows.items() if _plan(added)[reference] is not None}

    # A settled parent's y is known, and one with a trial left can still select either.
    assert kept == {selected, (1, 0)} | (set() if settled else {(1, 1)})
    config = write_experiment_config(tmp_path / "exp.yaml", added)
    invoke_cli(["prune", str(config), "--confirm"])
    winners = run_experiment(added)
    assert winners["p"].params == {"x": 3, "y": 0}
    assert winners["c"].trial_dir == rows[1, 0]
    # Phase b trains its mode=1 alone: p's winner is its mode=0.
    assert count_launches(launches) == 6 + settled


@pytest.mark.parametrize("case", ["only its own trials crashed", "stopped at a failure streak"])
def test_prune_keeps_what_a_phase_without_a_winner_continues_from(
    tmp_path: Path, case: str
) -> None:
    """A crashing trainer leaves a phase without a winner, beside a trial it took or before one it would take. The next run selects that trial after the edit the error names, so prune in between costs neither a training nor the winner's files."""
    trainer, launches = _write_saving_trainer(tmp_path)
    took = case == "only its own trials crashed"

    def sweep(**raised: object) -> Experiment:
        if took:
            other = _phase("q", {"x": [1, 2, 3]})
            fields = {"inherits": ["q"], "fixed_overrides": {"x": 1}, "n_trials": 3, **raised}
            phase = _phase("p", {"y": [0, 1, 2]}, **fields)
        else:
            other = _phase("q", {"x": [3, 4]})
            fields = {"n_trials": 4, "max_consecutive_failures": 2, **raised}
            phase = _phase("p", {"x": [0, 1, 2, 3, 4]}, allow_partial_grid=True, **fields)
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            trainer_config={"x": 0, "y": 0, "mode": 0},
            metric=json_key_metric("loss"),
            phases=[other, phase, _phase("c", {"mode": [0, 1]}, inherits=["p"], gates=_CHECKPOINT)],
        )

    broken = tmp_path / "broken"
    broken.write_text("y > 0" if took else "x < 3", encoding="utf-8")
    with pytest.raises(PhaseSweepError):
        run_experiment(sweep())
    broken.unlink()
    before = count_launches(launches)

    config = write_experiment_config(tmp_path / "exp.yaml", sweep())
    invoke_cli(["prune", str(config), "--confirm"])
    edited = sweep(n_trials=5) if took else sweep(max_consecutive_failures=9)
    winners = run_experiment(edited)

    selected = _experiment_dir(edited) / str(winners["p"].trial_dir)
    assert selected.parent.name == "q"
    assert (selected / "best.ckpt").is_file()
    # The phase trains the values no other trial holds, and c its mode=1.
    assert count_launches(launches) - before == (2 if took else 1) + 1


def test_prune_keeps_a_loser_at_a_value_the_child_holds_while_its_parent_moves_on(
    tmp_path: Path,
) -> None:
    """The parent inherits a ``mode`` that its own parent can select anew, and a child keeps to the present one. The parent may then select another ``x`` under another ``mode``, so its losers under this one can be the child's draw."""
    trainer, _ = _write_saving_trainer(tmp_path)

    def sweep(n_modes: int) -> list[Phase]:
        modes = _phase("m", {"mode": [0, 1, 2]}, n_trials=n_modes, allow_partial_grid=n_modes < 3)
        return [modes, _phase("p", {"x": [1, 2, 3]}, inherits=["m"])]

    first = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"x": 4},
        metric=json_key_metric("loss"),
        phases=sweep(2),
    )
    mode = run_experiment(first)["m"].params["mode"]
    child = _phase("c", {}, inherits=["p"], fixed_overrides={"mode": mode}, gates=_CHECKPOINT)

    plan = _plan(first.model_copy(update={"phases": [*sweep(3), child]}))

    assert sum(name.startswith("p/") for name in plan) == 3
    assert not [name for name, reason in plan.items() if name.startswith("p/") and reason is None]


def test_prune_keeps_what_a_child_draws_from_a_search_its_parent_left(tmp_path: Path) -> None:
    """The parent searches ``x`` again under another ``mode``, over fewer values, and a new child goes back to the first ``mode``. It may take any earlier trial at an ``x`` the parent can still select, and no other."""
    trainer, launches = _write_saving_trainer(tmp_path)
    first = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"mode": 0},
        metric=json_key_metric("loss"),
        phases=[_phase("p", {"x": [1, 2, 3, 4]})],
    )
    winner = run_experiment(first)["p"]
    earlier = {x: _parent_reference(first, x) for x in (1, 2, 3, 4)}
    assert winner.trial_dir == earlier[4]
    changed = first.model_copy(
        update={
            "phases": [
                _phase("p", {"x": [1, 2]}, fixed_overrides={"mode": 1}),
                _phase("c", {}, inherits=["p"], fixed_overrides={"mode": 0}, gates=_CHECKPOINT),
            ]
        }
    )

    plan = _plan(changed)

    assert plan[earlier[4]] == "winner under other settings"
    assert {x for x, reference in earlier.items() if plan[reference] is not None} == {1, 2, 4}
    config = write_experiment_config(tmp_path / "exp.yaml", changed)
    invoke_cli(["prune", str(config), "--confirm"])
    assert run_experiment(changed)["c"].trial_dir == earlier[2]
    assert count_launches(launches) == 4 + 2


@pytest.mark.parametrize(
    "child",
    [
        pytest.param({}, id="searches"),
        pytest.param(
            {"search_space": {}, "repeats": {"key": "seed", "values": [0, 1, 2]}, "n_trials": 3},
            id="adds-seeds",
        ),
    ],
)
def test_prune_deletes_the_losers_of_a_parent_with_trials_left(
    tmp_path: Path, child: JsonObject
) -> None:
    """A child that inherits all its parent searches can take only the trial that parent selects, so a parent with a raised target keeps its winner's directory and not every trial the child's space could hold."""
    trainer, _ = write_xy_trainer(tmp_path)
    parent: JsonObject = {
        "n_trials": 3,
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"x": {"type": "float", "low": 0.0, "high": 4.0}},
    }

    def sweep(n_trials: int) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**parent, "n_trials": n_trials},
            child=child,
            trainer_config={"y": 0, "seed": 0},
        )

    winners = run_experiment(sweep(3))
    raised = sweep(4)

    plan = _plan(raised)

    kept = {name for name, reason in plan.items() if name.startswith("p/") and reason is not None}
    assert kept == {winners["p"].trial_dir}


@pytest.mark.parametrize("pruned_at", [5, 6], ids=["before the child is added", "parent open"])
def test_prune_keeps_every_attempt_at_the_winners_input(tmp_path: Path, pruned_at: int) -> None:
    """The parent's winner is the retry of a trial that saved ``best.ckpt`` but failed the parent's own gate, and the retry saved none. A child that requires the checkpoint takes the first attempt, so its directory stays, whether the parent is done or has a trial left, and the parent's loser goes."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if launch > 2:
            (out.parent / "eval.json").touch()
        if launch != 5:
            (out.parent / "best.ckpt").touch()
        out.write_text(json.dumps({"loss": abs(5 - launch)}))
        """,
    )

    def sweep(n_trials: int) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={
                "n_trials": n_trials,
                "search_space": {"x": {"type": "categorical", "choices": [1, 2, 3, 4]}},
                "gates": [{"type": "required_file", "path": "eval.json"}],
            },
            child={"search_space": {}, "n_trials": 1, "gates": _CHECKPOINT},
            parent_only=n_trials < 6,
        )

    run_experiment(sweep(4))
    run_experiment(sweep(5))
    first, _, loser, _, retry = [
        _trial_dir_reference(Path(str(row.user_attrs[TRIAL_DIR_ATTR])))
        for row in phase_trials(sweep(5))
    ]
    config = write_experiment_config(tmp_path / "exp.yaml", sweep(pruned_at))

    shown = invoke_cli(["prune", str(config), "--confirm"]).output

    root = _experiment_dir(sweep(6))
    assert "same input as p/trial_00004, which is kept" in shown
    assert (root / first).is_dir()
    assert not (root / loser).exists()
    winners = run_experiment(sweep(6))
    assert (winners["p"].trial_dir, winners["c"].trial_dir) == (retry, first)
    assert count_launches(launches) == 6


@pytest.mark.parametrize("kept_for", ["a link", "a link from another phase", "being a symlink"])
def test_prune_keeps_every_attempt_at_the_input_of_a_loser_it_keeps(
    tmp_path: Path, kept_for: str
) -> None:
    """A losing retry saved no ``best.ckpt``, and stays only for a link into it or because it moved to another disk behind a symlink. The attempt it replaced saved the file and links into another loser, so a phase added later still takes it with every file it reads, and only the loser that nothing reaches goes."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if launch > 1:
            (out.parent / "eval.json").touch()
        if launch != 5:
            (out.parent / "best.ckpt").write_text(str(launch))
        out.write_text(json.dumps({"loss": launch}))
        """,
    )

    def sweep(n_trials: int, *others: Phase) -> Experiment:
        gates = [{"type": "required_file", "path": "eval.json"}]
        search = _phase("p", {"x": [1, 2, 3, 4]}, n_trials=n_trials, gates=gates)
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            trainer_config={"x": 0, "y": 0},
            metric=json_key_metric("loss"),
            phases=[search, *others],
        )

    other = _phase("q", {}, n_trials=1)
    run_experiment(sweep(4))
    winners = run_experiment(sweep(5, other))
    root = _experiment_dir(sweep(5))
    first, best, linked, loser, retry = [
        Path(str(row.user_attrs[TRIAL_DIR_ATTR])) for row in phase_trials(sweep(5))
    ]
    assert root / str(winners["p"].trial_dir) == best
    if kept_for == "being a symlink":
        retry.symlink_to(retry.rename(tmp_path / "disk"), target_is_directory=True)
    else:
        holder = best if kept_for == "a link" else root / str(winners["q"].trial_dir)
        (holder / "init.json").symlink_to(retry / "r.json")
    (first / "init.ckpt").symlink_to(linked / "best.ckpt")
    config = write_experiment_config(tmp_path / "exp.yaml", sweep(5, other))

    invoke_cli(["prune", str(config), "--confirm"])

    assert {path for path in (first, best, linked, loser, retry) if not path.exists()} == {loser}
    at_first = {"x": phase_trials(sweep(5))[0].params["x"]}
    child = _phase("c", {}, n_trials=1, fixed_overrides=at_first, gates=_CHECKPOINT)
    taken = root / str(run_experiment(sweep(5, other, child))["c"].trial_dir)
    assert taken == first
    assert [(taken / name).read_text() for name in ("best.ckpt", "init.ckpt")] == ["1", "3"]
    assert count_launches(launches) == 6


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


def test_a_corrected_metric_after_prune_reads_the_gate_file_only_the_child_requires(
    tmp_path: Path,
) -> None:
    """A corrected metric makes a pruned trial of the parent its winner. The child takes that result by its own JSON gate, which the parent does not have, from the retained file, and trains only its new value."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        out.write_text(json.dumps({"loss": launch, "other": -launch}))
        (out.parent / "quality.json").write_text(json.dumps({"ok": True}))
        """,
    )
    gate: JsonObject = {"type": "json_equals", "path": "quality.json", "key": "ok", "value": True}

    def sweep(key: str) -> Experiment:
        return parent_child_experiment(tmp_path, trainer, child={"gates": [gate]}, key=key)

    first = sweep("loss")
    run_experiment(first)
    before = count_launches(launches)
    config = write_experiment_config(tmp_path / "exp.yaml", first)
    invoke_cli(["prune", str(config), "--confirm"])

    winners = run_experiment(sweep("other"))

    assert not (_experiment_dir(first) / str(winners["p"].trial_dir)).exists()
    assert count_launches(launches) == before + 1


def test_prune_keeps_what_a_raise_lets_a_full_phase_take(tmp_path: Path) -> None:
    """Two phases search the same ``x``, the second only part of it. Prune keeps the first one's trials at the values the second has not drawn, and a raise takes them with their checkpoints instead of training them."""
    trainer, launches = _write_saving_trainer(tmp_path)

    def sweep(target: int) -> Experiment:
        def search(name: str, trials: int, **extra: object) -> Phase:
            space = {"x": {"type": "categorical", "choices": [1, 2, 3, 4]}}
            fields = {"name": name, "n_trials": trials, "search_space": space, **extra}
            return Phase.model_validate({**fields, "gpu_policy": "none"})

        gate = {"type": "required_file", "path": "best.ckpt"}
        return make_experiment(
            persistent=tmp_path,
            trial_command=f"python {trainer} --out {{trial_dir}}/r.json {{overrides}}",
            metric=json_key_metric("loss"),
            trainer_config={"mode": 0},
            phases=[
                search("all", 4, sampler={"type": "grid"}),
                search(
                    "some", target, sampler={"type": "grid"}, allow_partial_grid=True, gates=[gate]
                ),
            ],
        )

    run_experiment(sweep(2))
    before = count_launches(launches)
    config = write_experiment_config(tmp_path / "exp.yaml", sweep(2))
    invoke_cli(["prune", str(config), "--confirm"])

    winner = run_experiment(sweep(4))["some"]

    assert count_launches(launches) == before
    assert (_experiment_dir(sweep(4)) / str(winner.trial_dir) / "best.ckpt").is_file()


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
