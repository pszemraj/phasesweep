"""A phase takes a measured attempt any phase of the experiment trained with exactly its trainer inputs."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Repeats, Sampler
from phasesweep.engine import prune as prune_ops
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import PhaseTimeoutError, StudyFingerprintMismatchError
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import read_trial_tables, read_winners
from phasesweep.engine.state import ATTEMPT_ID_ATTR, TRIAL_DIR_ATTR, TRIAL_OUTCOME_ATTR
from phasesweep.evidence.models import RequiredFileGate
from tests.conftest import make_experiment, write_trainer
from tests.ledger_fixtures import published_generation_id


def _trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Write a trainer that logs ``x,y``, fails for ``y == 7``, leaves ``x<x>`` and reports ``x + y``.

    For ``y == 9`` it sleeps 30 seconds, and for ``y == 5`` it writes a checkpoint and sleeps unless
    one is there, when it leaves ``resumed`` and finishes.

    :param Path tmp_path: Directory holding the trainer and its call log.
    :return tuple[Path, Path]: The trainer and its call log.
    """
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, sys, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        ap.add_argument("--x", type=int, default=0)
        ap.add_argument("--y", type=int, default=0)
        args, _ = ap.parse_known_args()
        with Path({str(calls)!r}).open("a") as log:
            log.write(f"{{args.x}},{{args.y}}\\n")
        if args.y == 7:
            sys.exit(1)
        if args.y == 9:
            time.sleep(30)
        checkpoint = Path(args.out).parent / "ckpt"
        if args.y == 5 and checkpoint.exists():
            checkpoint.with_name("resumed").write_text("")
        elif args.y == 5:
            checkpoint.write_text("")
            time.sleep(30)
        Path(args.out).parent.joinpath(f"x{{args.x}}").write_text("")
        print(f"x={{args.x + args.y}}")
        """,
    )
    return trainer, calls


def _calls(calls: Path) -> list[str]:
    """Read every trainer call so far as ``x,y``.

    :param Path calls: The trainer's call log.
    :return list[str]: One entry per call, in call order.
    """
    return calls.read_text().split() if calls.exists() else []


def _grid(
    name: str, key: str, values: list[int], inherits: tuple[str, ...] = (), **extra: object
) -> Phase:
    """Build a grid phase over one key.

    :param str name: The phase's name.
    :param str key: The searched key.
    :param list[int] values: Its choices.
    :param tuple[str, ...] inherits: Parent phases, defaults to none.
    :param object extra: Other phase fields.
    :return Phase: The phase.
    """
    fields: dict[str, object] = {
        "name": name,
        "n_trials": len(values),
        "gpu_policy": "none",
        "inherits": list(inherits),
        "sampler": Sampler(type="grid", seed=0),
        "search_space": {key: CategoricalParam(type="categorical", choices=values)},
        **extra,
    }
    return Phase.model_validate(fields)


def _experiment(tmp_path: Path, trainer: Path, phases: list[Phase], **extra: object) -> Experiment:
    """Build a persistent experiment over the trainer.

    :param Path tmp_path: Directory holding the ledger and workdir.
    :param Path trainer: The trainer script.
    :param list[Phase] phases: The phases.
    :param object extra: Other experiment fields for :func:`make_experiment`.
    :return Experiment: The experiment.
    """
    return make_experiment(persistent=tmp_path, trainer=trainer, phases=phases, **extra)


def _depth_then_lr(tmp_path: Path, trainer: Path, values: list[int], *extra: Phase) -> Experiment:
    """Build the packaged example's shape: ``depth`` grids ``y`` at the default ``x=3``, then ``lr`` inherits it and grids ``x``.

    :param Path tmp_path: Directory holding the ledger and workdir.
    :param Path trainer: The trainer script.
    :param list[int] values: ``lr``'s ``x`` choices.
    :param Phase extra: Phases after ``lr``.
    :return Experiment: The experiment.
    """
    phases = [_grid("depth", "y", [0, 1]), _grid("lr", "x", values, inherits=("depth",)), *extra]
    return _experiment(tmp_path, trainer, phases, trainer_config={"x": 3})


def _rows(experiment: Experiment, phase: str) -> list[optuna.trial.FrozenTrial]:
    """Read the trials of a phase's only study.

    :param Experiment experiment: The experiment.
    :param str phase: The phase's name.
    :return list[optuna.trial.FrozenTrial]: Its trials.
    """
    storage = _resolve_storage(experiment.resolved_storage)
    (name,) = [
        summary.study_name
        for summary in optuna.get_all_study_summaries(storage)
        if summary.study_name.startswith(f"{experiment.experiment}::{phase}::")
    ]
    return optuna.load_study(study_name=name, storage=storage).get_trials(deepcopy=False)


@pytest.mark.integration
def test_an_inheriting_phase_takes_its_parents_trial_at_the_default_value(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``depth`` grids ``y`` at the trainer config's ``x=3``; ``lr`` inherits it and grids ``x`` over 3 and 5, so it takes ``depth``'s winning trial for ``x=3`` and trains only ``x=5``."""
    trainer, calls = _trainer(tmp_path)
    plan = _experiment(
        tmp_path,
        trainer,
        [_grid("depth", "y", [0, 1]), _grid("lr", "x", [3, 5], inherits=("depth",))],
        trainer_config={"x": 3},
    )
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        winners = run_experiment(plan)

    assert sorted(_calls(calls)) == ["3,0", "3,1", "5,0"]
    assert winners["lr"].params == {"x": 3}
    assert winners["lr"].metric == 3.0
    assert (
        "lr  kept 1 finished trial as recorded (1 from phase 'depth'); no kept trial was retrained."
        in caplog.text
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("difference", "trained"),
    [
        ({}, 0),
        ({"fixed_overrides": {"y": 0}}, 2),
        ({"repeats": Repeats(key="y", values=[1, 2]), "n_trials": 4}, 4),
        ({"gpu_policy": "single_per_trial"}, 2),
    ],
    ids=["same", "fixed-override", "repeat-value", "gpu-policy"],
)
def test_an_unrelated_phase_takes_only_attempts_whose_trainer_inputs_match(
    tmp_path: Path, difference: dict[str, object], trained: int
) -> None:
    """``b`` grids the same ``x`` values as ``a`` and inherits nothing: it trains nothing, unless a fixed override, a repeat value or its device policy differs, when it trains every cell."""
    trainer, calls = _trainer(tmp_path)
    b = _grid("b", "x", [3, 4], **difference)
    run_experiment(_experiment(tmp_path, trainer, [_grid("a", "x", [3, 4]), b]))

    assert len(_calls(calls)) == 2 + trained


@pytest.mark.integration
def test_a_failed_attempt_of_another_phase_is_taken_as_its_failure(tmp_path: Path) -> None:
    """``a``'s trainer failed for ``y=7``; ``b`` takes that failure as it was, beside ``a``'s measured ``y=0``, and trains nothing."""
    trainer, calls = _trainer(tmp_path)
    plan = _experiment(tmp_path, trainer, [_grid("a", "y", [0, 7]), _grid("b", "y", [0, 7])])
    run_experiment(plan)

    assert sorted(_calls(calls)) == ["0,0", "0,7"]
    assert {row.params["y"]: row.state.name for row in _rows(plan, "b")} == {
        0: "COMPLETE",
        7: "FAIL",
    }


@pytest.mark.integration
@pytest.mark.parametrize(("limit", "trained"), [(1.0, 0), (2.0, 1)], ids=["same", "larger"])
def test_a_timed_out_attempt_is_taken_only_under_a_limit_no_larger(
    tmp_path: Path, limit: float, trained: int
) -> None:
    """``a``'s trainer timed out at 1 second for ``y=9``: ``b`` takes that timeout under the same limit and trains it again under a larger one."""
    trainer, calls = _trainer(tmp_path)
    a = _grid("a", "y", [0, 9], timeout_seconds_per_trial=1.0)
    b = _grid("b", "y", [0, 9], timeout_seconds_per_trial=limit)
    run_experiment(_experiment(tmp_path, trainer, [a, b]))

    assert len(_calls(calls)) == 2 + trained


@pytest.mark.integration
def test_a_renamed_grid_trains_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Phase ``a`` renamed ``b``: the dry run and the run take both measured cells from ``a``'s study and launch nothing."""
    trainer, calls = _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, [_grid("a", "x", [3, 4])]))
    renamed = _experiment(tmp_path, trainer, [_grid("b", "x", [3, 4])])
    caplog.set_level(logging.INFO)

    run_experiment(renamed, dry_run=True)
    winners = run_experiment(renamed)

    assert "DRY RUN total: would launch 0 trials" in caplog.text
    assert len(_calls(calls)) == 2 and winners["b"].params == {"x": 3}


@pytest.mark.integration
def test_a_removed_phases_interrupted_attempt_is_continued_in_its_directory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``a`` was interrupted at its phase deadline in ``y=5``; ``a`` removed, phase ``b`` over ``y`` 0 and 5 takes that attempt, and its rerun continues ``a``'s directory from its checkpoint beside ``b``'s one new cell."""
    trainer, calls = _trainer(tmp_path)
    original = _experiment(tmp_path, trainer, [_grid("a", "y", [5], timeout_seconds_per_phase=2.0)])
    with pytest.raises(PhaseTimeoutError):
        run_experiment(original)
    (interrupted,) = _rows(original, "a")
    renamed = _experiment(tmp_path, trainer, [_grid("b", "y", [0, 5])])
    caplog.set_level(logging.INFO)

    run_experiment(renamed, dry_run=True)
    run_experiment(renamed)

    assert "DRY RUN phase=b would keep 1 interrupted trial as recorded" in caplog.text
    assert sorted(_calls(calls)) == ["0,0", "0,5", "0,5"]
    assert Path(interrupted.user_attrs[TRIAL_DIR_ATTR]).joinpath("resumed").exists()


def _stop_after_taking(phase_name: str) -> Callable[..., None]:
    """Write adopted rows as a run does, then stop the run after the named phase's first one.

    :param str phase_name: The phase whose adopted row stops the run.
    :return Callable[..., None]: A stand-in for :func:`reread_ops._write_adopted`.
    """
    write = reread_ops._write_adopted

    def write_then_stop(
        experiment: Experiment,
        phase: Phase,
        study: optuna.Study,
        step: reread_ops.Adopt,
        *,
        launch_follows: bool,
        deadline: reread_ops.Deadline | None,
    ) -> None:
        write(experiment, phase, study, step, launch_follows=launch_follows, deadline=deadline)
        if phase.name == phase_name:
            raise RuntimeError("stop after the taken row")

    return write_then_stop


@pytest.mark.integration
def test_a_run_stopped_after_taking_an_attempt_trains_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped right after ``lr`` took ``depth``'s cell: the next run trains only ``lr``'s cells no phase measured, once each, and holds the taken attempt once."""
    trainer, calls = _trainer(tmp_path)
    plan = _depth_then_lr(tmp_path, trainer, [6, 3, 5])
    with monkeypatch.context() as patched:
        patched.setattr(reread_ops, "_write_adopted", _stop_after_taking("lr"))
        with pytest.raises(RuntimeError, match="stop after the taken row"):
            run_experiment(plan)
    assert len(_rows(plan, "lr")) < 3

    run_experiment(plan)

    assert sorted(_calls(calls)[2:]) == ["5,0", "6,0"]
    rows = _rows(plan, "lr")
    assert len(rows) == 3 and len({row.user_attrs[ATTEMPT_ID_ATTR] for row in rows}) == 3


@pytest.mark.integration
def test_a_taken_winner_is_published_shown_kept_by_prune_and_replayed(tmp_path: Path) -> None:
    """``lr``'s winner is ``depth``'s attempt: its record names ``depth``'s directory, show-winners and status read it, a rerun launches and publishes nothing, and prune keeps it and a measured ``lr`` trial phase ``solo`` can still take."""
    trainer, calls = _trainer(tmp_path)
    plan = _depth_then_lr(tmp_path, trainer, [3, 5])
    winners = run_experiment(plan)
    assert winners["lr"].trial_dir is not None and winners["lr"].trial_dir.startswith("depth/")
    published = published_generation_id(plan)
    run_experiment(plan)
    assert published_generation_id(plan) == published and len(_calls(calls)) == 3

    shown = {phase.name: phase for phase in read_winners(plan).phases}
    lr_view = shown["lr"].winner
    assert lr_view is not None and lr_view.trial_number == winners["lr"].trial_number
    (table,) = [t for t in read_trial_tables(plan).phases if t.phase == "lr"]
    (winning,) = [row for row in table.rows if row["winner"] == "*"]
    winner_dir = _experiment_dir(plan) / winners["lr"].trial_dir
    assert winning["trial_dir"] == str(winner_dir)

    solo = _depth_then_lr(
        tmp_path, trainer, [3, 5], _grid("solo", "x", [5], fixed_overrides={"y": 0})
    )
    deleted: list[Path] = []
    plan_after = prune_ops.prune_trial_directories(
        solo, planned=lambda _plan: None, deleted=lambda path, _size: deleted.append(path)
    )
    kept = {entry.path.name: entry.kept for phase in plan_after.phases for entry in phase.entries}
    assert winner_dir.is_dir() and winner_dir not in deleted
    five = Path(
        next(t for t in _rows(plan, "lr") if t.params == {"x": 5}).user_attrs[TRIAL_DIR_ATTR]
    )
    assert kept[five.name] == "phase 'solo' can take its result on its next run"
    assert deleted

    before = len(_calls(calls))
    run_experiment(plan)
    run_experiment(solo)
    assert len(_calls(calls)) == before


def test_the_dry_run_counts_a_cell_another_phase_measured_as_no_launch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With ``depth`` run, the dry run of a config that adds ``lr`` counts ``depth``'s cell as taken and launches only the other, as the run then does."""
    trainer, calls = _trainer(tmp_path)
    full = _depth_then_lr(tmp_path, trainer, [3, 5])
    run_experiment(full.model_copy(update={"phases": full.phases[:1]}))
    caplog.set_level(logging.INFO)

    run_experiment(full, dry_run=True)

    assert len(_calls(calls)) == 2
    assert "DRY RUN phase=lr would launch 1 trial" in caplog.text
    assert "DRY RUN total: would launch 1 trial across 1 phase" in caplog.text
    run_experiment(full)
    assert _calls(calls)[2:] == ["5,0"]


@pytest.mark.integration
@pytest.mark.parametrize(("required", "state"), [("x3", "COMPLETE"), ("x4", "FAIL")])
def test_the_taking_phases_gate_judges_the_kept_evidence_without_training(
    tmp_path: Path, required: str, state: str
) -> None:
    """``b`` adds a gate ``a`` did not have: the attempt it takes from ``a`` passes or fails that gate from the kept directory, and no trainer runs for it."""
    trainer, calls = _trainer(tmp_path)
    gate = RequiredFileGate(type="required_file", path=required)
    b = _grid("b", "x", [3, 4], gates=[gate])
    run_experiment(_experiment(tmp_path, trainer, [_grid("a", "x", [3]), b]))

    assert sorted(_calls(calls)) == ["3,0", "4,0"]
    rows = _rows(_experiment(tmp_path, trainer, [_grid("a", "x", [3]), b]), "b")
    taken = next(row for row in rows if row.params == {"x": 3})
    assert taken.state.name == state
    assert TRIAL_OUTCOME_ATTR in taken.user_attrs


def _float_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Write a trainer over a float ``x`` and an int ``y`` that logs ``x,y`` and reports ``(x - 3)^2 + y``.

    :param Path tmp_path: Directory holding the trainer and its call log.
    :return tuple[Path, Path]: The trainer and its call log.
    """
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        ap.add_argument("--x", type=float, default=0.0)
        ap.add_argument("--y", type=int, default=0)
        args, _ = ap.parse_known_args()
        with Path({str(calls)!r}).open("a") as log:
            log.write(f"{{args.x}},{{args.y}}\\n")
        print(f"x={{(args.x - 3) ** 2 + args.y}}")
        """,
    )
    return trainer, calls


def _range(name: str, sampler: str, n_trials: int, inherits: tuple[str, ...] = ()) -> Phase:
    """Build a seeded phase searching ``x`` over the float range 1 to 10.

    :param str name: The phase's name.
    :param str sampler: ``random``, ``tpe`` or ``cmaes``.
    :param int n_trials: Its target.
    :param tuple[str, ...] inherits: Parent phases, defaults to none.
    :return Phase: The phase.
    """
    return Phase.model_validate(
        {
            "name": name,
            "n_trials": n_trials,
            "gpu_policy": "none",
            "inherits": list(inherits),
            "sampler": Sampler(type=sampler, seed=0),
            "search_space": {"x": FloatParam(type="float", low=1.0, high=10.0)},
        }
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sampler", "n_trials", "trained"),
    [("random", 3, 0), ("tpe", 5, 2), ("cmaes", 5, 2)],
    ids=["rename", "tpe", "cmaes"],
)
def test_a_renamed_float_range_phase_takes_every_measured_draw(
    tmp_path: Path, sampler: str, n_trials: int, trained: int
) -> None:
    """Random phase ``a`` drew 3 points of a float range; renamed ``b`` with the same sampler trains nothing, and as TPE or CMA-ES with 5 trials it holds ``a``'s 3 and trains 2."""
    trainer, calls = _float_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, [_range("a", "random", 3)]))
    measured = {float(call.split(",")[0]) for call in _calls(calls)}

    plan = _experiment(tmp_path, trainer, [_range("b", sampler, n_trials)])
    winners = run_experiment(plan)

    assert len(_calls(calls)) == 3 + trained
    assert measured <= {row.params["x"] for row in _rows(plan, "b")}
    assert winners["b"].metric == min(
        row.value for row in _rows(plan, "b") if row.value is not None
    )


@pytest.mark.integration
def test_an_inheriting_float_range_phase_holds_its_parents_winning_cell(tmp_path: Path) -> None:
    """``depth`` grids ``y`` at the default ``x=3.0``; ``lr`` inherits it and searches ``x`` over a float range, so its study holds ``depth``'s winning cell and trains only its other 2 trials."""
    trainer, calls = _float_trainer(tmp_path)
    phases = [_grid("depth", "y", [0, 1]), _range("lr", "random", 3, inherits=("depth",))]
    plan = _experiment(tmp_path, trainer, phases, trainer_config={"x": 3.0})

    winners = run_experiment(plan)

    assert len(_calls(calls)) == 4
    assert winners["lr"].params == {"x": 3.0} and winners["lr"].metric == 0.0


_RENAMED = "give `depth` a new `name` and point any `inherits` of it there"


@pytest.mark.integration
def test_choices_that_cannot_grow_in_place_grow_under_a_new_name(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``depth`` grids string choices of ``y`` and ``lr`` inherits it; an added choice is refused with the rename route, and ``depth2`` with ``lr`` inheriting it trains only the new cell while ``lr``, whose inherited winner is unchanged, trains nothing."""
    trainer, calls = _trainer(tmp_path)

    def plan(name: str, choices: list[str]) -> Experiment:
        """Build ``name`` over ``choices`` of ``y`` and ``lr`` inheriting it.

        :param str name: The parent phase's name.
        :param list[str] choices: Its ``y`` choices.
        :return Experiment: The experiment.
        """
        parent = _grid(name, "y", [0]).model_copy(
            update={
                "n_trials": len(choices),
                "search_space": {"y": CategoricalParam(type="categorical", choices=choices)},
            }
        )
        lr = _grid("lr", "x", [3, 5], inherits=(name,))
        return _experiment(tmp_path, trainer, [parent, lr], trainer_config={"x": 3})

    run_experiment(plan("depth", ["0", "1"]))
    with pytest.raises(StudyFingerprintMismatchError) as refused:
        run_experiment(plan("depth", ["0", "1", "2"]))
    assert _RENAMED in str(refused.value.remediation)
    before = len(_calls(calls))
    caplog.set_level(logging.INFO)

    run_experiment(plan("depth2", ["0", "1", "2"]), dry_run=True)
    winners = run_experiment(plan("depth2", ["0", "1", "2"]))

    assert "DRY RUN phase=depth2 would launch 1 trial" in caplog.text
    assert _calls(calls)[before:] == ["3,2"]
    assert winners["depth2"].params == {"y": "0"} and winners["lr"].params == {"x": 3}


@pytest.mark.integration
def test_a_widened_cmaes_range_grows_under_a_new_name(tmp_path: Path) -> None:
    """A CMA-ES phase's widened range is refused with the rename route; the renamed phase over the wider range holds the 3 measured draws and trains only the 2 its raised target adds."""
    trainer, calls = _float_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, [_range("depth", "cmaes", 3)]))
    wider = {"search_space": {"x": FloatParam(type="float", low=0.0, high=12.0)}, "n_trials": 5}
    with pytest.raises(StudyFingerprintMismatchError) as refused:
        run_experiment(
            _experiment(tmp_path, trainer, [_range("depth", "cmaes", 3).model_copy(update=wider)])
        )
    assert _RENAMED in str(refused.value.remediation)

    renamed = _range("depth2", "cmaes", 3).model_copy(update=wider)
    run_experiment(_experiment(tmp_path, trainer, [renamed]))

    assert len(_calls(calls)) == 5


@pytest.mark.integration
@pytest.mark.parametrize(
    "fields",
    [
        {"sampler": Sampler(type="random", seed=0)},
        {"sampler": Sampler(type="tpe", seed=0)},
        {
            "sampler": Sampler(type="random", seed=0),
            "n_trials": 6,
            "repeats": Repeats(key="x", values=[3, 4]),
        },
        {"sampler": Sampler(type="random", seed=0), "n_jobs": 2, "allow_no_gpu_isolation": True},
    ],
    ids=["random", "tpe", "random-repeats", "two-workers"],
)
def test_a_draw_of_a_configuration_its_study_finished_takes_that_result(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    """Draws over ``y`` choices 0 and 7, whose trainer fails, train each configuration once: each later draw of it is a trial of its own that takes the result, a failure as a failure, without a launch. Under ``repeats`` each replicate trains once, and with two workers a draw trains rather than wait for an equal one in flight."""
    trainer, calls = _trainer(tmp_path)
    phase = Phase.model_validate(
        {
            "name": "p",
            "n_trials": 5,
            "gpu_policy": "none",
            "search_space": {"y": CategoricalParam(type="categorical", choices=[0, 7])},
            **fields,
        }
    )
    plan = _experiment(tmp_path, trainer, [phase])

    run_experiment(plan)

    rows = _rows(plan, "p")
    configurations = {f"{row.params.get('x', 0)},{row.params['y']}" for row in rows}
    assert len(rows) == phase.n_trials > len(configurations)
    assert {row.state.name for row in rows if row.params["y"] == 7} == {"FAIL"}
    if phase.n_jobs == 1:
        assert sorted(_calls(calls)) == sorted(configurations)
    else:
        assert len(_calls(calls)) < len(rows)
