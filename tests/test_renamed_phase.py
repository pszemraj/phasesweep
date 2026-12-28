"""A renamed phase goes on from what its former name left, as it does under an unchanged name."""

from __future__ import annotations

import json
import logging
import signal
import time
from collections.abc import Iterator
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.engine.ledger import _resolve_storage, validate_ledger
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.read import inspect_status
from tests.conftest import (
    addressed_phase_study,
    invoke_cli,
    json_key_metric,
    make_experiment,
    write_experiment_config,
    write_trainer,
)
from tests.plan_helpers import plan_total
from tests.recovery_helpers import PhasesweepRuns

pytestmark = pytest.mark.integration


class _Sweep(PhasesweepRuns):
    """Runs of a trainer that crashes at chosen values, waits at others and keeps a checkpoint."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.trainer = write_trainer(
            root / "trainer.py",
            f"""
            import argparse, json, os, sys, time
            from pathlib import Path
            ap = argparse.ArgumentParser()
            ap.add_argument("--out", required=True)
            ap.add_argument("--x", type=json.loads, default=0)
            ap.add_argument("--seed")
            ap.add_argument("--optimizer")
            args = ap.parse_args()
            root, checkpoint = Path({str(root)!r}), Path(args.out).with_name("checkpoint")
            with open(root / "launches", "a") as handle:
                handle.write(json.dumps([args.x, checkpoint.exists()]) + "\\n")
            checkpoint.touch()
            if (root / f"crash-{{args.x}}").exists():
                sys.exit(1)
            while (root / f"hold-{{args.x}}").exists():
                (root / f"reached-{{args.x}}").touch()
                time.sleep(0.05)
            Path(args.out).write_text(json.dumps({{"loss": args.x}}))
            """,
        )

    def experiment(self, *phases: Phase) -> Experiment:
        """Build the experiment, whose ledger and artifact root every config of a test shares."""
        return make_experiment(
            persistent=self.root / "sweep",
            trainer=self.trainer,
            trainer_config={"x": 0},
            metric=json_key_metric("loss"),
            phases=[*phases],
        )

    def stop_at(self, experiment: Experiment, sig: signal.Signals, *values: float) -> None:
        """Run until the trainers of these values wait, then stop the run."""
        for value in values:
            (self.root / f"hold-{value}").touch()
        self.interrupt_when(
            write_experiment_config(self.root / "exp.yaml", experiment),
            lambda: all((self.root / f"reached-{value}").exists() for value in values),
            sig,
            waiting_for=f"x={values}",
        )

    def finish_waiting(self, experiment: Experiment) -> None:
        """Run while a left trainer still holds, let it finish once the run waits for it, and end the run."""
        run = self.spawn(write_experiment_config(self.root / "exp.yaml", experiment))
        deadline = time.monotonic() + 60
        while "waiting for its result" not in self.log.read_text():
            assert run.poll() is None and time.monotonic() < deadline, self.log.read_text()
            time.sleep(0.05)
        self.release()
        assert run.wait(timeout=60) == 0, self.log.read_text()

    def release(self) -> None:
        """Let every waiting trainer finish."""
        for hold in self.root.glob("hold-*"):
            hold.unlink()

    def launches(self) -> list[tuple[float, bool]]:
        """List each launch's value and whether it found a checkpoint."""
        rows = (self.root / "launches").read_text().splitlines()
        return [(value, found) for value, found in map(json.loads, rows)]


@pytest.fixture
def sweep(tmp_path: Path) -> Iterator[_Sweep]:
    """Yield the runs and kill whatever they leave alive."""
    built = _Sweep(tmp_path)
    try:
        yield built
    finally:
        built.kill_survivors()


def _grid(name: str, *values: int, n_trials: int | None = None, **fields: object) -> Phase:
    """Search the values of ``x``, one trial each unless ``n_trials`` pays for more."""
    return Phase.model_validate(
        {
            "name": name,
            "n_trials": n_trials or len(values),
            "gpu_policy": "none",
            "sampler": {"type": "grid"},
            "search_space": {"x": {"type": "categorical", "choices": [*values]}},
            **fields,
        }
    )


def _range(name: str, low: float, high: float, *seeds: int) -> Phase:
    """Draw four values of ``x`` from a continuous range, each once or under every seed."""
    x = {"type": "float", "low": low, "high": high}
    return Phase.model_validate(
        {
            "name": name,
            "n_trials": 4 * max(1, len(seeds)),
            "gpu_policy": "none",
            "sampler": {"type": "random", "seed": 0},
            "search_space": {"x": x},
            "repeats": {"key": "seed", "values": [*seeds], "reduce": "mean"} if seeds else None,
        }
    )


def _optimizer(name: str) -> Phase:
    """Fix the optimizer that a branch of learning rate searches inherits."""
    fixed: dict[str, object] = {"optimizer": name}
    return Phase.model_validate(
        {"name": name, "n_trials": 1, "gpu_policy": "none", "fixed_overrides": fixed}
    )


def _order(sweep: _Sweep, *phases: Phase) -> list[float]:
    """Train the phases in a ledger of their own and list the values in launch order."""
    root = sweep.root / "order"
    root.mkdir()
    other = _Sweep(root)
    run_experiment(other.experiment(*phases))
    return [value for value, _ in other.launches()]


@pytest.mark.parametrize("name", ["lr", "rate"], ids=["same-name", "renamed"])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL])
def test_a_renamed_phase_goes_on_from_its_former_names_trials(
    sweep: _Sweep, caplog: pytest.LogCaptureFixture, name: str, sig: signal.Signals
) -> None:
    """The second value crashed and the run is stopped while the third trains. The next run reruns the third from its checkpoint, or waits for the trainer that outlived the run, and does not train the crashed value again until ``n_trials`` pays for it."""
    first, crashed, held, last = _order(sweep, _grid("lr", 1, 2, 3, 4))
    (sweep.root / f"crash-{crashed}").touch()
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3, 4)), sig, held)
    (sweep.root / f"crash-{crashed}").unlink()
    before = [(first, False), (crashed, False), (held, False)]
    assert sweep.launches() == before
    experiment = sweep.experiment(_grid(name, 1, 2, 3, 4))
    if name == "rate":
        notice = inspect_status(experiment, validate_ledger(experiment)).refusals[name]
        assert str(notice).endswith("the next run reuses up to 2 finished trials.")
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)
    counted = "across 1 phase" + (" and take 2 from lr" if name == "rate" else "")
    assert plan_total(caplog) == f"would launch 2 trials (1 rerun) {counted}"
    if sig == signal.SIGKILL:
        sweep.finish_waiting(experiment)
        needed = [(last, False)]
    else:
        sweep.release()
        run_experiment(experiment)
        needed = [(held, True), (last, False)]

    assert sweep.launches() == before + needed
    run_experiment(sweep.experiment(_grid(name, 1, 2, 3, 4, n_trials=5)))
    assert [value for value, _ in sweep.launches()[len(before + needed) :]] == [crashed]


def test_a_rerun_under_the_new_name_can_itself_be_stopped_and_renamed_back(sweep: _Sweep) -> None:
    """The trial's directory stays the one its first launch opened, whichever name continues it, and holds one finished training in the end."""
    first, held, last = _order(sweep, _grid("lr", 1, 2, 3))
    for name in ("lr", "rate"):
        sweep.stop_at(sweep.experiment(_grid(name, 1, 2, 3)), signal.SIGINT, held)
        (sweep.root / f"reached-{held}").unlink()
    sweep.release()
    restored = sweep.experiment(_grid("lr", 1, 2, 3))

    winner = run_experiment(restored)["lr"]

    assert sweep.launches() == [
        (first, False),
        (held, False),
        (held, True),
        (held, True),
        (last, False),
    ]
    assert winner.params == {"x": 1}
    study = addressed_phase_study(restored, "lr")
    rows = [trial for trial in study.get_trials(deepcopy=False) if trial.params == {"x": held}]
    assert [
        _trial_run_state(trial) for trial in rows if trial.number == max(row.number for row in rows)
    ] == ["COMPLETE"]
    opened = {Path(str(trial.user_attrs["phasesweep_trial_dir"])) for trial in rows}
    assert len(opened) == 1 and next(iter(opened)).parent.name == "lr"


@pytest.mark.parametrize("narrow_draws_the_crash", [True, False])
def test_a_coarse_search_goes_on_under_a_new_name_beside_a_new_search_under_the_old_one(
    sweep: _Sweep, narrow_draws_the_crash: bool
) -> None:
    """``lr`` is renamed to ``coarse`` while ``lr`` now refines some of its values. The interrupted value goes on from its checkpoint in ``coarse`` and the crashed one has spent its trial there, whether or not ``lr`` still draws it, so only the new value and the last coarse one train."""
    first, crashed, held, last = _order(sweep, _grid("lr", 1, 2, 3, 4))
    (sweep.root / f"crash-{crashed}").touch()
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3, 4)), signal.SIGINT, held)
    (sweep.root / f"crash-{crashed}").unlink()
    sweep.release()
    before = sweep.launches()

    narrow = _grid("lr", first, held, 7, *([crashed] if narrow_draws_the_crash else []))

    run_experiment(sweep.experiment(_grid("coarse", 1, 2, 3, 4), narrow))

    assert sweep.launches() == [*before, (held, True), (last, False), (7, False)]


@pytest.mark.parametrize("narrow", ["lr", "fine"])
@pytest.mark.parametrize("coarse_first", [True, False])
@pytest.mark.parametrize("seeds", [(), (0, 1)])
def test_an_interrupted_trial_that_two_phases_draw_trains_once(
    sweep: _Sweep, coarse_first: bool, seeds: tuple[int, ...], narrow: str
) -> None:
    """``lr`` is renamed to ``coarse`` while a narrower phase is added, as ``lr`` or under a new name too, and both continuous ranges hold the interrupted value. The phase that runs first goes on from its checkpoint and trains the seeds that value lacks, and the other takes the scores."""
    held = _order(sweep, _range("lr", 1, 9, *seeds))[max(1, len(seeds))]
    sweep.stop_at(sweep.experiment(_range("lr", 1, 9, *seeds)), signal.SIGINT, held)
    sweep.release()
    phases = [_range("coarse", 1, 9, *seeds), _range(narrow, 1, held + 0.5, *seeds)]
    experiment = sweep.experiment(*(phases if coarse_first else reversed(phases)))

    run_experiment(experiment)

    launched = [value for value, _ in sweep.launches()]
    assert sweep.launches().count((held, True)) == 1
    assert len(launched) == len({*launched}) * max(1, len(seeds)) + 1
    run_experiment(experiment)
    assert len(sweep.launches()) == len(launched)


def test_the_renamed_half_of_a_split_search_waits_for_the_trainer_only_it_can_use(
    sweep: _Sweep,
) -> None:
    """The controller is killed while a value trains that the new ``lr`` no longer draws. ``coarse``, which runs the old search, waits for its trainer."""
    first, held, *rest = _order(sweep, _grid("lr", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3)), signal.SIGKILL, held)

    sweep.finish_waiting(sweep.experiment(_grid("coarse", 1, 2, 3), _grid("lr", first, 7)))

    assert [value for value, _ in sweep.launches()] == [first, held, *rest, 7]


@pytest.mark.parametrize("names", [("lr_adam", "lr_muon"), ("lr_adam", "rate"), ("a", "b")])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL])
def test_a_branch_goes_on_from_its_own_trials_beside_one_with_the_same_search(
    sweep: _Sweep, sig: signal.Signals, names: tuple[str, str]
) -> None:
    """Two optimizers have a phase of their own each, over the same values. The second one's run crashed at a value and was stopped at another. After a rename, or a value added under the same name, that branch counts the crash and goes on with the stopped trial or its trainer, though the first branch runs the very search it ran."""

    def branches(adam: str, muon: str, *more: int) -> list[Phase]:
        return [
            _optimizer("adam"),
            _optimizer("muon"),
            _grid(adam, 1, 2, 3, inherits=["adam"]),
            _grid(muon, 1, 2, 3, *more, inherits=["muon"]),
        ]

    old = branches("lr_adam", "lr_muon")
    crashed, held, last = _order(sweep, *old)[-3:]
    run_experiment(sweep.experiment(*old[:-1]))
    (sweep.root / f"crash-{crashed}").touch()
    sweep.stop_at(sweep.experiment(*old), sig, held)
    (sweep.root / f"crash-{crashed}").unlink()
    before = sweep.launches()
    added = [4] if names == ("lr_adam", "lr_muon") else []
    experiment = sweep.experiment(*branches(*names, *added))

    if sig == signal.SIGKILL:
        sweep.finish_waiting(experiment)
    else:
        sweep.release()
        run_experiment(experiment)

    resumed = [(held, True)] if sig == signal.SIGINT else []
    assert sorted(sweep.launches()[len(before) :]) == sorted(
        [*resumed, (last, False), *((value, False) for value in added)]
    )


def _tuned(name: str, optimizer: str, *, continuous: bool) -> list[Phase]:
    """Search four learning rates under an optimizer."""
    search = _range(name, 1, 9) if continuous else _grid(name, 1, 2, 3, 4)
    return [_optimizer(optimizer), search.model_copy(update={"inherits": [optimizer]})]


@pytest.mark.parametrize("continuous", [False, True], ids=["grid", "range"])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL])
def test_a_branch_goes_on_under_a_new_name_beside_a_new_branch_under_its_old_one(
    sweep: _Sweep, sig: signal.Signals, continuous: bool
) -> None:
    """``lr`` searched under Adam when its run was stopped at a value. It is ``lr_adam`` now, and ``lr`` runs the same search under Muon. ``lr_adam`` goes on with the stopped trial or its trainer, and ``lr`` trains four values of its own."""
    old = _tuned("lr", "adam", continuous=continuous)
    held = _order(sweep, *old)[3]
    sweep.stop_at(sweep.experiment(*old), sig, held)
    before = sweep.launches()
    new = _tuned("lr_adam", "adam", continuous=continuous)
    experiment = sweep.experiment(*new, *_tuned("lr", "muon", continuous=continuous))

    if sig == signal.SIGKILL:
        sweep.finish_waiting(experiment)
    else:
        sweep.release()
        run_experiment(experiment)

    launched = sweep.launches()[len(before) :]
    resumed = [(held, True)] if sig == signal.SIGINT else []
    assert [each for each in launched if each[1]] == resumed
    # The rest: one more for ``lr_adam``, then the fixed optimizer and four values for ``lr``.
    assert len(launched) == len(resumed) + 1 + 1 + 4


def test_a_finished_branch_keeps_its_winner_when_its_name_goes_to_another(sweep: _Sweep) -> None:
    """``lr_adam`` is the finished ``lr``, a continuous search, so only the new ``lr`` trains."""
    before = run_experiment(sweep.experiment(*_tuned("lr", "adam", continuous=True)))
    launched = len(sweep.launches())
    phases = _tuned("lr_adam", "adam", continuous=True) + _tuned("lr", "muon", continuous=True)

    after = run_experiment(sweep.experiment(*phases))

    assert after["lr_adam"].params == before["lr"].params
    assert len(sweep.launches()) == launched + 1 + 4


@pytest.mark.parametrize("by", ["parent", "fixed-override"])
def test_a_branch_that_was_widened_as_its_name_went_to_another_counts_its_crash(
    sweep: _Sweep, by: str
) -> None:
    """``lr`` crashed at one of four values under Adam. It is ``lr_adam`` now, with a fifth value, and ``lr`` searches under Muon. ``lr_adam`` trains the fifth value alone, whether the branches inherit their optimizer or fix it themselves."""

    def branch(name: str, optimizer: str, *values: int) -> list[Phase]:
        if by == "parent":
            return [_optimizer(optimizer), _grid(name, *values, inherits=[optimizer])]
        return [_grid(name, *values, fixed_overrides={"optimizer": optimizer})]

    (sweep.root / "crash-2").touch()
    run_experiment(sweep.experiment(*branch("lr", "adam", 1, 2, 3, 4)))
    launched = len(sweep.launches())
    muon = branch("lr", "muon", 1, 2, 3, 4)

    run_experiment(sweep.experiment(*branch("lr_adam", "adam", 1, 2, 3, 4, 5), *muon))

    assert len(sweep.launches()) == launched + 1 + len(muon) - 1 + 4


def test_a_rename_back_at_an_earlier_search_counts_the_trials_since(sweep: _Sweep) -> None:
    """``lr`` searched up to 6, then up to 9. As ``rate`` it searches up to 6 again, for as many trials as either search ran there, and trains nothing."""
    for high in (6, 9):
        search = _range("lr", 3, high).model_copy(update={"n_trials": high - 2})
        run_experiment(sweep.experiment(search))
    launched = [value for value, _ in sweep.launches()]
    fitting = [value for value in launched if value <= 6]
    assert len(fitting) > 4
    back = _range("rate", 3, 6).model_copy(update={"n_trials": len(fitting)})

    winner = run_experiment(sweep.experiment(back))["rate"]

    assert [value for value, _ in sweep.launches()] == launched
    assert winner.params == {"x": min(fitting)}


def test_a_third_name_goes_on_from_the_trials_of_the_second(sweep: _Sweep) -> None:
    """A search is renamed while a value is added, stopped, and renamed again without that value. The third name runs the search of the first exactly, and still goes on from the checkpoint that the second left."""
    first, second, held = _order(sweep, _grid("lr", 1, 2, 3))
    run_experiment(sweep.experiment(_grid("lr", 1, 2, 3, n_trials=2, allow_partial_grid=True)))
    sweep.stop_at(sweep.experiment(_grid("wide", 1, 2, 3, 4)), signal.SIGINT, held)
    sweep.release()
    before = sweep.launches()
    assert before[:2] == [(first, False), (second, False)] and (held, False) in before

    run_experiment(sweep.experiment(_grid("final", 1, 2, 3)))

    assert sweep.launches() == [*before, (held, True)]


def test_a_rename_undone_gives_no_spent_trial_back(sweep: _Sweep) -> None:
    """A gate refuses x=1. The second name raises ``n_trials`` by one for an added value. Back under the first name and without that value, the raise is spent, also when the same config runs again, and only the next one retries x=1."""
    gate = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "min": 2}
    run_experiment(sweep.experiment(_grid("lr", 1, 2, gates=[gate])))
    run_experiment(sweep.experiment(_grid("wide", 1, 2, 3, gates=[gate])))
    before = sweep.launches()
    assert len(before) == 3 and before[-1] == (3, False)

    for _ in range(2):
        run_experiment(sweep.experiment(_grid("lr", 1, 2, n_trials=3, gates=[gate])))
        assert sweep.launches() == before

    run_experiment(sweep.experiment(_grid("lr", 1, 2, n_trials=4, gates=[gate])))
    assert [value for value, _ in sweep.launches()] == [*(value for value, _ in before), 1]


@pytest.mark.parametrize("moved", [False, True], ids=["added-child", "moved-under-a-parent"])
def test_a_config_that_ran_opens_no_study_when_it_runs_again(sweep: _Sweep, moved: bool) -> None:
    """Two phases run the same search, one of them under a parent that changes nothing, so the second takes every result of the first and launches none. Neither is the other's former name, whether the child is new or has the name that the other phase had before."""
    base = Phase.model_validate({"name": "base", "n_trials": 1, "gpu_policy": "none"})
    if moved:
        run_experiment(sweep.experiment(_grid("lr", 1, 2, 3)))
        phases = [base, _grid("lr", 1, 2, 3, inherits=["base"]), _grid("lr_plain", 1, 2, 3)]
    else:
        phases = [_grid("lr", 1, 2, 3), base, _grid("lr_base", 1, 2, 3, inherits=["base"])]
    experiment = sweep.experiment(*phases)

    def studies() -> list[str]:
        return optuna.get_all_study_names(storage=_resolve_storage(experiment.resolved_storage))

    run_experiment(experiment)
    opened = studies()
    assert len(sweep.launches()) == 4

    for _ in range(2):
        assert inspect_status(experiment, validate_ledger(experiment)).refusals == {}
        run_experiment(experiment)
        assert studies() == opened
    assert len(sweep.launches()) == 4


@pytest.mark.parametrize(("name", "high"), [("fine", 0.8), ("coarse_2", 1)])
def test_a_renamed_half_of_a_split_search_leaves_the_other_halfs_trials_out(
    sweep: _Sweep, name: str, high: float
) -> None:
    """``lr`` was split into ``coarse`` and a narrower ``lr``. Then one half is dropped and the other renamed with two more trials. It draws both, because what ran beside it was another phase's."""

    def search(called: str, top: float, n_trials: int) -> Phase:
        return _range(called, 0, top).model_copy(update={"n_trials": n_trials})

    run_experiment(sweep.experiment(search("lr", 1, 4)))
    run_experiment(sweep.experiment(search("coarse", 1, 8), search("lr", 0.8, 8)))
    launched = len(sweep.launches())

    run_experiment(sweep.experiment(search(name, high, 10)))

    assert len(sweep.launches()) == launched + 2


def test_a_child_added_beside_a_rename_searches_its_own_key_in_full(sweep: _Sweep) -> None:
    """The parent of a new child is renamed in the same edit. The child searches another key, so it is no new name of the parent, and its range draws as many values as without the rename, though the parent's trials ran inside it."""
    space = {"optimizer": {"type": "categorical", "choices": ["adam", "muon"]}}
    run_experiment(sweep.experiment(_grid("optimizer", 1, 2, search_space=space)))
    launched = len(sweep.launches())
    child = _range("tune", 0, 2).model_copy(update={"inherits": ["first"]})

    run_experiment(sweep.experiment(_grid("first", 1, 2, search_space=space), child))

    assert len(sweep.launches()) == launched + 4


def test_a_rename_leaves_an_equal_search_beside_it_alone(sweep: _Sweep) -> None:
    """``a`` and ``b`` search one range, and the run is stopped in ``a``. Once ``a`` has a new name, ``b`` still trains the values it draws itself, as it does beside ``a``."""
    pair = _range("a", 1, 9), _range("b", 1, 9)
    first, held, _, _, *own = _order(sweep, *pair)
    sweep.stop_at(sweep.experiment(*pair), signal.SIGINT, held)
    sweep.release()

    run_experiment(sweep.experiment(_range("renamed", 1, 9), _range("b", 1, 9)))

    launched = [value for value, _ in sweep.launches()]
    assert launched[:3] == [first, held, held]
    assert launched[-4:] == own and len(launched) == 3 + 2 + 4


@pytest.mark.parametrize("n_trials", [2, 3])
def test_a_phase_renamed_and_narrowed_waits_for_the_trainer_it_still_searches(
    sweep: _Sweep, n_trials: int
) -> None:
    """Two of three values finished and the controller was killed at the third. The new name searches that one and one of the others, so it needs the trainer's result and nothing else."""
    *finished, held = _order(sweep, _grid("lr", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3)), signal.SIGKILL, held)

    sweep.finish_waiting(sweep.experiment(_grid("rate", finished[0], held, n_trials=n_trials)))

    assert [value for value, _ in sweep.launches()] == [*finished, held]


def test_prune_deletes_what_a_former_name_trained_in_a_phases_directory(sweep: _Sweep) -> None:
    """``first`` was stopped at a value, and ``second`` went on from it. Then ``first`` came back beside it. ``prune`` deletes the losers in the directories of ``first``, one of which ``second`` finished, and the next run still trains nothing."""
    _, held, _ = _order(sweep, _grid("first", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("first", 1, 2, 3)), signal.SIGINT, held)
    sweep.release()
    run_experiment(sweep.experiment(_grid("second", 1, 2, 3, 4)))
    both = sweep.experiment(_grid("first", 1, 2, 3), _grid("second", 1, 2, 3, 4))
    run_experiment(both)
    launched = sweep.launches()
    config = str(write_experiment_config(sweep.root / "exp.yaml", both))

    pruned = invoke_cli(["prune", config, "--confirm"]).output

    assert "Deleted 3 trial directories" in pruned
    run_experiment(both)
    assert sweep.launches() == launched


def test_a_crash_spends_a_trial_of_one_new_phase(sweep: _Sweep) -> None:
    """Two phases now run the dropped name's search. The first goes on from it, so its crash stands, and the second trains the crashed value as a phase of its own does."""
    first, crashed = _order(sweep, _grid("lr", 1, 2))
    (sweep.root / f"crash-{crashed}").touch()
    run_experiment(sweep.experiment(_grid("lr", 1, 2)))
    (sweep.root / f"crash-{crashed}").unlink()

    run_experiment(sweep.experiment(_grid("one", 1, 2), _grid("two", 1, 2)))

    assert [value for value, _ in sweep.launches()] == [first, crashed, crashed]


def test_a_crash_is_not_counted_by_a_phase_that_stood_beside_it(sweep: _Sweep) -> None:
    """``other`` runs the same search as ``lr`` and was in the config when ``lr`` crashed, so an edit of ``lr`` does not make it a new name of ``lr``. It trains the crashed value for itself."""
    first, crashed = _order(sweep, _grid("lr", 1, 2))
    between, other = _grid("between", 9), _grid("other", 1, 2)
    (sweep.root / f"crash-{crashed}").touch()
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2), between, other), signal.SIGINT, 9)
    (sweep.root / f"crash-{crashed}").unlink()
    sweep.release()
    before = sweep.launches()

    run_experiment(sweep.experiment(_grid("lr", 1, 2, 3), between, other))

    assert before == [(first, False), (crashed, False), (9, False)]
    assert sweep.launches() == [*before, (3, False), (9, True), (crashed, False)]


def test_a_widened_phase_waits_for_its_trainer_beside_one_with_its_old_search(
    sweep: _Sweep,
) -> None:
    """The controller was killed while ``lr`` trained. ``other`` still runs the search that ``lr`` had, but stood beside it, so ``lr`` waits for the trainer and trains one more value, and ``other`` trains the one value it draws itself."""
    other = _range("other", 1, 9).model_copy(update={"n_trials": 1})
    held = _order(sweep, _range("lr", 1, 9))[2]
    sweep.stop_at(sweep.experiment(_range("lr", 1, 9), other), signal.SIGKILL, held)

    sweep.finish_waiting(sweep.experiment(_range("lr", 1, 12), other))

    launched = [value for value, _ in sweep.launches()]
    assert launched.count(held) == 1 and len({*launched}) == len(launched) == 4 + 1


def test_a_failure_limit_stands_under_a_new_name(sweep: _Sweep) -> None:
    """The streak that stopped the phase still stops it after a rename, and a raise trains on."""
    limited = {"max_consecutive_failures": 2}
    order = _order(sweep, _grid("lr", 1, 2, 3, 4))
    for value in order[1:3]:
        (sweep.root / f"crash-{value}").touch()
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(sweep.experiment(_grid("lr", 1, 2, 3, 4, **limited)))
    for value in order[1:3]:
        (sweep.root / f"crash-{value}").unlink()

    with pytest.raises(PhaseAbortRefusedError):
        run_experiment(sweep.experiment(_grid("rate", 1, 2, 3, 4, **limited)))
    assert len(sweep.launches()) == 3
    run_experiment(sweep.experiment(_grid("rate", 1, 2, 3, 4, n_trials=6, **limited)))
    assert sorted(value for value, _ in sweep.launches()) == sorted([*order, *order[1:3]])


def test_a_result_from_before_the_rename_wins_when_every_later_trainer_crashes(
    sweep: _Sweep,
) -> None:
    """The phase measured that result itself, so it ends in a winner as it would under its old name. A result borrowed from another phase would not do alone."""
    first, held, *rest = _order(sweep, _grid("lr", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3)), signal.SIGINT, held)
    sweep.release()
    for value in (held, *rest):
        (sweep.root / f"crash-{value}").touch()

    winner = run_experiment(sweep.experiment(_grid("rate", 1, 2, 3)))["rate"]

    assert winner.params == {"x": first}
    assert [value for value, _ in sweep.launches()] == [first, held, held, *rest]


def test_a_split_that_also_changes_the_sampler_goes_on_from_the_checkpoint(sweep: _Sweep) -> None:
    """``coarse`` searches what ``lr`` did with another sampler, and a new ``lr`` stays beside it. The stopped trial goes on in ``coarse``."""
    first, held, last = _order(sweep, _grid("lr", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3)), signal.SIGINT, held)
    sweep.release()
    coarse = _grid("coarse", 1, 2, 3, sampler={"type": "random", "seed": 0})

    run_experiment(sweep.experiment(coarse, _grid("lr", first, 7)))

    launched = [(first, False), (held, False), (held, True), (last, False), (7, False)]
    assert sorted(sweep.launches()) == sorted(launched)


def test_a_crash_that_an_edit_carried_stays_spent_after_the_split(sweep: _Sweep) -> None:
    """``lr`` crashed at a value and was then widened. ``coarse`` continues the widened search beside a new ``lr`` that no longer draws the value, and counts the crash."""
    crashed, *others = _order(sweep, _grid("lr", 1, 2, 3))
    (sweep.root / f"crash-{crashed}").touch()
    run_experiment(sweep.experiment(_grid("lr", 1, 2, 3)))
    run_experiment(sweep.experiment(_grid("lr", 1, 2, 3, 4)))
    before = sweep.launches()

    run_experiment(sweep.experiment(_grid("coarse", 1, 2, 3, 4), _grid("lr", *others)))

    assert sweep.launches() == before


@pytest.mark.parametrize("edit", ["goal turned round", "raised beside a lending phase"])
def test_a_renamed_phase_is_previewed_from_the_evidence_under_its_former_name(
    sweep: _Sweep, caplog: pytest.LogCaptureFixture, edit: str
) -> None:
    """The renamed phase finished a trial in the old name's directory, under another trial number. After a further edit the dry run finds that evidence and launches what the run does."""

    def drawn(name: str, n_trials: int, *values: int) -> Phase:
        return _grid(name, *values, n_trials=n_trials, sampler={"type": "random", "seed": 0})

    values = [1, 2, 3, 4, 5]
    first, held, _ = _order(sweep, drawn("lr", 3, *values))
    sweep.stop_at(sweep.experiment(drawn("lr", 3, *values)), signal.SIGINT, held)
    sweep.release()
    kept = [value for value in values if value != first]
    run_experiment(sweep.experiment(drawn("rate", 2, *kept)))
    before = len(sweep.launches())
    if edit == "goal turned round":
        edited = sweep.experiment(drawn("rate", 2, *kept)).model_copy(
            update={"metric": json_key_metric("loss", "maximize")}
        )
    else:
        edited = sweep.experiment(_grid("p", *kept), drawn("rate", 3, *kept))
    caplog.set_level(logging.INFO)

    run_experiment(edited, dry_run=True)
    planned = plan_total(caplog)
    run_experiment(edited)

    launched = len(sweep.launches()) - before
    assert planned.startswith(f"would launch {launched} trial")


def test_a_stopped_trial_that_the_renamed_phase_finished_can_win_alone_under_the_old_name(
    sweep: _Sweep,
) -> None:
    """``lr`` crashed at one value and was stopped at another. ``coarse`` continues its search, and the narrower ``lr`` draws just these two. ``coarse`` finishes the stopped trial, which ``lr`` opened, so ``lr`` has a trial of its own to win with."""
    crashed, held, _ = _order(sweep, _grid("lr", 1, 2, 3))
    (sweep.root / f"crash-{crashed}").touch()
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3)), signal.SIGINT, held)
    sweep.release()

    winners = run_experiment(sweep.experiment(_grid("coarse", 1, 2, 3), _grid("lr", held, crashed)))

    assert winners["lr"].params == {"x": held}


@pytest.mark.parametrize("name", ["child", "renamed"])
def test_a_result_borrowed_before_the_rename_does_not_win_alone_after_it(
    sweep: _Sweep, name: str
) -> None:
    """The child took its parent's result and its own trainer crashed, so it has no winner under either name."""
    parent, child = _grid("lr", 1, 2), _grid("child", 1, 3)
    (sweep.root / "crash-3").touch()
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(sweep.experiment(parent, child))
    launched = sweep.launches()

    with pytest.raises(ReplayWithoutFeasibleTrialError, match="every trial it trained failed"):
        run_experiment(sweep.experiment(parent, child.model_copy(update={"name": name})))

    assert sweep.launches() == launched
