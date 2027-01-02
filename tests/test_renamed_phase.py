"""A renamed phase goes on from what its former name left, as it does under an unchanged name."""

from __future__ import annotations

import json
import logging
import signal
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase, Sampler
from phasesweep.engine import ledger
from phasesweep.engine.cleanup import LeftTrials
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    ReplayWithoutFeasibleTrialError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import _resolve_storage, validate_ledger
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import inspect_status, read_trial_tables
from phasesweep.engine.reread import launch_batch
from phasesweep.engine.taking import Lending
from tests.conftest import (
    addressed_phase_study,
    invoke_cli,
    json_key_metric,
    make_experiment,
    read_status,
    write_experiment_config,
    write_trainer,
)
from tests.plan_helpers import plan_lines, plan_total
from tests.recovery_helpers import PhasesweepRuns

pytestmark = pytest.mark.integration


class _Sweep(PhasesweepRuns):
    """Runs of a trainer that crashes at chosen values, waits at others and keeps a checkpoint. A greater width scores better."""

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
            ap.add_argument("--width", type=float, default=0)
            args = ap.parse_args()
            root, checkpoint = Path({str(root)!r}), Path(args.out).with_name("checkpoint")
            with open(root / "launches", "a") as handle:
                handle.write(json.dumps([args.x, checkpoint.exists()]) + "\\n")
            checkpoint.write_text("step 10")
            if (root / f"crash-{{args.x}}").exists():
                sys.exit(1)
            while (root / f"hold-{{args.x}}").exists():
                (root / f"reached-{{args.x}}").touch()
                time.sleep(0.05)
            Path(args.out).write_text(json.dumps({{"loss": args.x - args.width}}))
            """,
        )

    def experiment(self, *phases: Phase) -> Experiment:
        """Build the experiment, whose ledger and artifact root every config of a test shares."""
        return make_experiment(
            persistent=self.root / "sweep",
            trainer=self.trainer,
            trainer_config={"x": 0, "width": 0},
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
    with _Sweep(tmp_path).managed() as built:
        yield built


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


def _numbered(number: int) -> Phase:
    """Give a phase that trains the same input under any number."""
    return _optimizer("adam").model_copy(update={"name": f"phase{number}"})


def _order(sweep: _Sweep, *phases: Phase) -> list[float]:
    """Train the phases in a ledger of their own and list the values in launch order."""
    root = sweep.root / "order"
    root.mkdir()
    other = _Sweep(root)
    run_experiment(other.experiment(*phases))
    return [value for value, _ in other.launches()]


def test_a_borrower_does_not_wait_for_a_retry_it_already_scored(sweep: _Sweep) -> None:
    """The borrower's free slot is for x=2. Its existing x=1 score makes the live retry redundant."""
    gate = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 0}
    coarse = _grid("coarse", 0, 1, gates=[gate])
    fine = _grid("fine", 2, 1, n_trials=1, allow_partial_grid=True)
    first = run_experiment(sweep.experiment(coarse, fine))["fine"]
    assert first.params == {"x": 1} and len(sweep.launches()) == 2
    retry = coarse.model_copy(update={"n_trials": 3})
    sweep.stop_at(sweep.experiment(retry, fine), signal.SIGKILL, 1)

    edited = sweep.experiment(coarse, fine.model_copy(update={"n_trials": 2}))
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(1, 0)
    run = sweep.spawn(write_experiment_config(sweep.root / "exp.yaml", edited))
    assert run.wait(timeout=60) == 0, sweep.log.read_text()
    assert run_experiment(edited)["fine"].attempt_id == first.attempt_id
    assert [x for x, _ in sweep.launches()[2:]] == [1, 2]


@pytest.mark.parametrize(
    ("top_up", "source"),
    [(False, "parent"), (False, "other"), (True, "parent"), (True, "fixed"), (True, "other")],
)
def test_extending_repeats_waits_only_for_the_missing_member(
    sweep: _Sweep, source: str, top_up: bool
) -> None:
    """An extra seed running at the winner completes its group. An unrelated value in range cannot."""

    def phases(*seeds: int, widen: bool = False) -> list[Phase]:
        """Let the parent try a worse width when the repeat set grows."""
        widths = [8, 6] if widen else [8]
        parent = _grid(
            "parent",
            n_trials=len(widths),
            search_space={"width": {"type": "categorical", "choices": widths}},
        )
        search = _range("search", 0, 1, *seeds).model_copy(
            update={"n_trials": len(seeds), "inherits": ["parent"] if top_up else []}
        )
        return [parent, search] if top_up else [search]

    pair = phases(0, 1)
    original = run_experiment(sweep.experiment(*pair))["search"]
    x = original.params["x"]
    assert isinstance(x, float)
    inherits = source == "parent"
    wanted = source != "other"
    running = x if wanted else 0.1
    extra = Phase.model_validate(
        {
            "name": "extra",
            "n_trials": 1,
            "gpu_policy": "none",
            "inherits": ["search"] if inherits else [],
            "fixed_overrides": {"seed": 2}
            if inherits
            else {"seed": 2, "x": running, "width": 8 if top_up else 0},
        }
    )
    sweep.stop_at(sweep.experiment(*pair, extra), signal.SIGKILL, running)
    edited = sweep.experiment(*phases(0, 1, 2, widen=top_up))
    assert read_trial_tables(edited).unsettled_trials.wanted == int(wanted)
    if wanted:
        sweep.finish_waiting(edited)
    else:
        sweep.release()
        run_experiment(edited)
    before = sweep.launches()
    assert len(before) == (3 if wanted else 4) + 2 * top_up
    assert not any(found for _, found in before)
    extended = run_experiment(edited)["search"]
    assert sweep.launches() == before
    assert original.repeats is not None and extended.repeats is not None
    members = {member["repeat"]: member for member in extended.repeats["members"]}
    assert members.keys() == {0, 1, 2}
    for member in original.repeats["members"]:
        assert members[member["repeat"]]["attempt_id"] == member["attempt_id"]
    assert Path(members[2]["trial_dir"]).parent.name == ("extra" if wanted else "search")
    for seed, member in members.items():
        path = _experiment_dir(edited) / member["trial_dir"] / "overrides_resolved.json"
        assert json.loads(path.read_text()) == {"x": x, "width": 8 if top_up else 0, "seed": seed}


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
    """``lr`` is renamed to ``coarse`` while a narrower phase is added, as ``lr`` or under a new name too, and both continuous ranges hold the interrupted value. The first phase that goes on from it continues from the checkpoint and trains the seeds that value lacks, and the other takes the scores."""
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
def test_renamed_branch_beside_new_one_of_its_name(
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


def test_branch_left_out_for_one_run(sweep: _Sweep) -> None:
    """The run was stopped in the Adam branch. The next config holds only the Muon branch and the last one only the Adam branch, which goes on from its checkpoint and its finished trials."""
    adam, muon = (_tuned(f"lr_{name}", name, continuous=True) for name in ("adam", "muon"))
    held = _order(sweep, *adam)[3]
    sweep.stop_at(sweep.experiment(*adam, *muon), signal.SIGINT, held)
    sweep.release()
    run_experiment(sweep.experiment(*muon))
    launched = len(sweep.launches())

    run_experiment(sweep.experiment(*adam))

    resumed, *others = sweep.launches()[launched:]
    assert resumed == (held, True)
    assert len(others) == 1


def test_status_counts_taken_and_own_trials_after_a_rename(sweep: _Sweep) -> None:
    """The new name reuses one borrowed score and both scores the phase trained itself."""
    coarse = _grid("coarse", 1)
    run_experiment(sweep.experiment(coarse, _grid("fine", 1, 2, 3)))
    renamed = sweep.experiment(coarse, _grid("renamed", 1, 2, 3))
    notice = inspect_status(renamed, validate_ledger(renamed)).refusals["renamed"]
    assert str(notice).endswith("the next run reuses up to 3 finished trials.")
    run_experiment(renamed)
    assert len(sweep.launches()) == 3


def test_renamed_finished_branch_keeps_winner(sweep: _Sweep) -> None:
    """``lr_adam`` is the finished ``lr``, a continuous search, so only the new ``lr`` trains."""
    before = run_experiment(sweep.experiment(*_tuned("lr", "adam", continuous=True)))
    launched = len(sweep.launches())
    phases = _tuned("lr_adam", "adam", continuous=True) + _tuned("lr", "muon", continuous=True)

    after = run_experiment(sweep.experiment(*phases))

    assert after["lr_adam"].params == before["lr"].params
    assert len(sweep.launches()) == launched + 1 + 4


@pytest.mark.parametrize("by", ["parent", "fixed-override"])
def test_renamed_widened_branch_counts_crash(sweep: _Sweep, by: str) -> None:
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


def test_status_keeps_the_history_of_an_unreadable_former_name(
    sweep: _Sweep, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status can still count the renamed phase when the first read misses its predecessor."""
    old = run_experiment(sweep.experiment(_grid("lr", 1, 2)))["lr"]
    renamed = sweep.experiment(_grid("rate", 1, 2))
    run_experiment(renamed)
    load = ledger._load_snapshot_study

    def miss_old_name(storage: optuna.storages.BaseStorage, study_name: str) -> optuna.Study | None:
        if study_name == old.study_name:
            monkeypatch.setattr(ledger, "_load_snapshot_study", load)
            raise StudyStorageUnavailableError("lr could not be read")
        return load(storage, study_name)

    monkeypatch.setattr(ledger, "_load_snapshot_study", miss_old_name)
    (phase,) = read_status(renamed)["phases"]
    assert phase["trials"] == {"COMPLETE": 2}


def test_rename_back_counts_trials_since(sweep: _Sweep) -> None:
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


def test_rename_back_reuses_results_after_a_retry_in_another_reading(
    sweep: _Sweep, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A retried interruption cannot hide results under the environment of a renamed phase."""
    monkeypatch.setenv("DATASET", "a")
    gate = {"type": "required_file", "path": "checkpoint"}
    original = sweep.experiment(_grid("lr", 1, 2, gates=[gate]))
    experiment = original.model_copy(
        update={"execution": original.execution.model_copy(update={"inherit_env": ["DATASET"]})}
    )
    for value in (1, 2):
        (sweep.root / f"hold-{value}").touch()
    sweep.interrupt_when(
        write_experiment_config(sweep.root / "exp.yaml", experiment),
        lambda: any(sweep.root.glob("reached-*")),
        signal.SIGINT,
        waiting_for="the first checkpoint",
    )
    sweep.release()
    [(interrupted, _)] = sweep.launches()
    for value in (1, 2):
        (sweep.root / f"crash-{value}").touch()

    with pytest.raises(PhaseTrialsFailedError, match="all 3 trials failed"):
        run_experiment(experiment.model_copy(update={"phases": [_grid("lr", 1, 2, n_trials=3)]}))
    assert sweep.launches()[1] == (interrupted, True)
    for value in (1, 2):
        (sweep.root / f"crash-{value}").unlink()

    monkeypatch.setenv("DATASET", "b")
    run_experiment(experiment.model_copy(update={"phases": [_grid("rate", 1, 2, n_trials=4)]}))
    before = sweep.launches()
    assert sorted(before[-2:]) == [(1, False), (2, False)]

    back = experiment.model_copy(update={"phases": [_grid("lr", 1, 2, n_trials=5)]})
    caplog.set_level(logging.INFO)
    run_experiment(back, dry_run=True)
    assert "lr  would take 2 trials from rate and launch none (3 already finished)" in plan_lines(
        caplog
    )
    assert run_experiment(back)["lr"].params == {"x": 1}
    assert sweep.launches() == before


def test_third_name_continues_second(sweep: _Sweep) -> None:
    """A search is renamed while a value is added, stopped, and renamed again without that value. The third name runs the search of the first exactly, and still goes on from the checkpoint that the second left."""
    first, second, held = _order(sweep, _grid("lr", 1, 2, 3))
    run_experiment(sweep.experiment(_grid("lr", 1, 2, 3, n_trials=2, allow_partial_grid=True)))
    sweep.stop_at(sweep.experiment(_grid("wide", 1, 2, 3, 4)), signal.SIGINT, held)
    sweep.release()
    before = sweep.launches()
    assert before[:2] == [(first, False), (second, False)] and (held, False) in before

    run_experiment(sweep.experiment(_grid("final", 1, 2, 3)))

    assert sweep.launches() == [*before, (held, True)]


def test_undone_rename_keeps_trials_spent(sweep: _Sweep) -> None:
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
def test_rerun_config_opens_no_study(sweep: _Sweep, moved: bool) -> None:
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
def test_renamed_split_half_skips_other_half(sweep: _Sweep, name: str, high: float) -> None:
    """``lr`` was split into ``coarse`` and a narrower ``lr``. Then one half is dropped and the other renamed with two more trials. It draws both, because what ran beside it was another phase's."""

    def search(called: str, top: float, n_trials: int) -> Phase:
        return _range(called, 0, top).model_copy(update={"n_trials": n_trials})

    run_experiment(sweep.experiment(search("lr", 1, 4)))
    run_experiment(sweep.experiment(search("coarse", 1, 8), search("lr", 0.8, 8)))
    launched = len(sweep.launches())

    run_experiment(sweep.experiment(search(name, high, 10)))

    assert len(sweep.launches()) == launched + 2


def _over(top: float, name: str, n_trials: int = 4, *, low: float = 0, **fields: object) -> Phase:
    """Search ``x`` from ``low`` to ``top``, with other fields of the phase set."""
    return _range(name, low, top).model_copy(update={"n_trials": n_trials, **fields})


def _widths(*widths: int) -> Phase:
    """Select the greatest width, which the phases under it inherit."""
    choices = {"width": {"type": "categorical", "choices": [*widths]}}
    return _grid("base", *widths, search_space=choices)


def _tpe(high: float, name: str) -> Phase:
    """Search the range with TPE."""
    sampler = {"type": "tpe", "seed": 0}
    return Phase.model_validate(_over(high, name).model_dump() | {"sampler": sampler})


def _optimizers(name: str, parent: str) -> Phase:
    """Train the parent's winner with two optimizers."""
    choices = {"optimizer": {"type": "categorical", "choices": ["a", "b"]}}
    return _grid(name, 1, 2, search_space=choices, inherits=[parent])


#: By what happens around the rename, the configs of a history, each under the names it has without the rename and with it.
_HISTORIES: dict[str, Callable[[bool], list[list[Phase]]]] = {
    "parent-winner-changes-meanwhile": lambda new: [
        [_widths(0, 1), _over(1, "lr", inherits=["base"])],
        [_widths(0, 1, 2), _over(1, "rate" if new else "lr", inherits=["base"])],
        [_widths(0, 1), _over(1, "rate" if new else "lr", inherits=["base"])],
    ],
    "range-without-old-values-meanwhile": lambda new: [
        [_over(1, "lr")],
        [_over(0.01, "rate" if new else "lr")],
        [_over(1.1, "rate" if new else "lr", 9)],
    ],
    "widened-before-new-part": lambda new: [
        [_over(1, "lr")],
        [_over(1.3, "rate" if new else "lr", 5), _over(0.5, "part")],
    ],
    "widened-after-new-part": lambda new: [
        [_over(1, "lr")],
        [_over(0.5, "part"), _over(1.3, "rate" if new else "lr", 5)],
    ],
    "beside-new-part-of-older-range": lambda new: [
        [_over(0.8, "lr")],
        [_over(1, "lr", 6)],
        [_over(1, "rate" if new else "lr", 6), _over(0.5, "part")],
    ],
    "beside-new-search-without-parent": lambda new: [
        [_widths(0), _over(1, "lr", inherits=["base"])],
        [_widths(0), _over(1, "rate" if new else "lr", inherits=["base"]), _over(0.5, "part")],
    ],
    "parent-renamed-beside-plain-copy": lambda new: [
        [_optimizer("sgd"), _over(1, "lr", inherits=["sgd"])],
        [
            _optimizer("sgd").model_copy(update={"name": "root" if new else "sgd"}),
            _over(1, "lr", inherits=["root" if new else "sgd"]),
            _over(1, "plain", 5),
        ],
    ],
    "arm-put-first": lambda new: [
        [
            *map(_optimizer, ("a", "b")),
            _over(1, "lr1", inherits=["a"]),
            _over(1, "lr2", inherits=["b"]),
        ],
        [
            *map(_optimizer, ("c", "a", "b")),
            _over(1, "lr1" if new else "lr0", inherits=["c"]),
            _over(1, "lr2" if new else "lr1", inherits=["a"]),
            _over(1, "lr3" if new else "lr2", inherits=["b"]),
        ],
    ],
    "new-parent-takes-its-name": lambda new: [
        [_over(1, "first")],
        [
            _widths(0).model_copy(update={"name": "first" if new else "base"}),
            _over(1, "second" if new else "first", 5, inherits=["first" if new else "base"]),
        ],
    ],
    "new-search-under-former-name": lambda new: [
        [_over(1, "lr")],
        [_over(1, "rate")],
        [_over(1, "rate"), _over(2, "lr" if new else "wide", 5)],
    ],
    "row-first-dropped": lambda new: [
        [
            _widths(0),
            _over(1, "phase1", inherits=["base"]),
            _optimizers("phase2", "phase1"),
        ],
        [
            _over(1, "base" if new else "phase1", 5),
            _optimizers("phase1" if new else "phase2", "base" if new else "phase1"),
        ],
    ],
    "same-key-row-first-dropped-second-widened": lambda new: [
        [_over(1, "phase1"), _over(0.5, "phase2"), _numbered(3)],
        [_over(0.6, "phase1" if new else "phase2"), _numbered(2 if new else 3)],
    ],
    "row-first-dropped-and-put-back": lambda new: [
        [_over(1, "phase1"), _numbered(2)],
        [_numbered(1 if new else 2)],
        [_over(1, "phase1"), _numbered(2)],
    ],
    "searches-trade-names": lambda new: [
        [_over(1, "a"), _over(0.5, "b")],
        [_over(1, "b" if new else "a", 5), _over(0.5, "a" if new else "b", 5)],
    ],
    "arms-trade-names": lambda new: [
        [
            *map(_optimizer, ("a", "b")),
            _over(1, "one", inherits=["a"]),
            _over(1, "two", inherits=["b"]),
        ],
        [
            *map(_optimizer, ("a", "b")),
            _over(1, "two" if new else "one", 5, inherits=["a"]),
            _over(1, "one" if new else "two", 5, inherits=["b"]),
        ],
    ],
}


@pytest.mark.parametrize("history", _HISTORIES)
def test_rename_changes_no_launch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, history: str
) -> None:
    """Whatever else an edit does, each run launches as many trainers under new names as it does if every phase keeps its name, as the dry run said, and the last config launches nothing when it runs again."""
    caplog.set_level(logging.INFO)
    launched = []
    for renamed in (False, True):
        root = tmp_path / str(renamed)
        root.mkdir()
        sweep, counts = _Sweep(root), []
        configs = _HISTORIES[history](renamed)
        for phases in (*configs, configs[-1]):
            caplog.clear()
            run_experiment(sweep.experiment(*phases), dry_run=True)
            planned = plan_total(caplog)
            run_experiment(sweep.experiment(*phases))
            counts.append(len(sweep.launches()))
            ran = counts[-1] - sum(counts[-2:-1])
            assert "unresolved" in planned or f"would launch {ran} trial" in planned
        launched.append(counts)

    kept, new = launched
    assert new == kept
    assert new[-1] == new[-2]


@pytest.mark.parametrize("joined", [False, True], ids=["added-together", "joined-later"])
def test_dropped_neighbour_lends_no_trials(sweep: _Sweep, joined: bool) -> None:
    """The run stopped in the last trial of ``coarse``, two of which had crashed, before it reached ``fine``. No edit touched ``fine``, so without ``coarse`` it draws its four trials, whether both came in one config or ``fine`` joined later."""
    fine = _over(0.9, "fine")
    *_, held = values = _order(sweep, _over(1, "coarse", 5))
    for value in values[2:4]:
        (sweep.root / f"crash-{value}").touch()
    if joined:
        run_experiment(sweep.experiment(_over(1, "coarse", 2)))
    sweep.stop_at(sweep.experiment(_over(1, "coarse", 5), fine), signal.SIGINT, held)
    sweep.release()
    before = sweep.launches()
    assert [value for value, _ in before] == values

    run_experiment(sweep.experiment(fine))

    added = sweep.launches()[len(before) :]
    assert len(added) == 4 and not any(found for _, found in added)


@pytest.mark.parametrize("skipped", [False, True], ids=["edited-together", "from-phase"])
def test_search_added_beside_edited_one_is_new(sweep: _Sweep, skipped: bool) -> None:
    """``lr`` is narrowed and ``wide`` added, in one edit or, at the first range of ``lr``, by a run with ``--from-phase`` that skips it. Once ``lr`` is dropped and ``wide`` raised or renamed, it draws every trial it is short of, though the narrowed range lies inside its own."""

    def search(called: str, top: float, n_trials: int) -> Phase:
        return _range(called, 0, top).model_copy(update={"n_trials": n_trials})

    run_experiment(sweep.experiment(search("lr", 1 if skipped else 0.8, 4)))
    narrowed = search("lr", 0.6, 6)
    if skipped:
        run_experiment(sweep.experiment(narrowed))
    both = sweep.experiment(narrowed, search("wide", 1, 4))
    run_experiment(both, from_phase="wide" if skipped else None)
    launched = len(sweep.launches())

    run_experiment(sweep.experiment(search("wider" if skipped else "wide", 1, 9)))

    assert len(sweep.launches()) == launched + 5


@pytest.mark.parametrize("fixed", [0, 7], ids=["the-trainers-default", "another-value"])
def test_part_added_beside_new_fixed_value_is_new(sweep: _Sweep, fixed: int) -> None:
    """``lr`` keeps its name and gets a fixed value, whether that moves it to other inputs or writes down what the trainer used anyway. ``probe`` searches a part of the old range beside it and draws its four trials."""
    part = _range("probe", 0, 0.5)
    lr = _range("lr", 0, 1).model_copy(update={"n_trials": 8})
    run_experiment(sweep.experiment(lr))
    launched = len(sweep.launches())

    run_experiment(
        sweep.experiment(lr.model_copy(update={"fixed_overrides": {"width": fixed}}), part)
    )

    assert len(sweep.launches()) == launched + 4 + (8 if fixed else 0)


@pytest.mark.parametrize("beside", [True, False])
def test_unrun_phase_continues_dropped_checkpoint(sweep: _Sweep, beside: bool) -> None:
    """The run stopped in the value added to ``lr``, before it reached ``fine``. Without ``lr``, ``fine`` goes on from that value's checkpoint, as it does if the stopped config had no ``fine`` yet."""
    fine = _grid("fine", 4, 5)
    run_experiment(sweep.experiment(_grid("lr", 1, 2)))
    stopped = [_grid("lr", 1, 2, 4), *([fine] if beside else [])]
    sweep.stop_at(sweep.experiment(*stopped), signal.SIGINT, 4)
    sweep.release()
    before = sweep.launches()

    run_experiment(sweep.experiment(fine))

    assert sweep.launches() == [*before, (4, True), (5, False)]


def test_traded_names_keep_trials(sweep: _Sweep) -> None:
    """The run stopped in the second phase. After the trade, the first draws that phase's search and goes on from its checkpoint, and neither trains a finished value again."""
    first, held = _order(sweep, _grid("lr", 4, 5))
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2), _grid("other", 4, 5)), signal.SIGINT, held)
    sweep.release()
    before = sweep.launches()

    run_experiment(sweep.experiment(_grid("lr", 4, 5), _grid("other", 1, 2)))

    assert [value for value, _ in before[2:]] == [first, held]
    assert sweep.launches() == [*before, (held, True)]


def test_child_added_beside_rename_searches_in_full(sweep: _Sweep) -> None:
    """The parent of a new child is renamed in the same edit. The child searches another key, so it is no new name of the parent, and its range draws as many values as without the rename, though the parent's trials ran inside it."""
    space = {"optimizer": {"type": "categorical", "choices": ["adam", "muon"]}}
    run_experiment(sweep.experiment(_grid("optimizer", 1, 2, search_space=space)))
    launched = len(sweep.launches())
    child = _range("tune", 0, 2).model_copy(update={"inherits": ["first"]})

    winners = run_experiment(sweep.experiment(_grid("first", 1, 2, search_space=space), child))

    assert len(sweep.launches()) == launched + 3
    assert winners["tune"].attempt_id == winners["first"].attempt_id


def test_widening_two_grids_keeps_their_own_trials(sweep: _Sweep) -> None:
    """Reaching a neighbour's old range keeps each grid's own results even with phase-specific inputs."""

    def grids(high: int) -> Experiment:
        wide = _grid("wide", *range(1, high + 1))
        probe = _grid("probe", *range(1, high))
        experiment = sweep.experiment(wide, probe)
        command = f"RUN_GROUP={{phase}} {experiment.trial_command}"
        return experiment.model_copy(update={"trial_command": command})

    first = run_experiment(grids(3))
    before = sweep.launches()
    assert len(before) == 5
    for _ in range(2):
        grown = run_experiment(grids(4))
        assert sweep.launches() == [*before, (4, False), (3, False)]
        assert grown["probe"].attempt_id == first["probe"].attempt_id


def test_rename_leaves_equal_search_alone(sweep: _Sweep) -> None:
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
def test_renamed_narrowed_phase_waits_for_trainer(sweep: _Sweep, n_trials: int) -> None:
    """Two of three values finished and the controller was killed at the third. The new name searches that one and one of the others, so it needs the trainer's result and nothing else."""
    *finished, held = _order(sweep, _grid("lr", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2, 3)), signal.SIGKILL, held)

    sweep.finish_waiting(sweep.experiment(_grid("rate", finished[0], held, n_trials=n_trials)))

    assert [value for value, _ in sweep.launches()] == [*finished, held]


@pytest.mark.parametrize("restore", [False, True])
def test_prune_deletes_losers_of_former_name(sweep: _Sweep, restore: bool) -> None:
    """The renamed phase can prune its losers and replay its winner whether the former name returns or stays absent."""
    loser, _, held = _order(sweep, _grid("first", 1, 2, 3))
    sweep.stop_at(sweep.experiment(_grid("first", 1, 2, 3)), signal.SIGINT, held)
    sweep.release()
    second = _grid("second", 1, 2, 3, 4)
    edited = sweep.experiment(second)
    winner = run_experiment(edited)["second"]
    if restore:
        edited = sweep.experiment(_grid("first", 1, 2, 3), second)
        run_experiment(edited)
    launched = sweep.launches()
    config = str(write_experiment_config(sweep.root / "exp.yaml", edited))
    if not restore:
        preview = invoke_cli(["prune", config]).output
        assert "second: delete 3 of 4 trial directories" in preview
        assert str(winner.trial_dir) in preview

    pruned = invoke_cli(["prune", config, "--confirm"]).output

    assert "Deleted 3 trial directories" in pruned
    assert f"COMPLETE x={loser}" in pruned
    assert run_experiment(edited)["second"].attempt_id == winner.attempt_id
    assert sweep.launches() == launched


@pytest.mark.parametrize("number", [2, 1], ids=["same-name", "renumbered"])
def test_prune_keeps_checkpoint_after_renumbering(sweep: _Sweep, number: int) -> None:
    """The run stopped in ``phase2``. Then ``phase1`` was dropped, and ``phase2`` got a fixed value, which was taken back after a ``prune``. The stopped trial continues, also when ``phase2`` and ``phase3`` moved up."""
    first = _widths(0).model_copy(update={"name": "phase1"})
    whole = [first, _grid("phase2", 1, 2, 3), _numbered(3)]
    *_, held, _ = _order(sweep, *whole)
    sweep.stop_at(sweep.experiment(*whole), signal.SIGINT, held)
    sweep.release()
    before = sweep.launches()
    last, name = _numbered(number + 1), f"phase{number}"
    fixed = sweep.experiment(_grid(name, 1, 2, 3, fixed_overrides={"width": 1}), last)
    config = str(write_experiment_config(sweep.root / "exp.yaml", fixed))

    assert "Deleted 1 trial directory" in invoke_cli(["prune", config, "--confirm"]).output

    run_experiment(sweep.experiment(_grid(name, 1, 2, 3), last))
    assert sweep.launches() == [*before, (held, True), (0, False)]


def test_a_crash_spends_a_trial_of_one_new_phase(sweep: _Sweep) -> None:
    """Two phases now run the dropped name's search. The first goes on from it, so its crash stands, and the second trains the crashed value as a phase of its own does."""
    first, crashed = _order(sweep, _grid("lr", 1, 2))
    (sweep.root / f"crash-{crashed}").touch()
    run_experiment(sweep.experiment(_grid("lr", 1, 2)))
    (sweep.root / f"crash-{crashed}").unlink()

    run_experiment(sweep.experiment(_grid("one", 1, 2), _grid("two", 1, 2)))

    assert [value for value, _ in sweep.launches()] == [first, crashed, crashed]


def test_a_crash_is_not_counted_by_a_phase_that_stood_beside_it(sweep: _Sweep) -> None:
    """A sibling present at the crash spends its own trial to finish the matching checkpoint."""
    first, crashed = _order(sweep, _grid("lr", 1, 2))
    between, other = _grid("between", 9), _grid("other", 1, 2)
    (sweep.root / f"crash-{crashed}").touch()
    sweep.stop_at(sweep.experiment(_grid("lr", 1, 2), between, other), signal.SIGINT, 9)
    (sweep.root / f"crash-{crashed}").unlink()
    sweep.release()
    before = sweep.launches()

    run_experiment(sweep.experiment(_grid("lr", 1, 2, 3), between, other))

    assert before == [(first, False), (crashed, False), (9, False)]
    assert sweep.launches() == [*before, (3, False), (9, True), (crashed, True)]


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


def test_split_stepped_grid_keeps_the_shared_checkpoint(sweep: _Sweep) -> None:
    """A denser part of a split grid continues the interrupted point between the coarse grid's ends."""

    def grid(name: str, step: float, count: int) -> Phase:
        return _grid(
            name,
            n_trials=count,
            search_space={"x": {"type": "float", "low": 0.002, "high": 0.010, "step": step}},
        )

    sweep.stop_at(sweep.experiment(grid("lr", 0.002, 5)), signal.SIGINT, 0.006)
    sweep.release()
    before = sweep.launches()

    run_experiment(sweep.experiment(grid("coarse", 0.008, 2), grid("fine", 0.004, 3)))

    assert [found for value, found in sweep.launches()[len(before) :] if value == 0.006] == [True]


def test_split_repeat_values_keeps_the_checkpoint(sweep: _Sweep) -> None:
    """Each part of a continuous search continues the original repeat values it can run."""
    original = _range("lr", 1, 9, 0, 1, 2, 3, 4)
    held = _order(sweep, original)[0]
    sweep.stop_at(sweep.experiment(original), signal.SIGINT, held)
    sweep.release()
    before = len(sweep.launches())
    other = _range("other", 1, 9, 2, 3, 4)
    matching = _range("matching", 1, 9, 0, 1)

    run_experiment(sweep.experiment(other, matching))

    assert sweep.launches()[before:].count((held, True)) == 1


@pytest.mark.parametrize(
    ("search", "stop"),
    [
        ("whole", "interrupt"),
        ("draws-checkpoint", "interrupt"),
        ("draws-other", "interrupt"),
        ("whole", "timeout"),
        ("draws-checkpoint", "crash"),
    ],
)
def test_inserted_phase_continues_an_input_its_grid_draws(
    sweep: _Sweep, search: str, stop: str
) -> None:
    """An earlier phase continues a matching checkpoint without taking over the original search."""
    original = _grid("lr", 0, 1, 2, 3, 4)
    probe = _grid("probe", 2, 3)
    first, second = _order(sweep, probe)
    held = second if search == "draws-other" else first
    if stop == "interrupt":
        sweep.stop_at(sweep.experiment(original), signal.SIGINT, held)
        sweep.release()
    else:
        marker = "hold" if stop == "timeout" else "crash"
        flag = sweep.root / f"{marker}-{held}"
        flag.touch()
        run_experiment(
            sweep.experiment(original.model_copy(update={"timeout_seconds_per_trial": 1}))
        )
        flag.unlink()
    before = sweep.launches()
    if search != "whole":
        probe = probe.model_copy(update={"n_trials": 1, "allow_partial_grid": True})

    result = run_experiment(sweep.experiment(probe, original))

    if search != "whole":
        assert result["probe"].params == {"x": first}
    assert [found for value, found in sweep.launches()[len(before) :] if value == held] == [True]
    assert len(sweep.launches()) == 6
    if stop != "interrupt":
        rows = addressed_phase_study(sweep.experiment(original), "lr").trials
        assert [_trial_run_state(row) for row in rows if row.params["x"] == held][0] == "FAIL"
        run_experiment(sweep.experiment(probe, original))
        assert len(sweep.launches()) == 6


def test_split_mixed_search_keeps_the_best_matching_measurement(sweep: _Sweep) -> None:
    """A shared continuous axis cannot make a coarser integer axis cover the finer one."""

    def search(name: str, step: int, target: int) -> Phase:
        return Phase.model_validate(
            {
                "name": name,
                "n_trials": target,
                "gpu_policy": "none",
                "sampler": {"type": "random", "seed": 0},
                "search_space": {
                    "x": {"type": "int", "low": 1, "high": 5, "step": step},
                    "width": {"type": "float", "low": 0, "high": 50},
                },
            }
        )

    best = run_experiment(sweep.experiment(search("lr", 1, 4)))["lr"]
    assert best.params["x"] == 3
    before = sweep.launches()

    winners = run_experiment(sweep.experiment(search("coarse", 4, 1), search("fine", 2, 1)))

    assert winners["fine"].params == best.params
    assert winners["fine"].metric == best.metric
    assert sweep.launches() == before


@pytest.mark.parametrize(
    ("base", "sibling"),
    [
        ({"x": 0, "width": 0}, ()),
        ({"x": 0}, ()),
        ({"x": 3}, ()),
        ({"x": 0, "width": 0}, (1,)),
        ({"x": 0, "width": 0}, (0, 1)),
    ],
    ids=["base", "removed", "different", "split", "renamed-beside-new"],
)
def test_switching_search_keys_keeps_the_matching_base_configuration(
    sweep: _Sweep, base: dict[str, int], sibling: tuple[int, ...]
) -> None:
    """A partial search over a different key keeps only the trial matching the new trainer input."""
    original = run_experiment(sweep.experiment(_grid("p", 0, 1)))["p"]
    before = sweep.launches()
    changed = _grid(
        "p",
        n_trials=2,
        search_space={"width": {"type": "categorical", "choices": [0, -1, -2]}},
        allow_partial_grid=True,
    )

    phases = [_grid("coarse", *sibling), changed] if sibling else [changed]
    edited = sweep.experiment(*phases).model_copy(update={"trainer_config": base})
    winner = run_experiment(edited)["p"]
    if base["x"] == 0 and 0 not in sibling:
        assert winner.params == {"width": 0}
        assert winner.attempt_id == original.attempt_id
        assert sweep.launches() == [*before, (0, False)]
    else:
        assert winner.attempt_id != original.attempt_id
        assert sweep.launches() == [*before, (base["x"], False), (base["x"], False)]


@pytest.mark.parametrize(
    ("before", "after", "x", "width", "covered", "launches"),
    [
        ({}, {"optimizer": "adam"}, 0, 128, True, 4),
        ({}, {"optimizer": "sgd"}, 0, 128, False, 5),
        ({}, {"width": 128}, 0, 128, True, 4),
        ({"width": 128}, {}, 0, 128, True, 4),
        ({}, {"width": 64}, 0, 128, False, 5),
        ({}, {}, 0, 64, False, 5),
        ({}, {}, 1.0, 128, False, 4),
        ({}, {}, -0.0, 128, True, 4),
    ],
    ids=[
        "same-optimizer",
        "other-optimizer",
        "explicit",
        "implicit",
        "other-width",
        "new-base",
        "typed",
        "zero",
    ],
)
def test_a_sibling_covers_only_inputs_it_can_train(
    sweep: _Sweep,
    before: dict[str, object],
    after: dict[str, object],
    x: float,
    width: int,
    covered: bool,
    launches: int,
) -> None:
    """A split assigns the baseline to the sibling only if its resolved inputs match, however written."""

    def experiment(*phases: Phase, base_width: int) -> Experiment:
        """Supply the defaults in force when each grid ran."""
        return sweep.experiment(*phases).model_copy(
            update={"trainer_config": {"x": x, "width": base_width, "optimizer": "adam"}}
        )

    original = _grid("p", x, 2, fixed_overrides=before)
    first = run_experiment(experiment(original, base_width=128))["p"]
    sibling = _grid("coarse", int(x), 2, fixed_overrides=after)
    changed = _grid(
        "p",
        n_trials=2,
        search_space={"width": {"type": "categorical", "choices": [128, 64, 32]}},
        allow_partial_grid=True,
    )
    for _ in range(2):
        winners = run_experiment(experiment(sibling, changed, base_width=width))
        assert len(sweep.launches()) == launches
        if not covered:
            assert winners["p"].attempt_id == first.attempt_id
            assert winners["p"].params == {"width": 128}
        else:
            assert winners["coarse"].attempt_id == first.attempt_id
            assert winners["p"].params == {"width": 64}


@pytest.mark.parametrize("name", ["p", "renamed"])
def test_restoring_a_partial_search_keeps_the_intervening_winner(sweep: _Sweep, name: str) -> None:
    """Restoring the two-trial search of x also ranks x=0 measured by the intervening width search."""
    first = sweep.experiment(_grid("p", 0, 1, 2, n_trials=2, allow_partial_grid=True))
    assert run_experiment(first)["p"].params == {"x": 1}
    width = _grid(
        "p", n_trials=2, search_space={"width": {"type": "categorical", "choices": [0, -1]}}
    )
    measured = run_experiment(sweep.experiment(width))["p"]
    assert measured.params == {"width": 0}
    before = sweep.launches()

    back = sweep.experiment(first.phases[0].model_copy(update={"name": name}))
    for _ in range(2):
        restored = run_experiment(back)[name]
        assert restored.params == {"x": 0}
        assert restored.attempt_id == measured.attempt_id
        assert sweep.launches() == before


@pytest.mark.parametrize("edit", ["fixed", "widened", "outside", "renamed"])
def test_a_partial_search_ranks_all_matching_fixed_values(sweep: _Sweep, edit: str) -> None:
    """A search of width ranks the matching inputs from every earlier grid, even across a disjoint edit."""
    first = _grid("p", 0, 1, fixed_overrides={} if edit == "outside" else {"width": 0})
    original = run_experiment(sweep.experiment(first))["p"]

    def widths(*values: int) -> Phase:
        """Draw two widths with x set by the base."""
        return _grid(
            "p",
            n_trials=2,
            allow_partial_grid=True,
            search_space={"width": {"type": "categorical", "choices": [*values]}},
        )

    middle = (
        widths(-1, -2)
        if edit == "widened"
        else _grid("p", 0, 1, fixed_overrides={"width": 1 if edit == "outside" else -1})
    )
    run_experiment(sweep.experiment(middle))
    before = sweep.launches()
    name = "renamed" if edit == "renamed" else "p"
    if edit == "renamed":
        run_experiment(sweep.experiment(middle.model_copy(update={"name": name})))
    expanded = sweep.experiment(widths(0, -1, -2).model_copy(update={"name": name}))
    for _ in range(2):
        winner = run_experiment(expanded)[name]
        assert winner.params == {"width": 0}
        assert winner.attempt_id == original.attempt_id
        assert len(sweep.launches()) == len(before) + (edit == "outside")


def test_reintroduced_seeded_search_continues_its_matching_draw(sweep: _Sweep) -> None:
    """A seeded draw under a reused name can continue a checkpoint owned by the renamed search."""
    original = _range("lr", 1, 9)
    _, held, *_ = _order(sweep, original)
    sweep.stop_at(sweep.experiment(original), signal.SIGINT, held)
    sweep.release()
    coarse = _range("coarse", 1, 9).model_copy(update={"n_trials": 1})
    before = sweep.launches()
    run_experiment(sweep.experiment(coarse))
    assert sweep.launches() == before

    again = original.model_copy(update={"n_trials": 2})
    run_experiment(sweep.experiment(again, coarse))

    assert sweep.launches() == [*before, (held, True)]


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


def test_split_and_merged_search_keeps_trials(sweep: _Sweep) -> None:
    """One search over two optimizers becomes one phase per optimizer, and later one search again. Every trial counts wherever its input is searched, so each edit trains only the missing ones."""
    choices = {"optimizer": {"type": "categorical", "choices": ["a", "b"]}}

    def joint(n_trials: int) -> Phase:
        space = _range("joint", 0, 1).model_dump()["search_space"] | choices
        update = {"search_space": space, "n_trials": n_trials}
        return Phase.model_validate(_range("joint", 0, 1).model_dump() | update)

    run_experiment(sweep.experiment(joint(6)))
    arms = [_over(1, f"lr_{name}", 5, fixed_overrides={"optimizer": name}) for name in ("a", "b")]
    run_experiment(sweep.experiment(*arms))
    split = len(sweep.launches())
    run_experiment(sweep.experiment(joint(12)))

    assert (split, len(sweep.launches())) == (10, 12)


@pytest.mark.parametrize("edit", ["split", "beside"])
def test_crash_of_split_search_stays_spent(sweep: _Sweep, edit: str) -> None:
    """A new phase takes over the part of the range that ``lr`` no longer draws. The crash there has spent one of its trials, as it did before the split, whichever part comes first."""
    values = _order(sweep, _range("lr", 0, 1))
    low, high = ([value for value in values if (value > 0.5) == above] for above in (False, True))
    assert low and high
    (sweep.root / f"crash-{high[0]}").touch()
    run_experiment(sweep.experiment(_range("lr", 0, 1)))
    phases = [_over(0.5, "lr", len(low)), _over(1, "high", 4, low=0.5)]

    run_experiment(sweep.experiment(*(phases if edit == "split" else reversed(phases))))

    assert len(sweep.launches()) == 4 + 4 - len(high)


@pytest.mark.parametrize("sampler", ["random", "tpe", "cmaes"])
def test_swapped_phases_share_winner(sweep: _Sweep, sampler: str) -> None:
    """``width`` searched under the winner of ``x``, and now ``x`` searches under the winner of ``width``. Its seeded draws come to its old winner, which ran at that width before."""
    width = {"width": {"type": "float", "low": 0, "high": 1}}
    x = _range("x", 0, 1)
    second = Phase.model_validate(_range("width", 0, 1).model_dump() | {"search_space": width})
    x, second = (
        phase.model_copy(update={"sampler": Sampler(type=sampler, seed=0)}) for phase in (x, second)
    )

    run_experiment(sweep.experiment(x, second.model_copy(update={"inherits": ["x"]})))
    assert len(sweep.launches()) == 4 + 3
    swapped = sweep.experiment(second, x.model_copy(update={"inherits": ["width"]}))
    run_experiment(swapped)

    assert len(sweep.launches()) == (4 + 3) + (4 + 2)
    assert read_trial_tables(swapped).phases[1].taken == (("width", 2),)


@pytest.mark.parametrize("sampler", ["tpe", "cmaes"])
@pytest.mark.parametrize("parent", ["direct", "taken", "changed", "coarse"])
@pytest.mark.filterwarnings("error")
def test_chained_search_launches_at_once(
    sweep: _Sweep,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sampler: str,
    parent: str,
) -> None:
    """Independent samples and the inherited point keep workers busy. A fixed retest can require a wait."""
    caplog.set_level(logging.INFO)
    phases = [_range("x", 0, 1)]
    if parent not in ("direct", "coarse"):
        phases.append(
            Phase(
                name="mid",
                n_trials=1,
                gpu_policy="none",
                inherits=["x"],
                fixed_overrides={"width": 0.25} if parent == "changed" else {},
            )
        )
    width = {"width": {"type": "float", "low": 0, "high": 1}}
    fields = {
        "n_trials": 12,
        "n_jobs": 2,
        "allow_no_gpu_isolation": True,
        "inherits": [phases[-1].name],
    }
    second = Phase.model_validate(
        _range("width", 0, 1).model_dump()
        | {"search_space": width, "sampler": {"type": sampler, "seed": 0}, **fields}
    )
    if parent == "coarse":
        second = Phase.model_validate(
            second.model_dump()
            | {"inherits": [], "search_space": {"x": {"type": "float", "low": 0.001, "high": 1}}}
        )
    winners = run_experiment(sweep.experiment(*phases))
    if parent == "taken":
        assert winners["mid"].attempt_id == winners["x"].attempt_id
    both = sweep.experiment(*phases, second)
    before = len(sweep.launches())
    batches: list[int] = []

    def batch(
        experiment: Experiment,
        phase: Phase,
        study: optuna.Study,
        others: Sequence[optuna.Study],
        lending: Lending,
    ) -> int:
        batches.append(launch_batch(experiment, phase, study, others, lending))
        return batches[-1]

    monkeypatch.setattr("phasesweep.engine.phase.launch_batch", batch)
    run_experiment(both, dry_run=True)
    run_experiment(both)

    if parent == "coarse":
        assert batches == [12]
        assert "would launch 12 trials" in plan_total(caplog)
        assert len(sweep.launches()) - before == 12
        return
    if parent == "changed":
        assert batches == [2, 2, 2, 2, 2, 1]
        assert any("width  would launch 10 to 11 trials" in line for line in plan_lines(caplog))
    else:
        assert batches == [11]
        assert "would launch 11 trials" in plan_total(caplog)
    assert len(sweep.launches()) - before == 11


def test_child_of_split_search_goes_on(sweep: _Sweep) -> None:
    """The search over two optimizers had a child. Each optimizer gets a phase and a child now, and the child under the old winner goes on from the old child's trials, wherever it stands in the config."""
    choices = {"optimizer": {"type": "categorical", "choices": ["a", "b"]}}
    width = {"width": {"type": "float", "low": 0, "high": 1}}

    def child(name: str, parent: str) -> Phase:
        fields = {"search_space": width, "inherits": [parent]}
        return Phase.model_validate(_range(name, 0, 1).model_dump() | fields)

    space = _range("joint", 0, 1).model_dump()["search_space"] | choices
    joint = _range("joint", 0, 1).model_dump() | {"search_space": space, "n_trials": 6}
    winners = run_experiment(sweep.experiment(Phase.model_validate(joint), child("wd", "joint")))
    best = winners["joint"].params["optimizer"]
    names = sorted(("a", "b"), key=lambda name: name == best)
    arms = [_over(1, f"lr_{name}", 3, fixed_overrides={"optimizer": name}) for name in names]
    children = [child(f"wd_{name}", f"lr_{name}") for name in names]

    after = run_experiment(sweep.experiment(*arms, *children))

    assert after[f"wd_{best}"].params == winners["wd"].params
    assert after[f"wd_{best}"].metric == winners["wd"].metric


def test_status_counts_own_trials(sweep: _Sweep) -> None:
    """Two searches trade names. ``status`` counts the trials that each goes on from, not those that its name had before."""
    run_experiment(sweep.experiment(_over(1, "a"), _over(0.5, "b")))
    traded = sweep.experiment(_over(0.5, "a"), _over(1, "b"))

    notices = inspect_status(traded, validate_ledger(traded)).refusals

    assert ["up to 4 " in str(notice) for notice in notices.values()] == [True, True]


def test_prune_beside_seeded_search(sweep: _Sweep) -> None:
    """A seeded draw of one range could land on a trial of the other. It takes the score, which no directory has to hold, so only the winners keep theirs."""
    both = sweep.experiment(_over(1, "wide"), _over(0.6, "part", low=0.1))
    run_experiment(both)
    config = str(write_experiment_config(sweep.root / "exp.yaml", both))

    assert "Deleted 6 trial directories" in invoke_cli(["prune", config, "--confirm"]).output
