"""A phase whose search space gains values keeps its finished trials, retries and failure limit included."""

from __future__ import annotations

import signal
from pathlib import Path
from typing import Literal

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, Repeats, Sampler
from phasesweep.engine.errors import NoFeasibleTrialError, PhaseAbortRefusedError
from phasesweep.engine.fingerprints import _verify_fingerprint
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase
from phasesweep.engine.optuna import _build_sampler, _suggest_all
from phasesweep.engine.state import RERUN_OF_ATTR, Winner
from phasesweep.evidence.models import RequiredFileGate
from phasesweep.runtime.json import JsonObject, JsonValue
from tests.conftest import (
    addressed_phase_study,
    make_experiment,
    parent_child_experiment,
    write_flaky_trainer,
    write_trainer,
)
from tests.recovery_helpers import RerunHarness

_ORIGINAL = [1e-4, 3e-4, 1e-3, 3e-3]
_GROWN = [1e-5, *_ORIGINAL, 1e-2, 3e-2]


def _trainer(tmp_path: Path, *failing: float) -> tuple[Path, Path]:
    """Write a trainer that logs its ``--lr``, exits nonzero at the ``failing`` ones and scores the others by it."""
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, sys
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        ap.add_argument("--lr", type=float)
        args, _ = ap.parse_known_args()
        with Path({str(calls)!r}).open("a") as log:
            log.write(repr(args.lr) + "\\n")
        if args.lr in {failing!r}:
            sys.exit(1)
        print(f"x={{args.lr}}")
        """,
    )
    return trainer, calls


def _calls(calls: Path) -> list[float]:
    """Read the lr of every trainer call so far, in call order."""
    return [float(line) for line in calls.read_text().split()]


def _phase(values: list[float], key: str = "lr", **fields: JsonValue) -> Phase:
    """Build phase ``p``, a full seeded grid over ``values`` unless ``fields`` say otherwise."""
    return Phase(
        name="p",
        gpu_policy="none",
        search_space={key: CategoricalParam(type="categorical", choices=values)},
        **{
            "sampler": Sampler(type="grid", seed=0),
            "n_trials": len(values),
            "max_consecutive_failures": 3,
            **fields,
        },
    )


def _child_draws(baseline: int) -> list[dict[str, object]]:
    """List the draws of a child grid with two repeats that searches ``y`` and inherits it at ``baseline``."""
    cells = [0, 1, 2, 3]
    space: JsonObject = {"y": {"type": "categorical", "choices": [*cells]}}
    experiment = parent_child_experiment(
        Path("unused"),
        Path("unused"),
        child={
            "repeats": {"key": "seed", "values": [1, 2]},
            "n_trials": len(cells) * 2,
            "search_space": space,
        },
        trainer_config={"y": baseline},
    )
    phase = experiment.phase("c")
    winner = Winner(trial_number=0, params={"x": 2}, effective_overrides={"x": 2}, metric=0.5)
    study = optuna.create_study(
        sampler=_build_sampler(phase.sampler, phase.search_space, repeats=phase.repeats)
    )
    _verify_fingerprint(study, experiment, phase, {"p": winner})
    study.optimize(lambda trial: len(_suggest_all(trial, phase)), n_trials=phase.n_trials)
    return [trial.params for trial in study.trials]


def test_a_child_grid_draws_the_configuration_it_inherits_first() -> None:
    """The configuration a child inherits comes first in its grid with its whole repeat group, and the other cells keep the seeded shuffle."""
    shuffled = _child_draws(9)
    assert shuffled[0]["y"] != 0

    start = [draw for draw in shuffled if draw["y"] == 0]
    others = [draw for draw in shuffled if draw["y"] != 0]
    assert _child_draws(0) == [*start, *others]


@pytest.mark.integration
def test_grown_grid_resumed_after_an_interruption_covers_each_new_cell_once(
    harness: RerunHarness,
) -> None:
    """A grown grid whose run is interrupted on a new cell resumes and measures every cell exactly once."""
    key = "optimizer.lr"
    run_experiment(harness.experiment("interrupted", _phase(_ORIGINAL, key)))
    grown = harness.experiment("interrupted", _phase(_GROWN, key))
    config = harness.config(grown)

    harness.interrupt(config, len(_ORIGINAL) + 1, signal.SIGINT)
    harness.complete(config)

    trials = _latest(grown)
    complete = [t for t in trials if t.state.name == "COMPLETE"]
    assert sorted(t.params[key] for t in complete) == sorted(_GROWN)
    assert [t.user_attrs[RERUN_OF_ATTR] for t in trials if RERUN_OF_ATTR in t.user_attrs] == [
        len(_ORIGINAL) + 1
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("repeats", "crashes", "targets", "added", "beyond"),
    [
        (0, (0, 2), (4, 5, 5), 1, 0),
        (0, (0, 2), (4, 5, 4), 1, 0),
        (2, (1, 4), (6, 7, 8), 1, 0),
        (2, (1, 4), (6, 7, 7), 1, 0),
        (2, (1, 4), (5, 6, 6), 1, 1),
        (3, (1, 3), (5, 6, 8), 0, 0),
    ],
    ids=[
        "grid-value",
        "grid-value-lowered",
        "repeats-value",
        "repeats-value-alone",
        "repeats-value-alone-in-room-for-its-draws",
        "repeats-raise",
    ],
)
def test_an_interrupted_retry_goes_on_beside_the_values_that_an_edit_adds(
    harness: RerunHarness,
    repeats: int,
    crashes: tuple[int, int],
    targets: tuple[int, int, int],
    added: int,
    beyond: int,
) -> None:
    """One value crashed in both its tries, and Ctrl-C cut the third. The next run trains every draw that a value or a raise adds, beyond ``n_trials`` if the crashes used it up, and that retry where ``n_trials`` has room for it."""
    values = [1e-4, 3e-4, 1e-3][: 3 - added]

    def config(target: int, *more: float) -> Path:
        phase = _phase([*values, *more], "optimizer.lr", n_trials=target)
        if repeats:
            phase = phase.model_copy(
                update={
                    "sampler": Sampler(type="random", seed=0),
                    "repeats": Repeats(key="seed", values=list(range(repeats))),
                }
            )
        return harness.config(harness.experiment("cut", phase))

    marks = [harness.gate / f"crash-{launch}" for launch in crashes]
    for mark in marks:
        mark.touch()
    harness.spawn(config(targets[0])).wait(timeout=60)
    spent = crashes[1] + 1
    harness.interrupt(config(targets[1]), spent, signal.SIGINT)
    harness.release()
    for mark in marks:
        mark.unlink()
    harness.complete(config(targets[2], *[1e-2][:added]))

    launched = len(list((harness.gate / "launches").glob("*/*")))
    assert launched == targets[2] + 1 + beyond


@pytest.mark.integration
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL], ids=["ctrl-c", "killed"])
@pytest.mark.parametrize("repeats", [0, 2], ids=["grid", "repeats"])
def test_an_edit_at_a_lowered_target_leaves_a_stopped_retry_waiting(
    harness: RerunHarness, repeats: int, sig: signal.Signals
) -> None:
    """One value crashed, and its retry was stopped. A target lowered to the number of draws has no room for the retry, and an edit there that changes no trainer input launches nothing. The next raise by one continues the retry in its directory."""

    def config(target: int, *values: float) -> Path:
        phase = _phase([*values], "optimizer.lr", n_trials=target)
        if repeats:
            update = {
                "sampler": Sampler(type="random", seed=0),
                "repeats": Repeats(key="seed", values=list(range(repeats))),
            }
            phase = phase.model_copy(update=update)
        return harness.config(harness.experiment("cut", phase))

    def counts() -> tuple[int, int]:
        started = list((harness.gate / "launches").glob("*/*"))
        return len(started), len(list((harness.root / "cut").glob("**/trial_*")))

    values = [1e-4, 3e-4]
    draws = len(values) * max(1, repeats)
    crash = harness.gate / "crash-0"
    crash.touch()
    harness.interrupt(config(draws + 1, *values), draws, sig)
    crash.unlink()
    launched, directories = counts()
    assert launched == draws + 1

    # The survivor of a kill still holds its gate, so the run has to stop it.
    harness.complete(config(draws, *reversed(values)))
    assert counts() == (launched, directories)
    harness.release()
    harness.complete(config(draws + 1, *reversed(values)))
    assert counts() == (launched + 1, directories)


def _latest(experiment: Experiment) -> list[optuna.trial.FrozenTrial]:
    """Read the trials of the study phase ``p`` started last."""
    storage = _resolve_storage(experiment.resolved_storage)
    return studies_of_phase(storage, experiment.experiment, "p")[-1].get_trials()


@pytest.mark.integration
def test_a_spent_retry_leaves_the_added_values_their_trials(tmp_path: Path) -> None:
    """A grid of four values, one of which failed twice, gains three. ``n_trials`` for the seven values tries the three, and one more counts the second failure instead of training that value again."""
    trainer, calls = _trainer(tmp_path, _ORIGINAL[0])

    def run(values: list[float], n_trials: int) -> list[float]:
        before = len(_calls(calls)) if calls.exists() else 0
        phase = _phase(values, n_trials=n_trials)
        run_experiment(make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase]))
        return sorted(_calls(calls)[before:])

    assert run(_ORIGINAL, 5) == sorted([*_ORIGINAL, _ORIGINAL[0]])
    assert run(_GROWN, 7) == sorted(set(_GROWN) - set(_ORIGINAL))
    assert run(_GROWN, 8) == []


@pytest.mark.integration
def test_a_value_added_without_a_raise_trains_alone(tmp_path: Path) -> None:
    """All three values of a grid crashed, and ``n_trials`` paid for retries of two, which scored. A fourth value trains alone under the same ``n_trials``, which the retries had used up. The third value is retried once ``n_trials`` is above the six trials spent."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=3)

    def launched(values: list[float], n_trials: int) -> int:
        before = len(calls.read_text().splitlines()) if calls.exists() else 0
        phase = _phase(values, "x", n_trials=n_trials, max_consecutive_failures=9)
        run_experiment(make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase]))
        return len(calls.read_text().splitlines()) - before

    assert launched(_ORIGINAL[:3], 5) == 5
    assert launched(_ORIGINAL, 5) == 1
    assert launched(_ORIGINAL, 6) == 0
    assert launched(_ORIGINAL, 7) == 1


@pytest.mark.integration
def test_a_value_removed_again_leaves_the_retry_that_made_room_for_it_spent(tmp_path: Path) -> None:
    """Two of three values crashed, and a raise by one retried the first. A fourth value under the same ``n_trials`` takes the trial of that crash. Once the value is gone again, beside a gate that every trial passes, the crash holds its trial and the second value gets no retry."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=2)
    gate = RequiredFileGate(type="required_file", path="stdout.log")

    def launched(values: list[float], n_trials: int, *gates: RequiredFileGate) -> int:
        before = len(calls.read_text().splitlines()) if calls.exists() else 0
        phase = _phase(values, "x", n_trials=n_trials, max_consecutive_failures=9)
        phase = phase.model_copy(update={"gates": [*gates]})
        run_experiment(make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase]))
        return len(calls.read_text().splitlines()) - before

    assert launched(_ORIGINAL[:3], 3) == 3
    assert launched(_ORIGINAL[:3], 4) == 1
    assert launched(_ORIGINAL, 4) == 1
    assert launched(_ORIGINAL[:3], 4, gate) == 0
    assert launched(_ORIGINAL[:3], 5, gate) == 1


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["grid", "random"])
def test_a_value_added_beside_a_repeats_spent_retry_is_tried(
    tmp_path: Path, sampler: Literal["grid", "random"]
) -> None:
    """One member of a repeat group crashed and its retry scored. A fourth value under ``n_trials`` for all four groups trains both its members."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    def run(values: list[float], n_trials: int) -> list[optuna.trial.FrozenTrial]:
        phase = _phase(
            values,
            "x",
            n_trials=n_trials,
            repeats={"key": "seed", "values": [0, 1]},
        ).model_copy(update={"sampler": Sampler(type=sampler, seed=0)})
        experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
        run_experiment(experiment)
        return _latest(experiment)

    values = [1.0, 2.0, 3.0, 4.0]
    run(values[:3], 6)
    run(values[:3], 7)
    trials = run(values, 8)

    complete = [row.params["x"] for row in trials if row.state.name == "COMPLETE"]
    assert sorted(complete) == sorted(values * 2)
    assert len(calls.read_text().splitlines()) == 7 + 2


@pytest.mark.integration
def test_an_edit_after_a_widening_gives_no_repeat_retry_back(harness: RerunHarness) -> None:
    """Ctrl-C cut the last member of two repeat groups out of three, which then crashed once before it scored. Values added since brought one more group. The retry they were drawn beside stays spent, so reversing the repeat values trains nothing."""
    values = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

    def config(target: int, count: int, *seeds: int) -> Path:
        phase = _phase(values[:count], "optimizer.lr", n_trials=target).model_copy(
            update={
                "sampler": Sampler(type="random", seed=0),
                "repeats": Repeats(key="seed", values=[*seeds]),
            }
        )
        return harness.config(harness.experiment("widened", phase))

    (harness.gate / "crash-4").touch()
    harness.interrupt(config(4, 3, 0, 1), 3, signal.SIGINT)
    harness.release()
    for target, count in ((5, 3), (6, 5), (8, 5)):
        harness.complete(config(target, count, 0, 1))
    launched = [*(harness.gate / "launches").glob("*/*")]
    assert len(launched) == 4 + 2 + 2

    harness.complete(config(8, 5, 1, 0))

    assert len([*(harness.gate / "launches").glob("*/*")]) == len(launched)


@pytest.mark.integration
def test_values_added_to_a_stopped_phase_continue_it_once(tmp_path: Path) -> None:
    """A phase that its failure limit stopped goes on when it gains values, and stops again after as many failures. The same config is then refused."""
    trainer, calls = _trainer(tmp_path, *_GROWN)

    def experiment(values: list[float]) -> Experiment:
        phase = _phase(values, max_consecutive_failures=2)
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment(_ORIGINAL))
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment(_GROWN))
    for _ in range(2):
        with pytest.raises(PhaseAbortRefusedError):
            run_experiment(experiment(_GROWN))

    assert len(_calls(calls)) == len(set(_calls(calls))) == 4


@pytest.mark.integration
def test_a_stop_past_the_retries_that_used_n_trials_up_counts_every_value(tmp_path: Path) -> None:
    """Four crashes of two values use ``n_trials`` up, and two of three added values crash. The stop counts its six trials against the seven that try every value."""
    trainer, calls = _trainer(tmp_path, *_GROWN)

    def experiment(values: list[float], limit: int) -> Experiment:
        phase = _phase(values, n_trials=5, max_consecutive_failures=limit)
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment(_ORIGINAL[:2], 9))
    grown = experiment(_GROWN[:5], 2)
    with pytest.raises(NoFeasibleTrialError, match="stopped after 6 of 7 trials"):
        run_experiment(grown)
    with pytest.raises(PhaseAbortRefusedError, match="earlier run after 6 of 7 trials"):
        run_experiment(grown)

    assert len(_calls(calls)) == 6


@pytest.mark.integration
@pytest.mark.parametrize(
    ("values", "crashes", "target", "edited", "added", "finished"),
    [
        ([1.0, 2.0, 3.0, 4.0], [4, 5], 5, 3, 1, 3),
        ([1.0, 2.0, 3.0, 4.0, 5.0], [1], 9, 9, 3, 10),
    ],
    ids=["room-for-one-configuration", "room-for-three"],
)
def test_an_added_repeat_value_trains_only_the_missing_repeat_of_the_best_configurations(
    tmp_path: Path,
    values: list[float],
    crashes: list[int],
    target: int,
    edited: int,
    added: int,
    finished: int,
) -> None:
    """Seeded random retried a crash and then gains a repeat value. As many of the best configurations as ``n_trials`` holds whole get their missing repeat, beyond ``n_trials`` by what the retries cost, and no pair of configuration and repeat that scored trains again."""
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, sys
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--lr", type=float)
        ap.add_argument("--seed", type=int)
        args, _ = ap.parse_known_args()
        with Path({str(calls)!r}).open("a+") as log:
            log.seek(0)
            launch = len(log.readlines()) + 1
            print(args.lr, args.seed, file=log)
        if launch in {crashes!r}:
            sys.exit(1)
        print(f"x={{args.lr}}")
        """,
    )

    def experiment(n_trials: int, seeds: int) -> Experiment:
        phase = _phase(
            values,
            n_trials=n_trials,
            max_consecutive_failures=9,
            sampler={"type": "random", "seed": 0},
            repeats={"key": "seed", "values": [*range(seeds)]},
        )
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    run_experiment(experiment(target, 2))
    before = calls.read_text().splitlines()
    assert len(before) == target
    grown = experiment(edited, 3)
    winner = run_experiment(grown)["p"]

    launched = calls.read_text().splitlines()[target:]
    assert len(launched) == added and {line.split()[1] for line in launched} == {"2"}
    assert winner.params["lr"] == min(float(line.split()[0]) for line in launched)
    assert len(addressed_phase_study(grown).trials) == finished
    run_experiment(grown)
    assert len(calls.read_text().splitlines()) == target + added
