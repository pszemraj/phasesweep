"""Within one experiment, a trainer input whose training finished is never trained again."""

from __future__ import annotations

import csv
import itertools
import json
import logging
import re
import signal
from pathlib import Path
from typing import NamedTuple

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine import optuna as optuna_ops
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.fingerprints import _identity_payload
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import ATTEMPT_ID_ATTR, RERUN_OF_ATTR
from phasesweep.engine.trainings import drawn_params, trained_input
from phasesweep.runtime.json import JsonObject, JsonValue, json_object
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    held_run,
    json_key_metric,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.plan_helpers import plan_lines

#: The trainer's configuration before any phase tunes it.
_BASE: JsonObject = {"x": 1, "y": 0, "z": 0, "seed": 0}


def _grid(name: str, key: str, *choices: JsonValue, **fields: JsonValue) -> JsonObject:
    """Search a key's values, each once per ``seeds`` value if that is among the fields."""
    seeds = fields.pop("seeds", None)
    repeated: JsonObject = {}
    count = len(choices)
    if isinstance(seeds, list):
        repeated = {
            "repeats": {"key": "seed", "values": seeds, "reduce": fields.pop("reduce", "mean")}
        }
        count *= len(seeds)
    return {
        "name": name,
        "n_trials": count,
        "sampler": {"type": "grid"},
        "search_space": {key: {"type": "categorical", "choices": [*choices]}},
        **repeated,
        **fields,
    }


def _drawn(sampler: str, high: float, n_trials: int) -> JsonObject:
    """Search ``x`` from 0 to ``high`` with a seeded sampler."""
    return {
        "name": "p",
        "n_trials": n_trials,
        "sampler": {"type": sampler, "seed": 0},
        "search_space": {"x": {"type": "float", "low": 0.0, "high": high}},
    }


def _part(high: int, n_trials: int, **fields: JsonValue) -> JsonObject:
    """Search ``n_trials`` of the integers from 1 to ``high`` with a seeded TPE."""
    space: JsonObject = {"x": {"type": "int", "low": 1, "high": high}}
    return {**_drawn("tpe", 0.0, n_trials), "name": "q", "search_space": space, **fields}


def _p(*choices: JsonValue, **fields: JsonValue) -> JsonObject:
    """The first phase, which searches ``x`` and selects 2 of 1, 2 and 4."""
    return _grid("p", "x", *(choices or (1, 2, 4)), **fields)


def _c(*choices: JsonValue, **fields: JsonValue) -> JsonObject:
    """Its child, which searches ``y`` and selects -1 of 0 and -1."""
    fields.setdefault("inherits", ["p"])
    return _grid("c", "y", *(choices or (0, -1)), **fields)


class Step(NamedTuple):
    """One config, run once."""

    phases: list[JsonObject]
    #: The launches it needs, given the steps before it.
    needed: int
    #: Whether a value an earlier phase has yet to select leaves the dry run with an upper bound instead of the count.
    open: bool = False
    trainer_config: JsonObject = _BASE
    key: str = "loss"
    crash_x: tuple[float, ...] = ()


def _trainer(tmp_path: Path, *, hold_x: float | None = None) -> Path:
    """Drop a trainer that logs each launch's input, crashes at each x in ``crash``, and scores best near x=2 and at the lowest y and z."""
    started = tmp_path / "started"
    return write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        for name in ("x", "y", "z", "seed"):
            ap.add_argument("--" + name, type=float)
        args = ap.parse_args()
        with open({str(tmp_path / "launches")!r}, "a") as handle:
            handle.write(json.dumps([args.x, args.y, args.z, args.seed]) + "\\n")
        crash = Path({str(tmp_path / "crash")!r})
        if crash.exists() and args.x in json.loads(crash.read_text()):
            sys.exit(1)
        if args.x == {hold_x!r} and not Path({str(started)!r}).exists():
            {announce_start(started)}
            time.sleep(60)
        loss = (args.x - 2.2) ** 2 + args.y + args.z + 0.01 * args.seed
        Path(args.out).write_text(json.dumps({{"loss": loss, "loss2": 2 * loss}}))
        """,
    )


def _launched(tmp_path: Path) -> list[str]:
    """Return the input of every launch so far, in order."""
    log = tmp_path / "launches"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def _experiment(
    tmp_path: Path, step: Step, execution: ExecutionContext | None = None
) -> Experiment:
    """Build a step's experiment, every step of a test in one ledger."""
    return make_experiment(
        persistent=tmp_path,
        trainer=tmp_path / "trainer.py",
        metric=json_key_metric(step.key),
        trainer_config=step.trainer_config,
        phases=[
            Phase.model_validate({"gpu_policy": "none", "max_consecutive_failures": 5, **phase})
            for phase in step.phases
        ],
        execution=execution,
    )


def _counted(experiment: Experiment, caplog: pytest.LogCaptureFixture) -> tuple[int, int]:
    """Return the fewest and the most launches a dry run announces, if no trial fails."""
    caplog.clear()
    run_experiment(experiment, dry_run=True)
    least = most = 0
    for phase in experiment.phases:
        verdict = next(line for line in plan_lines(caplog) if line.startswith(f"{phase.name}  "))
        if "launch count unresolved" in verdict:
            most += phase.n_trials
            continue
        counts = re.search(r"would launch (\d+)(?: to (\d+))? trial", verdict)
        if counts is None:
            assert re.search(r"launch none|nothing to run", verdict), verdict
            continue
        least += int(counts[1])
        most += int(counts[2] or counts[1])
    return least, most


_TWO_FIELDS: JsonObject = {
    "x": {"type": "categorical", "choices": [1, 2, 4]},
    "y": {"type": "categorical", "choices": [0, -1]},
}
_AUDIT: JsonObject = {
    "name": "audit",
    "inherits": ["p"],
    "n_trials": 3,
    "sampler": {"type": "grid"},
    "search_space": {},
    "repeats": {"key": "seed", "values": [0, 1, 2]},
}
_TPE: JsonObject = {"sampler": {"type": "tpe", "seed": 0}}
_RANDOM: JsonObject = {"sampler": {"type": "random", "seed": 0}}
#: Refuses the result of a trainer that finished at x=4 or above.
_REFUSES_4: JsonObject = {
    "gates": [{"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 3.0}]
}
_FAMILY = Step([_p(), _c()], 3 + 1)


@pytest.mark.integration
@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([_FAMILY, Step([_p(2, 4), _c()], 0)], id="value-removed"),
        pytest.param(
            [_FAMILY, Step([_p(2, 4), _c()], 0), Step([_p(), _c()], 0)], id="value-removed-and-back"
        ),
        pytest.param([_FAMILY, Step([_p(2, 4, 5), _c()], 1, open=True)], id="value-swapped"),
        pytest.param(
            [Step([_p(1.5, 2.5)], 2), Step([_p(0, 1.5, 2.5)], 1)], id="integer-added-among-floats"
        ),
        pytest.param([Step([_p("1", "2")], 2), Step([_p("1", "2", "4")], 1)], id="text-added"),
        pytest.param(
            [Step([_p(**_TPE)], 3), Step([_p(1, 2, 4, 5, **_TPE)], 1)], id="value-added-under-tpe"
        ),
        pytest.param(
            [Step([_p(**_RANDOM)], 3), Step([_p(1, 2, 4, 5, **_RANDOM)], 1)],
            id="value-added-under-random",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 4, 5, **_RANDOM, seeds=[0, 1], n_trials=4)], 4),
                Step([_p(1, 2, 4, 5, **_RANDOM, seeds=[0, 1, 2], n_trials=6)], 2),
            ],
            id="repeat-added-to-part-of-a-search",
        ),
        pytest.param(
            [_FAMILY, Step([_p(sampler={"type": "grid", "seed": 7}), _c()], 0)], id="grid-seeded"
        ),
        pytest.param(
            [Step([_p(seeds=[0, 1])], 6), Step([_p(seeds=[0, 1, 2])], 3)], id="repeat-added"
        ),
        pytest.param(
            [Step([_p(seeds=[0, 1])], 6), Step([_p(seeds=[1, 0])], 0)], id="repeats-reordered"
        ),
        pytest.param([Step([_p()], 3), Step([_p(seeds=[0, 1])], 3)], id="repeats-turned-on"),
        pytest.param(
            [_FAMILY, Step([_p(), _c(fixed_overrides={"z": 0})], 0)], id="base-value-fixed"
        ),
        pytest.param(
            [
                Step([_p(), _c(fixed_overrides={"z": 0})], 3 + 1),
                Step([_p(), _c(fixed_overrides={"z": 1})], 2),
                Step([_p(), _c(fixed_overrides={"z": 0})], 0),
            ],
            id="fixed-value-changed-and-back",
        ),
        pytest.param(
            [_FAMILY, Step([_grid("q", "x", 1, 2, 4), _c(inherits=["q"])], 0)], id="phase-renamed"
        ),
        pytest.param(
            [Step([_p()], 3), Step([_p(), _grid("q", "x", 1, 2, 4, 5)], 1)],
            id="phase-copied-with-a-value",
        ),
        pytest.param([Step([_p(), _AUDIT], 3 + 2)], id="winner-over-seeds"),
        pytest.param(
            [Step([_p(), _grid("finalists", "x", 2, 4, seeds=[0, 1])], 3 + 2)],
            id="finalists-over-seeds",
        ),
        pytest.param([Step([_p(), _grid("fine", "x", 2, 3, 5)], 3 + 2)], id="fine-grid"),
        pytest.param(
            [Step([_p(1, 2), _c(inherits=[]), _grid("e", "z", 0, 1)], 2 + 1 + 1)],
            id="one-factor-at-a-time",
        ),
        pytest.param(
            [
                Step(
                    [_p(1, 2), _c(), _grid("again", "x", 1, 2, fixed_overrides={"y": -1})],
                    2 + 1 + 1,
                    open=True,
                )
            ],
            id="second-pass",
        ),
        pytest.param(
            [Step([_p(seeds=[0, 1]), _c(seeds=[0, 1], reduce="median")], 6 + 2)],
            id="child-reduces-differently",
        ),
        pytest.param(
            [
                _FAMILY,
                Step([_grid("front", "z", 0, 1), _p(inherits=["front"]), _c()], 1, open=True),
            ],
            id="phase-added-at-the-front",
        ),
        pytest.param(
            [
                Step([_p(), _c(), _grid("e", "z", 0, 1, inherits=["c"])], 3 + 1 + 1),
                Step([_p(), _grid("e", "z", 0, 1, inherits=["p"])], 1),
            ],
            id="middle-phase-removed",
        ),
        pytest.param(
            [_FAMILY, Step([_c(inherits=[], fixed_overrides={"x": 2})], 0)],
            id="parent-removed-and-winner-fixed",
        ),
        pytest.param(
            [_FAMILY, Step([_c(inherits=[])], 0, trainer_config={**_BASE, "x": 2})],
            id="parent-removed-and-winner-in-base",
        ),
        pytest.param(
            [Step([_p(), _c(gates=[{"type": "required_file", "path": "r.json"}])], 3 + 1)],
            id="gate-on-the-child-alone",
        ),
        pytest.param([Step([_p(), _c(0.0, -1.0)], 3 + 1)], id="zero-spelled-as-a-float"),
        pytest.param(
            [
                Step([_p()], 3),
                Step([{**_p(), "n_trials": 6, "search_space": _TWO_FIELDS}], 3),
                Step([_p()], 0),
            ],
            id="second-field-added-and-removed",
        ),
        pytest.param(
            [Step([_p()], 3, crash_x=(4,)), Step([_p(1, 2)], 0)], id="crashing-value-removed"
        ),
        pytest.param(
            [Step([_p()], 3, crash_x=(4,)), Step([_p(2, 4)], 0)], id="crashing-value-kept"
        ),
        pytest.param(
            [
                Step([_p()], 3, crash_x=(1, 2)),
                Step([_p(n_trials=5)], 2, crash_x=(1, 2)),
                Step([_p(1, 2, 4, 5, n_trials=5)], 1),
                Step([_p(1, 2, 4, 5, n_trials=7)], 2),
            ],
            id="both-values-that-crashed-twice-retried-after-one-was-added",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 4, 5)], 4, crash_x=(1, 2)),
                Step([_p(1, 2, 4, 5, n_trials=6)], 2, crash_x=(1, 2)),
                Step([_p()], 0),
                Step([_p(n_trials=5)], 2),
            ],
            id="both-values-that-crashed-twice-retried-after-one-was-removed",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 4, 5)], 4, crash_x=(1, 2, 4)),
                Step([_p(1, 2, 4, 5, n_trials=5)], 1, crash_x=(1, 2, 4)),
                Step([_p(1, 2, 4, 5, n_trials=7)], 2),
                Step([_p(1, 2, 4, 5, n_trials=7)], 0, key="loss2"),
            ],
            id="value-that-crashed-twice-left-alone-after-other-retries-spent-the-raise",
        ),
        pytest.param(
            [
                Step([_p()], 3, crash_x=(1,)),
                Step([_p(n_trials=4)], 1, crash_x=(1,)),
                Step([_p(2, 5, n_trials=5)], 1),
                Step([_p(1, 2, n_trials=5)], 0),
            ],
            id="value-that-crashed-twice-left-alone-when-it-comes-back",
        ),
        pytest.param(
            [
                Step([_p(1, 2), _grid("q", "x", 4, 5)], 2 + 2, crash_x=(4,)),
                Step([_p(1, 2), _grid("q", "x", 4, 5, n_trials=3)], 1, crash_x=(4,)),
                Step([_p(1, 2), _grid("q", "x", 2, 4, 5, n_trials=4)], 0),
            ],
            id="value-that-crashed-twice-left-alone-when-another-phases-is-added",
        ),
        pytest.param(
            [
                Step([_p(**_REFUSES_4)], 3),
                Step([_p(n_trials=4, **_REFUSES_4)], 1),
                Step([_grid("q", "x", 1, 2, 4, n_trials=4, **_REFUSES_4)], 0),
                Step([_grid("q", "x", 1, 2, 4, n_trials=5, **_REFUSES_4)], 1),
            ],
            id="result-refused-twice-retried-by-a-raise-after-a-rename",
        ),
        pytest.param(
            [
                Step([_drawn("random", 4.0, 3)], 3),
                Step([_drawn("random", 6.0, 3)], 0),
                Step([_drawn("random", 6.0, 5)], 2),
            ],
            id="random-range-widened",
        ),
        pytest.param(
            [
                Step([_drawn("tpe", 4.0, 3)], 3),
                Step([_drawn("tpe", 6.0, 3)], 0),
                Step([_drawn("tpe", 6.0, 5)], 2),
            ],
            id="tpe-range-widened",
        ),
        *(
            pytest.param(
                [
                    Step([_drawn(sampler, 4.0, 3)], 3),
                    Step([{**_drawn(sampler, 4.0, 3), "name": "q"}], 0),
                    Step([{**_drawn(sampler, 6.0, 5), "name": "r"}], 2),
                ],
                id=f"{sampler}-phase-renamed-and-range-widened",
            )
            for sampler in ("random", "tpe")
        ),
        pytest.param(
            [
                Step([_drawn("tpe", 4.0, 3)], 3),
                Step([_drawn("tpe", 6.0, 5)], 2),
                Step([{**_drawn("tpe", 6.0, 5), "name": "coarse"}, _drawn("tpe", 5.0, 3)], 0),
            ],
            id="widened-range-renamed-and-a-narrower-one-under-its-name",
        ),
        pytest.param(
            [
                Step([{**_drawn("random", 3.0, 2), "fixed_overrides": {"z": 1}}], 2),
                Step(
                    [
                        {**_drawn("random", 3.0, 2), "name": "q", "fixed_overrides": {"z": 1}},
                        {**_drawn("random", 3.0, 2), "fixed_overrides": {"z": 2}},
                    ],
                    2,
                ),
            ],
            id="renamed-and-new-fixed-input-under-the-old-name",
        ),
        pytest.param(
            [
                Step([_drawn("random", 3.0, 2)], 2),
                Step(
                    [
                        {
                            **_drawn("random", 3.0, 2),
                            "name": "q",
                            "sampler": {"type": "random", "seed": 1},
                        },
                        {**_drawn("random", 3.0, 2), "sampler": {"type": "random", "seed": 2}},
                    ],
                    2,
                ),
            ],
            id="same-range-with-two-new-samplers-is-not-a-rename",
        ),
        pytest.param(
            [
                Step(
                    [_p(1, 2, 3, 4, 5, 6), _part(8, 5, n_jobs=2, allow_no_gpu_isolation=True)],
                    6 + 1,
                    open=True,
                )
            ],
            id="part-of-a-search-two-at-a-time",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 3), _grid("kept", "x", 4, 5)], 3 + 2),
                Step([_grid("kept", "x", 4, 5), _part(7, 6)], 1, open=True),
            ],
            id="part-of-a-search-over-a-removed-phase-and-a-kept-one",
        ),
        *(
            pytest.param(
                [
                    Step([_p(**_REFUSES_4, n_trials=5)], 3),
                    Step([_p(1, 1.5, 2, 4, **_REFUSES_4, n_trials=n_trials)], needed),
                ],
                id=f"value-added-beside-a-refused-result-{name}",
            )
            for n_trials, needed, name in (
                (6, 1, "with-its-trial"),
                (7, 2, "and-one-more-trial"),
            )
        ),
        pytest.param([Step([_p(**_TPE)], 3), Step([_p()], 0)], id="tpe-changed-to-grid"),
        pytest.param(
            [Step([_p()], 3), Step([_p(2, 4, 5)], 1, key="loss2")],
            id="value-swapped-and-metric-changed",
        ),
        pytest.param(
            [Step([_p()], 3), Step([_grid("q", "x", 1, 2, 4)], 0, key="loss2")],
            id="phase-renamed-and-metric-changed",
        ),
    ],
)
def test_an_edit_trains_only_what_no_trial_trained(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, steps: list[Step]
) -> None:
    """Each config in turn launches exactly what the ones before it did not train, as its dry run counts, and running it again launches nothing."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    for step in steps:
        (tmp_path / "crash").write_text(json.dumps(step.crash_x), encoding="utf-8")
        experiment = _experiment(tmp_path, step)
        before = len(_launched(tmp_path))
        least, most = _counted(experiment, caplog)

        run_experiment(experiment)

        assert len(_launched(tmp_path)) - before == step.needed
        assert least <= step.needed <= most
        assert step.open or least == most
        run_experiment(experiment)
        assert len(_launched(tmp_path)) - before == step.needed


@pytest.mark.integration
def test_a_retained_crash_does_not_supply_a_result_to_a_later_phase(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A grid expansion spends the raised target on its new cell, leaving its old crash for the later phase to train."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    crash = tmp_path / "crash"
    crash.write_text("[1]", encoding="utf-8")
    run_experiment(_experiment(tmp_path, Step([_p(1, 2)], 2)))
    crash.unlink()
    expanded = _experiment(tmp_path, Step([_p(1, 2, 3), _grid("q", "x", 1, 2)], 2))

    assert _counted(expanded, caplog) == (2, 2)
    assert "q  would launch 1 trial and take 1 from p" in plan_lines(caplog)
    assert len(_launched(tmp_path)) == 2

    run_experiment(expanded)

    assert [json.loads(row)[0] for row in _launched(tmp_path)[2:]] == [3, 1]


@pytest.mark.integration
def test_a_seeded_preview_draws_after_the_trials_a_search_edit_keeps(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An edited partial search lends only the finished inputs it keeps or will draw."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    edited = {
        **_p(),
        "n_trials": 3,
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"x": {"type": "int", "low": 1, "high": 10}},
    }
    experiment = _experiment(tmp_path, Step([edited, _grid("q", "x", 10)], 2))
    # The phase namespace seeds the draws. Under this name the fresh draw at position zero is
    # x=10, but the study starts with the kept x=1 and x=2 instead.
    experiment = experiment.model_copy(update={"experiment": "probe"})
    original = _experiment(tmp_path, Step([_p(1, 2)], 2)).model_copy(update={"experiment": "probe"})
    run_experiment(original)
    before = len(_launched(tmp_path))
    assert before == 2

    assert _counted(experiment, caplog) == (2, 2)
    assert "q  would launch 1 trial" in plan_lines(caplog)
    assert len(_launched(tmp_path)) == before
    run_experiment(experiment)
    assert [json.loads(row)[0] for row in _launched(tmp_path)[before:]] == [5, 10]


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_a_reread_previews_the_input_a_later_grid_takes_from_a_rerun(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str
) -> None:
    """The input of an interrupted continuous draw is known before its new metric is read."""
    caplog.set_level(logging.INFO)
    _, log = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 3:
            {announce_start(tmp_path / "started")}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": launch, "loss2": 2 * launch}}))
        """,
    )
    phase = _drawn(sampler, 4.0, 3)
    original = _experiment(tmp_path, Step([phase], 3))
    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", original)):
        pass
    x = phase_trials(original)[-1].params["x"]
    edited = _experiment(tmp_path, Step([phase, _grid("q", "x", x)], 1, key="loss2"))

    assert _counted(edited, caplog) == (1, 1 if sampler == "random" else 2)
    assert run_experiment(edited)["q"].metric == 8
    assert len(log.read_text().splitlines()) == 4


@pytest.mark.integration
def test_an_unseeded_preview_leaves_partial_search_takes_open(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seed sampled by a dry run cannot determine which trials the next run takes."""
    caplog.set_level(logging.INFO)
    seed = 1
    monkeypatch.setattr(optuna_ops, "getrandbits", lambda _: seed)
    search = {
        "name": "q",
        "n_trials": 1,
        "sampler": {"type": "random"},
        "search_space": {"x": {"type": "int", "low": 1, "high": 2}},
    }
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trainer=_trainer(tmp_path),
        trainer_config=_BASE,
        metric=json_key_metric("loss"),
        phases=[Phase.model_validate({"gpu_policy": "none", **phase}) for phase in (_p(1), search)],
    )

    assert _counted(experiment, caplog) == (1, 2)
    assert "q  would launch 0 to 1 trial, depending on the values its sampler draws" in plan_lines(
        caplog
    )
    assert not _launched(tmp_path)
    seed = 0
    winners = run_experiment(experiment)
    assert winners["q"].params == {"x": 2}
    assert len(_launched(tmp_path)) == 2


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["tpe", "cmaes", "random"])
def test_a_search_of_part_of_its_values_takes_those_another_phase_trained(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str
) -> None:
    """The sampler still decides which values are tried, and a value it draws that another phase finished is taken."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    space: JsonObject = {"x": {"type": "int", "low": 1, "high": 8}}
    search = {
        **_drawn(sampler, 0.0, 5),
        "name": "q",
        "search_space": space,
    }
    experiment = _experiment(tmp_path, Step([_p(1, 2, 3, 4, 5, 6), search], 0))
    least, most = _counted(experiment, caplog)

    run_experiment(experiment)

    launched = _launched(tmp_path)
    assert len(launched) == len(set(launched))
    assert least <= len(launched) <= most
    assert len({row.params["x"] for row in phase_trials(experiment, "q")}) == 5


@pytest.mark.integration
def test_tpe_uses_the_same_draw_after_taking_finished_trials(tmp_path: Path) -> None:
    """The first two borrowed measurements steer TPE to the third finished input."""
    _trainer(tmp_path)
    grid = _p(20, 24, 29)
    search: JsonObject = {
        "name": "q",
        "sampler": {"type": "tpe", "seed": 0, "n_startup_trials": 1},
        "search_space": {"x": {"type": "int", "low": 0, "high": 30}},
        "n_trials": 3,
    }
    experiment = _experiment(tmp_path, Step([grid, search], 3))
    experiment = experiment.model_copy(update={"metric": json_key_metric("loss", "maximize")})

    run_experiment(experiment)

    assert [row.params["x"] for row in phase_trials(experiment, "q")] == [20, 24, 29]
    assert len(_launched(tmp_path)) == 3


@pytest.mark.integration
@pytest.mark.parametrize("persistent", [True, False], ids=["seeded-journal", "unseeded-memory"])
def test_parallel_tpe_checks_for_a_take_after_a_trial_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    """A parallel adaptive phase can take a saved result once a new measurement points to it."""
    if not persistent:
        monkeypatch.setattr(optuna_ops, "getrandbits", lambda _: 0)
    # With seed 0, q draws 28 first, then 13 while 28 is running or 35 after it measures.
    search = _part(
        40,
        2,
        sampler={"type": "tpe", "seed": 0 if persistent else None, "n_startup_trials": 1},
        n_jobs=2,
        allow_no_gpu_isolation=True,
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        persistent=tmp_path if persistent else None,
        trainer=_trainer(tmp_path),
        trainer_config=_BASE,
        metric=json_key_metric("loss"),
        phases=[
            Phase.model_validate({"gpu_policy": "none", **phase}) for phase in (_p(35), search)
        ],
    )

    run_experiment(experiment)

    assert [json.loads(line)[0] for line in _launched(tmp_path)] == [35.0, 28.0]


@pytest.mark.integration
@pytest.mark.parametrize("repeated", [False, True])
def test_a_kept_draw_takes_another_phases_measurement_after_a_crash(
    tmp_path: Path, repeated: bool
) -> None:
    """A partial search keeps its draws, including the one only a later grid measured."""
    _, log = write_launching_trainer(
        tmp_path,
        """
        if launch == 1:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": -args.y, "loss2": -2 * args.y}))
        """,
    )
    grid = _grid("q", "y", 1, 2, seeds=[1, 2]) if repeated else _grid("q", "y", 1, 2, 3)
    search: JsonObject = {
        **grid,
        "name": "p",
        "sampler": {"type": "random", "seed": 0},
        "n_trials": 4 if repeated else 2,
    }
    phases = [search, grid]
    original = run_experiment(_experiment(tmp_path, Step(phases, 5 if repeated else 4)))
    assert original["p"].params != original["q"].params
    before = log.read_text()

    reread = run_experiment(_experiment(tmp_path, Step(phases, 0, key="loss2")))

    assert reread["p"].params == original["q"].params
    assert reread["p"].metric == 2 * original["q"].metric
    assert log.read_text() == before


@pytest.mark.integration
def test_an_unseeded_finite_search_takes_the_draw_its_mirrors_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Share one temporary seed so a partial search takes the input its live sampler would draw."""
    # A fresh seed of 1 draws x=1 in q. Further independent seeds of 0 would draw x=2.
    seeds = itertools.chain([1], itertools.repeat(0))
    monkeypatch.setattr(optuna_ops, "getrandbits", lambda _: next(seeds))
    search = {
        "name": "q",
        "n_trials": 1,
        "sampler": {"type": "random"},
        "search_space": {"x": {"type": "int", "low": 1, "high": 2}},
    }
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trainer=_trainer(tmp_path),
        trainer_config=_BASE,
        metric=json_key_metric("loss"),
        phases=[Phase.model_validate({"gpu_policy": "none", **phase}) for phase in (_p(1), search)],
    )

    winners = run_experiment(experiment)

    assert len(_launched(tmp_path)) == 1
    assert winners["q"].params == {"x": 1}
    assert winners["q"].attempt_id == winners["p"].attempt_id
    assert experiment.phases[1].sampler.seed is None


@pytest.mark.integration
def test_values_dropped_after_an_interruption_are_not_trained(tmp_path: Path) -> None:
    """After Ctrl-C at one value, a list without it trains only the values left that no trial finished."""
    _trainer(tmp_path, hold_x=4)
    whole = _experiment(tmp_path, Step([_p(1, 2, 4, 5, 6)], 5))
    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", whole)):
        pass
    finished = {json.loads(line)[0] for line in _launched(tmp_path)} - {4.0}
    left = {1.0, 2.0, 6.0} - finished
    before = len(_launched(tmp_path))

    run_experiment(_experiment(tmp_path, Step([_p(1, 2, 6)], len(left))))

    assert {json.loads(line)[0] for line in _launched(tmp_path)[before:]} == left
    assert len(_launched(tmp_path)) - before == len(left)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("crashed", "failing", "raised", "retried", "edited", "due"),
    [
        pytest.param(
            (1, 2),
            [_p(1, 2, 5), _p(1, 2, 5, n_trials=5)],
            _p(1, 2, 5, n_trials=7),
            [2, 1],
            Step([_p(1, 2, 5, 6, n_trials=8)], 2),
            [1, 6],
            id="value-added",
        ),
        pytest.param(
            (1, 5),
            [_p(1, 2), _p(1, 2, n_trials=3), _p(1, 2, 5)],
            _p(1, 2, 5, n_trials=5),
            [1, 5],
            Step([_p(1, 2, 5, n_trials=5)], 1, key="loss2"),
            [5],
            id="metric-key-changed-after-an-older-study-crashed",
        ),
    ],
)
def test_a_raise_that_was_interrupted_goes_on_after_an_edit(
    tmp_path: Path,
    crashed: tuple[int, ...],
    failing: list[JsonObject],
    raised: JsonObject,
    retried: list[int],
    edited: Step,
    due: list[int],
) -> None:
    """Ctrl-C stops the raise that tries two crashed values again at the second one, and the config is edited. That retry still runs, beside what the edit adds."""
    _trainer(tmp_path, hold_x=retried[-1])
    (tmp_path / "crash").write_text(json.dumps(crashed), encoding="utf-8")
    for phase in failing:
        run_experiment(_experiment(tmp_path, Step([phase], 0)))
    (tmp_path / "crash").unlink()
    before = len(_launched(tmp_path))
    config = write_experiment_config(
        tmp_path / "exp.yaml", _experiment(tmp_path, Step([raised], 2))
    )
    with held_run(tmp_path, config):
        pass
    stopped = _launched(tmp_path)
    assert [json.loads(line)[0] for line in stopped[before:]] == retried

    run_experiment(_experiment(tmp_path, edited))

    assert sorted(json.loads(line)[0] for line in _launched(tmp_path)[len(stopped) :]) == due


@pytest.mark.integration
@pytest.mark.parametrize(
    "corrected",
    [
        pytest.param(_p(1, 2, n_trials=4), id="same-target"),
        pytest.param(_p(1, 2, n_trials=5), id="raised-again"),
        pytest.param(_grid("q", "x", 1, 2), id="phase-renamed"),
    ],
)
@pytest.mark.parametrize(
    "written", [pytest.param("", id="no-loss"), pytest.param('"loss": -9, ', id="wrong-loss")]
)
def test_a_corrected_metric_reads_the_retries_of_a_fixed_script(
    tmp_path: Path, written: str, corrected: JsonObject
) -> None:
    """A script that wrote no loss or a wrong one is fixed and a raise trains its values again, all under a misspelled metric key. Correcting the key, with or without a further raise or under a new phase name, reads those retries, neither the first script's output nor the output of a third training."""
    trainer = _trainer(tmp_path)
    script = trainer.read_text(encoding="utf-8")
    trainer.write_text(script.replace('"loss": loss, ', written), encoding="utf-8")
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_experiment(tmp_path, Step([_p(1, 2)], 2, key="los")))
    trainer.write_text(script, encoding="utf-8")
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_experiment(tmp_path, Step([_p(1, 2, n_trials=4)], 2, key="los")))
    assert len(_launched(tmp_path)) == 4

    (winner,) = run_experiment(_experiment(tmp_path, Step([corrected], 0))).values()

    assert winner.params == {"x": 2}
    assert winner.metric == pytest.approx(0.04)
    assert len(_launched(tmp_path)) == 4


@pytest.mark.integration
@pytest.mark.parametrize("search", ["grid", "finite", "continuous"])
def test_a_metric_change_keeps_the_successful_retry(tmp_path: Path, search: str) -> None:
    """A failed script wrote a plausible second metric. Changing keys keeps its replacement."""
    _, log = write_launching_trainer(
        tmp_path,
        """
        if args.y < 1.2 and not saves:
            Path(__file__).with_name("saves").touch()
            out.write_text(json.dumps({"loss2": 99}))
        else:
            out.write_text(json.dumps({"loss": args.y, "loss2": 2 * args.y}))
        """,
    )
    phase = _grid("p", "y", 1, 2)
    if search != "grid":
        phase = _grid("p", "y", 1, 2, seeds=[1, 2], sampler={"type": "random", "seed": 0})
    if search == "continuous":
        phase["search_space"] = {"y": {"type": "float", "low": 1.0, "high": 2.0}}
    total = 2 if search == "grid" else 4
    original = run_experiment(_experiment(tmp_path, Step([phase], total)))["p"]
    phase["n_trials"] = total + 1
    retried = run_experiment(_experiment(tmp_path, Step([phase], 1)))["p"]
    assert retried.metric < original.metric

    winner = run_experiment(_experiment(tmp_path, Step([phase], 0, key="loss2")))["p"]

    assert winner.params == retried.params
    assert winner.metric == pytest.approx(2 * retried.metric)
    assert len(log.read_text().splitlines()) == total + 1


@pytest.mark.integration
@pytest.mark.parametrize("search", ["finite", "continuous", "other-seed", "renamed", "crash"])
def test_changing_the_metric_preserves_spent_repeat_slots(
    tmp_path: Path, search: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Two successful retries spend a whole group's budget, including after crashes and renames."""
    caplog.set_level(logging.INFO)
    _, log = write_launching_trainer(
        tmp_path,
        f"""
        if launch <= 2 and {search == "crash"}:
            raise SystemExit(1)
        metrics = {{"loss2": 0}} if launch <= 2 else {{"loss": launch, "loss2": launch}}
        if launch > 6:
            metrics["loss2"] = -100
        out.write_text(json.dumps(metrics))
        """,
    )
    phase = _grid("p", "x", 1, 2, 3, 4, seeds=[1, 2], sampler={"type": "random", "seed": 0})
    if search != "finite":
        phase["search_space"] = {"x": {"type": "float", "low": 0.0, "high": 1.0}}
    for target, launches in ((4, 4), (5, 1), (6, 1)):
        phase["n_trials"] = target
        run_experiment(_experiment(tmp_path, Step([phase], launches)))
    assert len(log.read_text().splitlines()) == 6
    if search == "other-seed":
        other = {**phase, "sampler": {"type": "random", "seed": 1}}
        run_experiment(_experiment(tmp_path, Step([other], 2)))
    before = log.read_text()

    if search in ("renamed", "crash"):
        phase["name"] = "q"
    name = str(phase["name"])
    edited = _experiment(tmp_path, Step([phase], 0, key="loss2"))
    assert _counted(edited, caplog) == (0, 0)
    assert run_experiment(edited)[name].metric == 3.5
    assert run_experiment(edited)[name].metric == 3.5
    assert log.read_text() == before


@pytest.mark.integration
@pytest.mark.parametrize(("later_seed", "renamed"), [(0, "p"), (1, "p"), (0, "later")])
def test_a_renamed_search_breaks_ties_by_its_own_retried_draws(
    tmp_path: Path, later_seed: int, renamed: str
) -> None:
    """A rename preserves the producer's paid retries and the borrower's own draw order."""
    _, log = write_launching_trainer(
        tmp_path,
        """
        if launch <= 2:
            raise SystemExit(1)
        if launch in (3, 4) or launch > 6:
            (out.parent / "ok.txt").touch()
        out.write_text(json.dumps({"loss": 5 if launch <= 6 else -100}))
        """,
    )
    first = _grid("p", "x", 1, 2, seeds=[1, 2], sampler={"type": "random", "seed": 0})
    later: JsonObject = {
        **first,
        "name": "later",
        "sampler": {"type": "random", "seed": later_seed},
    }
    if renamed == "p":
        later["gates"] = [{"type": "required_file", "path": "ok.txt"}]
    for phase, phases in ((first, [first]), (later, [first, later])):
        for target in (4, 5, 6):
            phase["n_trials"] = target
            winners = run_experiment(_experiment(tmp_path, Step(phases, 0)))
    assert winners["p"].metric == 5
    assert winners["later"].metric == (-100 if renamed == "p" else 5)

    moving = first if renamed == "p" else later
    moving["name"] = "renamed"
    edited = _experiment(tmp_path, Step([first, later], 0))
    winner = run_experiment(edited)["renamed"]
    assert winner.attempt_id == winners[renamed].attempt_id
    assert len(addressed_phase_study(edited, "renamed").trials) == (6 if renamed == "p" else 4)
    assert len(log.read_text().splitlines()) == (8 if renamed == "p" else 6)


@pytest.mark.integration
def test_a_renamed_partial_search_keeps_the_order_it_borrowed_in(tmp_path: Path) -> None:
    """A tied partial search keeps its draw order even when the producer ran in another order."""
    _, log = write_launching_trainer(tmp_path, 'out.write_text(json.dumps({"loss": 5}))')
    producer = _p(1, 2, 3, 4, 5, 6)
    search = _part(6, 3, sampler={"type": "random", "seed": 0})
    original = _experiment(tmp_path, Step([producer, search], 6))
    before = run_experiment(original)["q"]
    draws = addressed_phase_study(original, "q").trials

    search["name"] = "renamed"
    edited = _experiment(tmp_path, Step([producer, search], 0))
    after = run_experiment(edited)["renamed"]
    replayed = addressed_phase_study(edited, "renamed").trials
    assert [row.params for row in replayed] == [row.params for row in draws]
    assert after.attempt_id == before.attempt_id
    assert len(log.read_text().splitlines()) == 6


@pytest.mark.integration
def test_a_renamed_borrower_keeps_its_measurements_when_another_phase_retries(
    tmp_path: Path,
) -> None:
    """A later search can improve a borrowed input without changing the borrower's winner."""
    _, log = write_launching_trainer(
        tmp_path,
        """
        if launch > 2:
            (out.parent / "ok.txt").touch()
        out.write_text(json.dumps({"loss": 10 if launch <= 2 else 5 if launch <= 4 else -100}))
        """,
    )
    producer = _grid("p", "x", 1, 2, seeds=[1, 2], sampler={"type": "random", "seed": 0})
    borrower: JsonObject = {**producer, "name": "borrower"}
    later: JsonObject = {
        **producer,
        "name": "later",
        "gates": [{"type": "required_file", "path": "ok.txt"}],
    }
    phases = [producer, borrower, later]
    for target in (4, 5, 6):
        later["n_trials"] = target
        winners = run_experiment(_experiment(tmp_path, Step(phases, 4 if target == 4 else 1)))
    assert winners["borrower"].metric == 5
    assert winners["later"].metric == -100

    borrower["name"] = "renamed"
    after = run_experiment(_experiment(tmp_path, Step(phases, 0)))
    assert after["renamed"].attempt_id == winners["borrower"].attempt_id
    assert len(log.read_text().splitlines()) == 6


@pytest.mark.integration
def test_a_renamed_borrower_keeps_draws_outside_its_retry_chain(tmp_path: Path) -> None:
    """Repairing one member of a tied group leaves earlier borrowed draws ahead of it."""
    _, log = write_launching_trainer(
        tmp_path,
        """
        if launch != 3:
            (out.parent / "ok.txt").touch()
        out.write_text(json.dumps({"loss": 5}))
        """,
    )
    producer = _p(1, 2, seeds=[1, 2])
    borrower: JsonObject = {
        **producer,
        "name": "q",
        "sampler": {"type": "random", "seed": 0},
        "gates": [{"type": "required_file", "path": "ok.txt"}],
    }
    phases = [producer, borrower]
    run_experiment(_experiment(tmp_path, Step(phases, 4)))
    borrower["n_trials"] = 5
    original = _experiment(tmp_path, Step(phases, 1))
    before = run_experiment(original)["q"]
    draws = addressed_phase_study(original, "q").trials

    borrower["name"] = "renamed"
    edited = _experiment(tmp_path, Step(phases, 0))
    after = run_experiment(edited)["renamed"]
    replayed = addressed_phase_study(edited, "renamed").trials
    assert [row.params for row in replayed] == [row.params for row in draws]
    assert replayed[-1].user_attrs[RERUN_OF_ATTR] == 2
    assert after.attempt_id == before.attempt_id
    assert len(log.read_text().splitlines()) == 5


@pytest.mark.integration
@pytest.mark.parametrize("partial", [False, True])
def test_a_repeat_retry_keeps_its_borrowed_predecessor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    """Re-reading a child's retries of borrowed members keeps the slots and any accepted cutoff."""
    started = tmp_path / "started"
    _, log = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 6 and {partial}:
            {announce_start(started)}
            time.sleep(60)
        if launch > 2:
            (out.parent / "ok.txt").touch()
        loss = launch if launch <= 6 else -100
        out.write_text(json.dumps({{"loss": loss, "loss2": loss}}))
        """,
    )
    parent = _p(1, seeds=[1, 2], search_space={})
    child = _grid(
        "q",
        "x",
        1,
        2,
        3,
        4,
        seeds=[1, 2],
        sampler={"type": "random", "seed": 0},
        inherits=["p"],
        gates=[{"type": "required_file", "path": "ok.txt"}],
    )
    if partial:
        child.update(timeout_seconds_per_phase=600.0, allow_incomplete_on_timeout=True)
        cut_trial_at_phase_deadline(monkeypatch, started=started, trial_id=5)
    for target in (4, 5, 6):
        child["n_trials"] = target
        original = _experiment(tmp_path, Step([parent, child], 4 if target == 4 else 1))
        assert run_experiment(original)["q"].metric == 3.5

    edited = _experiment(tmp_path, Step([parent, child], 0, key="loss2"))
    winner = run_experiment(edited)["q"]
    assert winner.metric == 3.5
    assert winner.completion["incomplete"] is partial
    assert len(log.read_text().splitlines()) == 6
    rows = addressed_phase_study(edited, "q").trials
    assert len(rows) == (5 if partial else 6)
    borrowed = {row.number for row in rows if optuna_ops.taken_from(row) is not None}
    assert len(borrowed) == 2
    sources = {row.user_attrs[RERUN_OF_ATTR] for row in rows if RERUN_OF_ATTR in row.user_attrs}
    assert sources <= borrowed
    assert len(sources) == (1 if partial else 2)


@pytest.mark.integration
def test_values_added_to_a_phase_stopped_at_a_refused_result_leave_it_alone(
    tmp_path: Path,
) -> None:
    """The failure limit stops a phase whose first result misses a gate. One value and one trial more train the values left and the new one, each once."""
    _trainer(tmp_path)
    stopped = _p(4, 5, 6, **_REFUSES_4, n_trials=6, max_consecutive_failures=1)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_experiment(tmp_path, Step([stopped], 1)))
    assert len(_launched(tmp_path)) == 1

    run_experiment(_experiment(tmp_path, Step([_p(2, 4, 5, 6, **_REFUSES_4, n_trials=7)], 3)))

    assert len(_launched(tmp_path)) == len(set(_launched(tmp_path))) == 4


@pytest.mark.integration
def test_a_stop_between_two_takes_keeps_the_first_and_the_next_run_takes_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each take is one write, so a run stopped at the second leaves one whole row and no attempt is held twice."""
    _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, _FAMILY))
    copied = _experiment(tmp_path, Step([_grid("q", "x", 1, 2, 4)], 0))
    write = optuna.Study.add_trial
    calls = itertools.count(1)

    def stop_at_the_second(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        """Shut the run down before its second row reaches the ledger."""
        if not isinstance(study._storage, optuna.storages.InMemoryStorage) and next(calls) == 2:
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        write(study, trial)

    with monkeypatch.context() as patched:
        patched.setattr(optuna.Study, "add_trial", stop_at_the_second)
        with pytest.raises(PhaseSweepShutdown):
            run_experiment(copied)
    assert [row.state for row in phase_trials(copied, "q")] == [optuna.trial.TrialState.COMPLETE]

    winner = run_experiment(copied)["q"]

    assert len(_launched(tmp_path)) == 3 + 1
    rows = phase_trials(copied, "q")
    assert len({row.user_attrs[ATTEMPT_ID_ATTR] for row in rows}) == len(rows) == 3
    assert winner.effective_overrides == {"x": 2}


@pytest.mark.integration
def test_two_workers_train_only_the_values_no_trial_holds(tmp_path: Path) -> None:
    """With two trials at a time, a grid that shares two values with another phase launches the others, each once."""
    _trainer(tmp_path)
    fine = _grid("fine", "x", 2, 4, 5, 6, n_jobs=2, allow_no_gpu_isolation=True)

    run_experiment(_experiment(tmp_path, Step([_p(), fine], 3 + 2)))

    launched = _launched(tmp_path)
    assert len(launched) == len(set(launched)) == 3 + 2


@pytest.mark.integration
def test_a_taken_result_is_judged_by_the_phase_that_takes_it(tmp_path: Path) -> None:
    """The best trial of one phase fails another phase's gate, so that phase selects the next one, and neither trains again."""
    _trainer(tmp_path)
    floor: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "min": 1.0}
    gated = _grid("gated", "x", 1, 2, 4, gates=[floor])

    winners = run_experiment(_experiment(tmp_path, Step([_p(), gated], 3)))

    assert winners["p"].effective_overrides == {"x": 2}
    assert winners["gated"].effective_overrides == {"x": 1}
    assert len(_launched(tmp_path)) == 3


@pytest.mark.integration
def test_a_taken_row_names_the_trial_its_phase_shows_now(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The trial lines, the trial table and ``trials.csv`` name a taken row's source by its number in its own phase's table, which an edit of that phase changes, and name no number once the phase shows no such trial."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    alone = _experiment(tmp_path, Step([_p()], 3))
    run_experiment(alone)
    a, b, c = (row.params["x"] for row in phase_trials(alone))
    q = _grid("q", "x", 1, 2, 4)
    gone = "p (earlier study)"
    for phases, sources, printed in (
        ([_p(), q], {a: "p trial 0", b: "p trial 1", c: "p trial 2"}, {a, b, c}),
        # The edit drops the first trial's value, which moves the others up.
        (
            [_p(b, c, 5), q, _grid("late", "x", b, c)],
            {a: gone, b: "p trial 0", c: "p trial 1"},
            {b, c},
        ),
        ([q], {a: gone, b: gone, c: gone}, set()),
    ):
        experiment = _experiment(tmp_path, Step(phases, 0))
        caplog.clear()
        run_experiment(experiment)

        lines = re.findall(r"x=(\d)  taken from (.+)", caplog.text)
        assert {int(x): source for x, source in lines} == {x: sources[x] for x in printed}
        for table in read_trial_tables(experiment).phases:
            if table.phase == "p":
                continue
            shown = {json_object(row["params"])["x"]: row["taken_from"] for row in table.rows}
            assert shown == {x: sources[x] for x in shown}
            path = _experiment_dir(experiment) / table.phase / "trials.csv"
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            assert {int(row["param:x"]): row["taken_from"] for row in rows} == shown


@pytest.mark.integration
def test_a_changed_variable_that_makes_finished_trials_train_again_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A phase whose configurations finished under another value of a tracked variable trains them, and the plan and the run both name the variable with both values."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    execution = ExecutionContext.model_validate({"inherit_env": ["TAKE_PROBE"]})
    monkeypatch.setenv("TAKE_PROBE", "before")
    run_experiment(_experiment(tmp_path, Step([_p()], 3), execution))
    monkeypatch.setenv("TAKE_PROBE", "after")
    copied = _experiment(tmp_path, Step([_grid("q", "x", 1, 2, 4)], 3), execution)

    assert _counted(copied, caplog) == (3, 3)
    planned = "\n".join(plan_lines(caplog))
    caplog.clear()
    run_experiment(copied)

    for text in (planned, caplog.text):
        assert re.search(r"3 finished trials .*TAKE_PROBE .*before.* -> .*after", text)
    assert len(_launched(tmp_path)) == 3 + 3


@pytest.mark.integration
def test_a_phase_name_in_the_input_that_makes_finished_trials_train_again_is_named(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A run name built from ``{phase}`` keeps a renamed phase from taking its own results. The plan and the run say so, once anything trains."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)

    def named(name: str) -> Experiment:
        experiment = _experiment(tmp_path, Step([{**_p(), "name": name}], 3))
        command = f"RUN={{phase}}-{{trial_id}} {experiment.trial_command}"
        return experiment.model_copy(update={"trial_command": command})

    run_experiment(named("p"))
    assert "again" not in caplog.text
    caplog.clear()
    run_experiment(named("q"), dry_run=True)
    reason = "q  trains the input of 3 trials of p again: it names its phase or trial number"
    assert any(line.startswith(reason) for line in plan_lines(caplog))

    run_experiment(named("q"))

    assert reason in caplog.text
    assert len(_launched(tmp_path)) == 3 + 3


@pytest.mark.parametrize(
    ("base", "choice", "same"),
    [
        (0, 0.0, True),
        (0, -0.0, True),
        (0, False, False),
        (1, 1.0, False),
        (1, True, False),
        (0.3, 0.1 + 0.2, True),
        (0.3, 0.3001, False),
        ("1", 1, False),
    ],
)
@pytest.mark.parametrize("override_format", ["argparse", "json_file"])
def test_a_searched_value_is_the_base_value_it_equals_for_a_trainer(
    override_format: str, base: JsonValue, choice: JsonValue, same: bool
) -> None:
    """Zeros and float roundoff compare by value; a count, a fraction, a flag and a text stay apart."""
    placeholder = "{overrides}" if override_format == "argparse" else "{overrides_path}"
    experiment = make_experiment(
        trial_command=f"echo {placeholder}",
        override_format=override_format,
        trainer_config={"lr": 1, "optim": {"wd": base}},
        phases=[
            Phase.model_validate({"gpu_policy": "none", **phase})
            for phase in (_grid("p", "lr", 1, 3), _grid("c", "optim.wd", choice, "other"))
        ],
    )
    p, c = experiment.phases
    trained = trained_input(_identity_payload(experiment, p, {}), {"lr": 1})
    assert trained is not None

    drawn = drawn_params(_identity_payload(experiment, c, {}), c, trained)

    assert drawn == ({"optim.wd": choice} if same else None)


@pytest.mark.parametrize(
    ("command", "tag", "shared"),
    [
        ("echo {overrides}", "{trial_dir}/{run_name}", True),
        ("echo {overrides} --group {phase}", "", False),
        ("echo {overrides} --group $PHASESWEEP_TRIAL_ID", "", False),
        ("echo {overrides}", "{phase}", False),
        ("echo {overrides}", "{trial_id}", False),
    ],
)
def test_an_input_that_names_its_phase_or_trial_number_is_shared_within_the_phase_alone(
    command: str, tag: str, shared: bool
) -> None:
    """A path that only says where a trial writes keeps two phases' inputs equal. A phase name or trial number can choose the training, so only the phase that trained the input draws it again."""
    experiment = make_experiment(
        trial_command=command,
        trainer_config={"tag": tag},
        phases=[
            Phase.model_validate({"gpu_policy": "none", **phase})
            for phase in (_p(), _grid("q", "x", 1, 2, 4))
        ],
    )
    payloads = [_identity_payload(experiment, phase, {}) for phase in experiment.phases]
    trained = trained_input(payloads[0], {"x": 2})
    assert trained is not None

    own, other = (
        drawn_params(payload, phase, trained)
        for payload, phase in zip(payloads, experiment.phases, strict=True)
    )

    assert own == {"x": 2}
    assert other == ({"x": 2} if shared else None)
