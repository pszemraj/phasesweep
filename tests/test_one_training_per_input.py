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
from phasesweep.engine.prune import plan_prune
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import ATTEMPT_ID_ATTR
from phasesweep.engine.trainings import drawn_params, trained_input
from phasesweep.runtime.json import JsonObject, JsonValue, json_object
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    announce_start,
    count_launches,
    held_run,
    json_key_metric,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.plan_helpers import LAUNCH_RANGE, logged_plan, plan_lines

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
    #: Whether a value an earlier phase has yet to select, or a result to read again, leaves the dry run with an upper bound instead of the count.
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


def _late_loss_trainer(tmp_path: Path, best_x: float = 4) -> None:
    """Drop a trainer that scores best at ``best_x``, but there at seed 0 leaves ``loss`` out of its first result and scores worse in its second; ``loss2`` is always there."""
    write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        for name in ("x", "y", "z", "seed"):
            ap.add_argument("--" + name, type=float)
        args = ap.parse_args()
        log = Path({str(tmp_path / "launches")!r})
        entry = json.dumps([args.x, args.y, args.z, args.seed]) + "\\n"
        again = log.exists() and entry in log.read_text()
        with log.open("a") as handle:
            handle.write(entry)
        late = args.x == {best_x} and args.seed == 0
        score = 0 if args.x == {best_x} else 10
        result = {{"loss2": 100 if late and again else score}}
        if again or not late:
            result["loss"] = result["loss2"]
        Path(args.out).write_text(json.dumps(result))
        """,
    )


def _launched(tmp_path: Path) -> list[str]:
    """Return the input of every launch so far, in order."""
    log = tmp_path / "launches"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def _experiment(
    tmp_path: Path,
    step: Step,
    execution: ExecutionContext | None = None,
    *,
    persistent: bool = True,
) -> Experiment:
    """Build one step against the test's shared ledger or an in-memory study.

    :param Path tmp_path: The trainer and run directory's parent.
    :param Step step: Phases, metric and base configuration.
    :param ExecutionContext | None execution: Trainer environment, if specified.
    :param bool persistent: Share a ledger between steps, defaults to True.
    :return Experiment: The configured experiment.
    """
    return make_experiment(
        workdir=tmp_path / "runs",
        persistent=tmp_path if persistent else None,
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
    _, outlook = logged_plan(caplog)
    verdicts = {item.name: item.verdict for item in outlook.phases}
    least = most = 0
    for phase in experiment.phases:
        verdict = verdicts[phase.name]
        if "launch count unresolved" in verdict:
            most += phase.n_trials
            continue
        counts = LAUNCH_RANGE.search(verdict)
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
_KEEPS_2: JsonObject = {
    "gates": [{"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 1.0}]
}
#: Refuse all but x=2 and 2.2, and all but x=2.2.
_LOOSE, _TIGHT = (
    {"gates": [{"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": bound}]}
    for bound in (0.1, 0.01)
)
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
                Step([_p(1, 2, 4, 5, n_trials=8)], 2),
            ],
            id="both-values-that-crashed-twice-retried-after-one-was-added",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 4, 5)], 4, crash_x=(1, 2)),
                Step([_p(1, 2, 4, 5, n_trials=6)], 2, crash_x=(1, 2)),
                Step([_p()], 0),
                Step([_p(n_trials=7)], 2),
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
                Step([_p(1, 2, n_trials=5)], 1),
            ],
            id="value-that-crashed-twice-tried-again-when-it-comes-back-under-a-raise",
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
                Step([_p(1, 2, 4, **_KEEPS_2)], 3),
                Step([_p(1, 2, 4, n_trials=5, **_KEEPS_2)], 2),
                Step([_p(1, 2, 4, n_trials=6, **_KEEPS_2)], 1, open=True, key="loss2"),
            ],
            id="one-of-two-results-refused-twice-retried-by-a-raise-with-another-metric",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 4)], 3, crash_x=(1, 4)),
                Step([_p(1, 2, 4, n_trials=5)], 2, crash_x=(1, 4)),
                Step([_p(1, 2, 4, n_trials=6)], 1, key="loss2"),
            ],
            id="one-of-two-values-that-crashed-twice-retried-by-a-raise-with-another-metric",
        ),
        pytest.param(
            [
                Step([_p(1, 2, 4)], 3, crash_x=(4,)),
                Step([_p(1, 2, 4, n_trials=4)], 1, crash_x=(4,)),
                Step([_p(1, 2, 4, 5)], 1, crash_x=(4,)),
                Step([_p(1, 2, 4, 5, n_trials=6)], 1, key="loss2"),
            ],
            id="value-that-crashed-twice-retried-by-a-raise-after-a-widening",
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
                Step([_drawn("random", 3.0, 3)], 3),
                Step([{**_drawn("tpe", 3.0, 3), "name": "q"}, _drawn("random", 0.5, 2)], 1),
            ],
            id="split-into-a-coarse-search-with-a-new-sampler-and-a-narrower-one",
        ),
        pytest.param(
            [
                Step([_drawn("random", 3.0, 3)], 3),
                Step([{**_drawn("random", 3.0, 4), "name": "q"}], 1),
                Step([{**_drawn("random", 3.0, 4), "name": "q"}], 0, key="loss2"),
            ],
            id="renamed-search-with-one-more-trial-and-then-another-metric",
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
        pytest.param(
            [
                Step([_p(), _part(12, 6)], 3 + 5, open=True),
                Step([_p(), _part(12, 6)], 0, key="loss2"),
            ],
            id="metric-changed-after-part-of-a-search-took-a-result",
        ),
        pytest.param(
            [
                Step([_p()], 3),
                Step([_p(n_trials=5)], 0),
                Step([_p(**_REFUSES_4, n_trials=5)], 0),
            ],
            id="gate-added-after-a-raise-with-nothing-to-launch",
        ),
        pytest.param(
            [
                Step([_p()], 3, crash_x=(4,)),
                Step([_p(n_trials=4)], 1, crash_x=(4,), key="loss2"),
                Step([_p(n_trials=4)], 0, crash_x=(4,)),
                Step([_p(n_trials=5)], 1, crash_x=(4,)),
            ],
            id="metric-changed-back-after-a-raise-retried-the-crash",
        ),
        *(
            pytest.param(
                [
                    Step([_p(1, 2, 2.2, **_LOOSE, max_consecutive_failures=2)], 3),
                    Step([_p(1, 2, 2.2, **_TIGHT, n_trials=4)], 1, open=True),
                    Step([_p(*back, **_LOOSE, n_trials=4, max_consecutive_failures=2)], 0),
                    Step([_p(*back, **_LOOSE, n_trials=5, max_consecutive_failures=2)], 1),
                ],
                id=f"gate-restored-after-a-retry-{name}",
            )
            for back, name in (((1, 2, 2.2), "undone"), ((2.2, 2, 1), "in-another-order"))
        ),
        *(
            pytest.param(
                [
                    Step([_p(1, 2, **_LOOSE)], 2),
                    *([Step([_p(2, 5, 6, **_LOOSE)], 2)] if between else []),
                    Step([_p(*back, **_LOOSE, n_trials=3)], 1),
                ],
                id=f"refused-value-back-under-a-raise-{name}",
            )
            for back, between, name in (
                ((1, 2), True, "after-a-search-without-it"),
                ((2, 1), True, "in-another-order"),
                ((1, 2), False, "at-once"),
            )
        ),
        pytest.param(
            [
                Step([_p(1, 2, **_LOOSE)], 2),
                Step([_p(1, 2, 5, **_LOOSE)], 1),
                Step([_p(1, 2, **_LOOSE, n_trials=3)], 0),
            ],
            id="refused-value-left-alone-by-a-raise-that-a-removed-value-used",
        ),
        pytest.param(
            [
                Step([_drawn("random", 4.0, 5)], 5),
                Step([{**_drawn("random", 2.5, 5), "name": "q"}], 1),
                Step([{**_drawn("random", 4.0, 6), "name": "q"}], 0),
            ],
            id="phase-renamed-and-narrowed-then-widened",
        ),
        pytest.param(
            [
                Step([_p(1, 2, **_TPE)], 2, crash_x=(1,)),
                Step([_p(1, 2, **_TPE, n_trials=3)], 1, crash_x=(1,)),
                Step([_p(1, 2, **_TPE, n_trials=4)], 1, crash_x=(1,)),
                Step([_p(1, 2, 4, 8, **_TPE, n_trials=5)], 2, crash_x=(1,)),
            ],
            id="tpe-values-added-beside-one-that-crashed-three-times",
        ),
    ],
)
def test_an_edit_trains_only_what_no_trial_trained(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, steps: list[Step]
) -> None:
    """Each config in turn launches exactly what the ones before it did not train, as its dry run counts, its reruns included, and running it again launches nothing."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    for step in steps:
        (tmp_path / "crash").write_text(json.dumps(step.crash_x), encoding="utf-8")
        experiment = _experiment(tmp_path, step)
        before = len(_launched(tmp_path))
        least, most = _counted(experiment, caplog)
        reruns = re.findall(r"would launch .*, (\d+) of them", "\n".join(plan_lines(caplog)))

        run_experiment(experiment)

        launched = _launched(tmp_path)
        assert len(launched) - before == step.needed
        if not step.open:
            again = [each for each in launched[before:] if each in launched[:before]]
            assert len(again) == sum(map(int, reruns))
        assert least <= step.needed <= most
        assert step.open or least == most
        run_experiment(experiment)
        assert len(_launched(tmp_path)) - before == step.needed


@pytest.mark.integration
def test_a_key_dropped_beside_a_continuous_one_trains_only_new_values(tmp_path: Path) -> None:
    """The trials that still fit fill the first draw positions, and no later position trains the value it drew before the edit again."""
    _trainer(tmp_path)
    search = _drawn("random", 3.0, 8)
    dropped: JsonObject = {"y": {"type": "categorical", "choices": [0, 1]}}
    for beside in (dropped, {}):
        space = {**json_object(search["search_space"]), **beside}
        run_experiment(_experiment(tmp_path, Step([{**search, "search_space": space}], 0)))

    launched = _launched(tmp_path)
    assert len(set(launched)) == len(launched) > 8


@pytest.mark.integration
def test_two_phases_renamed_at_once_each_keep_their_own_trials(tmp_path: Path) -> None:
    """The second phase starts at the first one's winner and keeps its own better result across the rename."""
    _trainer(tmp_path)
    rates = _drawn("random", 3.0, 3)
    decays: JsonObject = {
        **rates,
        "name": "q",
        "inherits": ["p"],
        "search_space": {"y": {"type": "float", "low": -0.5, "high": 0.0}},
    }
    before = run_experiment(_experiment(tmp_path, Step([rates, decays], 5)))
    launched = _launched(tmp_path)
    renamed = [{**rates, "name": "rates"}, {**decays, "name": "decays", "inherits": ["rates"]}]

    after = run_experiment(_experiment(tmp_path, Step(renamed, 0)))

    assert len(launched) == 5 and _launched(tmp_path) == launched
    assert before["q"].metric < before["p"].metric
    assert after["rates"].attempt_id == before["p"].attempt_id
    assert after["decays"].attempt_id == before["q"].attempt_id


@pytest.mark.integration
@pytest.mark.parametrize("both", [False, True])
def test_a_renamed_phase_continues_its_own_search_beside_another_over_the_same_range(
    tmp_path: Path, both: bool
) -> None:
    """The other phase drew other values of ``x`` under another sampler, whether it was dropped or renamed as well."""
    _trainer(tmp_path)
    first, second = _drawn("random", 4.0, 3), {**_drawn("tpe", 4.0, 3), "name": "q"}
    before = run_experiment(_experiment(tmp_path, Step([first, second], 6)))
    launched = _launched(tmp_path)
    assert before["p"].params != before["q"].params
    renamed = [{**first, "name": "one"}] if both else []

    after = run_experiment(_experiment(tmp_path, Step([*renamed, {**second, "name": "two"}], 0)))

    assert len(launched) == 6 and _launched(tmp_path) == launched
    assert after["two"].attempt_id == before["q"].attempt_id


@pytest.mark.integration
def test_children_of_two_parents_keep_their_trials_under_new_names_and_one_sampler(
    tmp_path: Path,
) -> None:
    """The second child's new sampler is the one the first ran under, whose trials hold the other parent's value and fit it nowhere."""
    _trainer(tmp_path)
    space: JsonObject = {"y": {"type": "float", "low": 0.0, "high": 0.5}}
    parents = [_p(1, 2), _grid("b", "x", 4, 5)]
    first: JsonObject = {**_drawn("tpe", 0.0, 3), "inherits": ["p"], "search_space": space}
    second: JsonObject = {**_drawn("random", 0.0, 3), "inherits": ["b"], "search_space": space}
    phases = [*parents, {**first, "name": "one"}, {**second, "name": "two"}]
    before = run_experiment(_experiment(tmp_path, Step(phases, 0)))
    launched = _launched(tmp_path)
    renamed = [
        *parents,
        {**first, "name": "first"},
        {**second, "name": "second", "sampler": first["sampler"]},
    ]

    after = run_experiment(_experiment(tmp_path, Step(renamed, 0)))

    assert _launched(tmp_path) == launched
    assert after["second"].attempt_id == before["two"].attempt_id


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "tpe"])
@pytest.mark.parametrize("split", [False, True])
def test_a_preview_expects_the_trials_of_a_renamed_child_under_an_open_parent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str, split: bool
) -> None:
    """The child searches a continuous range and keeps its trials if the grown parent selects the same value again, also when a narrower search goes on under its old name."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    child: JsonObject = {
        **_drawn(sampler, 0.0, 3),
        "name": "c",
        "inherits": ["p"],
        "search_space": {"y": {"type": "float", "low": 0.0, "high": 0.5}},
    }
    run_experiment(_experiment(tmp_path, Step([_p(1, 2, 4), child], 5)))
    narrow: JsonObject = {"y": {"type": "float", "low": 0.001, "high": 0.01}}
    narrower: JsonObject = {**child, "n_trials": 1, "search_space": narrow}
    phases = [_p(1, 2, 4, 5), {**child, "name": "decays"}, *([narrower] if split else [])]
    edited = _experiment(tmp_path, Step(phases, 1 + split))

    assert _counted(edited, caplog) == (1, 3 + split)
    assert (
        "decays  would launch 0 to 2 trials and take 1 from p, depending on the values "
        "earlier phases draw or select" in plan_lines(caplog)
    )
    run_experiment(edited)
    assert len(_launched(tmp_path)) == 6 + split


@pytest.mark.integration
@pytest.mark.parametrize("seed", [0, 1], ids=["best-while-narrow", "best-before"])
@pytest.mark.parametrize(
    "others", [(), (5, 6, 7, 8, 9, 10), (3, 4, 20)], ids=["alone", "trained", "taken"]
)
def test_a_widened_search_keeps_the_best_trial_that_fits(
    tmp_path: Path, others: tuple[int, ...], seed: int
) -> None:
    """After a narrower range, more trials fit the wider one than the target holds. The best wins, whichever range drew it and whether the phase trained or took it."""
    _trainer(tmp_path)
    grid = [_p(*others)] if others else []
    sampler: JsonObject = {"type": "tpe", "seed": seed}
    seen = []
    for low, high in ((2, 10), (3, 7), (1, 11)):
        space: JsonObject = {"x": {"type": "int", "low": low, "high": high}}
        search = {**_part(10, 5), "search_space": space, "sampler": sampler}
        launched = _launched(tmp_path)
        winners = run_experiment(_experiment(tmp_path, Step([*grid, search], 0)))
        seen.append((winners["q"].metric, winners["q"].attempt_id))

    assert seen[2] == min(seen[:2])
    assert _launched(tmp_path) == launched


@pytest.mark.integration
@pytest.mark.parametrize("change", ["metric", "gate"])
def test_a_changed_reading_keeps_the_best_trial_that_fits(tmp_path: Path, change: str) -> None:
    """More trials fit the search than its target holds. All are read under the new settings, and the best one wins."""
    _trainer(tmp_path)
    for low, high in ((4, 10), (1, 6), (1, 10)):
        space: JsonObject = {"x": {"type": "int", "low": low, "high": high}}
        search = {**_part(10, 3), **_RANDOM, "search_space": space}
        launched = _launched(tmp_path)
        best = run_experiment(_experiment(tmp_path, Step([search], 0)))["q"]
    assert _launched(tmp_path) == launched

    gate: JsonObject = {
        "type": "json_scalar_bound",
        "path": "r.json",
        "key": "loss",
        "max": best.metric,
    }
    gated: JsonObject = {**search, "gates": [gate]}
    step = Step([gated], 0) if change == "gate" else Step([search], 0, key="loss2")
    reread = run_experiment(_experiment(tmp_path, step))["q"]

    assert reread.attempt_id == best.attempt_id
    assert _launched(tmp_path) == launched


@pytest.mark.integration
def test_a_bound_that_refuses_every_trial_keeps_the_best_for_its_correction(tmp_path: Path) -> None:
    """More trials fit a widened search than its target holds, and its new bound refuses them all. The corrected bound finds the best one."""
    _trainer(tmp_path)

    def search(low: int, high: int) -> Experiment:
        space: JsonObject = {"x": {"type": "int", "low": low, "high": high}}
        phase = {**_part(10, 3), **_RANDOM, "search_space": space}
        return _experiment(tmp_path, Step([phase], 0))

    best = min(
        (run_experiment(search(*each))["q"] for each in ((4, 10), (1, 6))),
        key=lambda winner: winner.metric,
    )
    launched = _launched(tmp_path)
    wide = search(1, 10)
    metric = wide.metric.model_copy(update={"max": best.metric - 1})
    with pytest.raises(NoFeasibleTrialError, match="outside the metric bounds"):
        run_experiment(wide.model_copy(update={"metric": metric}))

    assert run_experiment(wide)["q"].attempt_id == best.attempt_id
    assert _launched(tmp_path) == launched


@pytest.mark.integration
def test_fewer_trials_of_an_unchanged_search_are_its_best(tmp_path: Path) -> None:
    """Another metric and a lower target in one edit keep every draw of a seeded search, so the best one wins. A higher target then trains only what no trial trained."""
    _trainer(tmp_path)
    before = run_experiment(_experiment(tmp_path, Step([_drawn("random", 4.0, 8)], 8)))["p"]
    drawn = [json.loads(line)[0] for line in _launched(tmp_path)]
    assert before.params["x"] not in drawn[:3]

    after = run_experiment(_experiment(tmp_path, Step([_drawn("random", 4.0, 3)], 0, key="loss2")))

    assert after["p"].params == before.params
    assert len(_launched(tmp_path)) == len(drawn)
    run_experiment(_experiment(tmp_path, Step([_drawn("random", 4.0, 9)], 0, key="loss2")))
    assert len(_launched(tmp_path)) == len(drawn) + 1


@pytest.mark.integration
def test_a_child_is_left_open_while_unread_results_rank_its_parents_trials(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No run has read the parent's trials under the changed metric and goal. The dry run does not know which one wins, so it leaves open what the child launches."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, Step([_drawn("random", 4.0, 5), _c()], 6)))
    before = len(_launched(tmp_path))
    edited = _experiment(tmp_path, Step([_drawn("random", 4.0, 3), _c()], 0, key="loss2"))
    metric = edited.metric.model_copy(update={"goal": "maximize"})
    turned = edited.model_copy(update={"metric": metric})

    least, most = _counted(turned, caplog)
    run_experiment(turned)

    launched = len(_launched(tmp_path)) - before
    assert least <= launched <= most and least < most


@pytest.mark.integration
def test_a_resumed_trial_ranks_by_the_result_of_its_rerun(tmp_path: Path) -> None:
    """Ctrl-C stops the trial that turns out best. After its rerun, a wider range with room for one trial keeps it."""
    started = tmp_path / "started"
    _, log = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 2:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": abs(launch - 3)}}))
        """,
    )
    search = _experiment(tmp_path, Step([_drawn("random", 4.0, 3)], 3))
    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", search)):
        pass
    best = run_experiment(search)["p"]
    assert best.metric == 0

    widened = run_experiment(_experiment(tmp_path, Step([_drawn("random", 5.0, 1)], 0)))["p"]

    assert widened.attempt_id == best.attempt_id
    assert len(log.read_text().splitlines()) == 4


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["fewer-groups", "added-repeat-value"])
def test_repeat_groups_rank_by_the_attempt_that_counts(tmp_path: Path, edit: str) -> None:
    """A corrected metric reads both attempts of a retried member. The retry counts for its group, also when an edit leaves room for one group."""
    _late_loss_trainer(tmp_path)
    pairs = _p(4, 1, **_RANDOM, seeds=[0, 1])
    run_experiment(_experiment(tmp_path, Step([pairs], 4)))
    raised = {**pairs, "n_trials": 5}
    run_experiment(_experiment(tmp_path, Step([raised], 1)))
    assert len(_launched(tmp_path)) == 5
    corrected = run_experiment(_experiment(tmp_path, Step([raised], 0, key="loss2")))
    assert corrected["p"].params["x"] == 1

    edited = _p(4, 1, 7, **_RANDOM, seeds=[0, 1], n_trials=2)
    if edit == "added-repeat-value":
        edited = _p(4, 1, **_RANDOM, seeds=[0, 1, 2], n_trials=4)
    after = run_experiment(_experiment(tmp_path, Step([edited], 0, key="loss2")))

    assert after["p"].params["x"] == 1
    assert [json.loads(line)[0] for line in _launched(tmp_path)[5:]] == (
        [1] if edit == "added-repeat-value" else []
    )


@pytest.mark.integration
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("at_once", [False, True])
def test_a_corrected_reading_ranks_the_retry_whatever_the_first_attempt_scored(
    tmp_path: Path, repeated: bool, at_once: bool
) -> None:
    """A gate refused the best score, and its retry wrote none under that key. Without the gate another key reads both, and the retry counts, whether the range is widened in the same edit or in the next one."""
    _late_loss_trainer(tmp_path)
    trainer = tmp_path / "trainer.py"
    script = trainer.read_text(encoding="utf-8")
    trainer.write_text(script.replace("if again or not late:", "if not again:"), encoding="utf-8")
    refuses_0: JsonObject = {
        "gates": [{"type": "json_scalar_bound", "path": "r.json", "key": "loss2", "min": 1}]
    }
    seeds: JsonObject = {**_RANDOM, "seeds": [0, 1]} if repeated else _RANDOM
    total = 4 if repeated else 2
    run_experiment(_experiment(tmp_path, Step([_p(4, 1, **seeds, **refuses_0)], total)))
    retried = _p(4, 1, **seeds, **refuses_0, n_trials=total + 1)
    run_experiment(_experiment(tmp_path, Step([retried], 1)))
    launched = _launched(tmp_path)
    assert len(launched) == total + 1

    # The wider range has no trial left for its new value.
    searches = [_p(4, 1, 7, **seeds, n_trials=total)]
    if not at_once:
        searches.insert(0, _p(4, 1, **seeds, n_trials=total + 1))
    for search in searches:
        winner = run_experiment(_experiment(tmp_path, Step([search], 0, key="loss2")))["p"]
        assert (winner.params["x"], winner.metric) == (1, 10)

    assert _launched(tmp_path) == launched


@pytest.mark.integration
def test_an_added_value_leaves_a_recorded_score_standing(tmp_path: Path) -> None:
    """The best value has no score under another key, and its retry scores worse under both. Back under the first key its recorded score wins again, and still does once a value is added."""
    _late_loss_trainer(tmp_path)
    steps = [
        Step([_p(4, 1)], 2, key="loss2"),
        Step([_p(4, 1, n_trials=3)], 1),
        Step([_p(4, 1, n_trials=3)], 0, key="loss2"),
        Step([_p(4, 1, 7, n_trials=4)], 1, key="loss2"),
    ]
    winners = []
    for step in steps:
        before = len(_launched(tmp_path))
        winner = run_experiment(_experiment(tmp_path, step))["p"]
        winners.append((winner.params["x"], winner.metric))
        assert len(_launched(tmp_path)) - before == step.needed

    assert winners == [(4, 0), (1, 10), (4, 0), (4, 0)]


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["key-corrected", "gate-added"])
def test_a_raise_trains_a_value_whose_attempts_were_all_read(tmp_path: Path, edit: str) -> None:
    """The current settings refuse both attempts at a value, the first of which may have scored before. A wider search keeps both, so prune need not wait for a run, and once the trainer is fixed a target one above the trials spent trains the value."""
    late = edit == "gate-added"
    _, launches = write_launching_trainer(
        tmp_path,
        f"""
        broken = args.y == 2 and not Path({str(tmp_path / "fixed")!r}).exists()
        loss = 0 if args.y == 2 else args.y
        result = {{"loss": loss, "loss2": 100}} if {late} else {{}}
        out.write_text(json.dumps(result if broken else {{"loss": loss, "loss2": loss}}))
        """,
    )
    gate: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss2", "max": 50}
    gated: JsonObject = {"gates": [gate]} if late else {}
    run_experiment(_experiment(tmp_path, Step([_grid("p", "y", 1, 2, 3)], 3)))
    run_experiment(_experiment(tmp_path, Step([_grid("p", "y", 1, 2, 3, n_trials=4, **gated)], 1)))
    key = "loss" if late else "loss2"
    wider = _experiment(tmp_path, Step([_grid("p", "y", 1, 2, 3, 4, **gated)], 1, key=key))
    run_experiment(wider)
    assert count_launches(launches) == 5
    plan_prune(wider)

    (tmp_path / "fixed").touch()
    raised = Step([_grid("p", "y", 1, 2, 3, 4, n_trials=6, **gated)], 1, key=key)
    assert run_experiment(_experiment(tmp_path, raised))["p"].params["y"] == 2
    assert count_launches(launches) == 6


@pytest.mark.integration
def test_a_childs_own_result_stands_once_its_gate_is_dropped(tmp_path: Path) -> None:
    """The parent's winner lacks the checkpoint the child asks for, so the child trains that input itself and scores better. Without the gate both results fit, and the child keeps its own."""
    write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        for name in ("x", "y", "z", "seed"):
            ap.add_argument("--" + name, type=float)
        args = ap.parse_args()
        log = Path({str(tmp_path / "launches")!r})
        entry = json.dumps([args.x, args.y]) + "\\n"
        again = log.exists() and entry in log.read_text()
        with log.open("a") as handle:
            handle.write(entry)
        loss = {{(2, 0): 1 if again else 5, (2, 1): 3}}.get((args.x, args.y), 9)
        Path(args.out).write_text(json.dumps({{"loss": loss}}))
        if again or args.y == 1:
            (Path(args.out).parent / "best.ckpt").touch()
        """,
    )
    gated: JsonObject = {"gates": [{"type": "required_file", "path": "best.ckpt"}]}
    steps = [
        Step([_p(1, 2), _c(0, 1, **gated)], 3),
        Step([_p(1, 2), _c(0, 1, n_trials=3, **gated)], 1),
        Step([_p(1, 2), _c(0, 1, n_trials=3)], 0),
    ]
    scores = []
    for step in steps:
        before = len(_launched(tmp_path))
        scores.append(run_experiment(_experiment(tmp_path, step))["c"].metric)
        assert len(_launched(tmp_path)) - before == step.needed

    assert scores == [3, 1, 1]


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["value-added", "key-changed"])
def test_an_edit_continues_the_interrupted_retry_of_an_unscored_result(
    tmp_path: Path, edit: str
) -> None:
    """A trainer finished without a score, and Ctrl-C stopped its retry after a checkpoint. A new study keeps both, so the next retry goes on from that checkpoint."""
    _, launches = write_launching_trainer(
        tmp_path,
        f"""
        started = Path({str(tmp_path / "started")!r})
        checkpoint = out.parent / "checkpoint"
        if launch == 4:
            checkpoint.touch()
            started.touch()
            time.sleep(60)
        loss = args.y if args.y != 2 else 0 if checkpoint.exists() else 100
        out.write_text(json.dumps({{"loss": loss, "loss2": loss}} if args.y != 2 or launch > 3 else {{}}))
        """,
    )
    run_experiment(_experiment(tmp_path, Step([_grid("p", "y", 1, 2, 3)], 3)))
    raised = _experiment(tmp_path, Step([_grid("p", "y", 1, 2, 3, n_trials=4)], 1))
    with held_run(tmp_path, write_experiment_config(tmp_path / "held.yaml", raised)):
        assert count_launches(launches) == 4

    if edit == "value-added":
        edited = Step([_grid("p", "y", 1, 2, 3, 4, n_trials=5)], 2)
    else:
        edited = Step([_grid("p", "y", 1, 2, 3, n_trials=4)], 1, key="loss2")
    winner = run_experiment(_experiment(tmp_path, edited))["p"]

    assert (winner.params["y"], winner.metric) == (2, 0)
    assert count_launches(launches) == 4 + edited.needed


@pytest.mark.integration
@pytest.mark.parametrize("ended", ["stopped", "crashed"])
def test_a_raise_does_not_train_in_a_directory_that_holds_a_result(
    tmp_path: Path, ended: str
) -> None:
    """The third attempt at a value went on from a checkpoint and finished. A corrected metric cannot read its result, so a raise trains the value again, in a directory of its own."""
    _, launches = write_launching_trainer(
        tmp_path,
        f"""
        tries = Path({str(tmp_path)!r}) / f"tries-{{args.y}}"
        with tries.open("a+") as handle:
            handle.write("x")
        nth = len(tries.read_text())
        (out.parent / "checkpoint").touch()
        if args.y == 2 and nth < 3:
            assert {ended!r} == "stopped"
            Path({str(tmp_path / "started")!r}).touch()
            time.sleep(60)
        third = args.y == 2 and nth == 3
        out.write_text(json.dumps({{"loss": 0}} if third else {{"loss": args.y, "loss2": args.y}}))
        """,
    )

    def grid(n_trials: int, key: str = "loss2") -> Experiment:
        return _experiment(tmp_path, Step([_grid("p", "y", 2, 3, n_trials=n_trials)], 0, key=key))

    if ended == "stopped":
        config = write_experiment_config(tmp_path / "held.yaml", grid(2, "loss"))
        for _ in range(2):
            with held_run(tmp_path, config):
                pass
            (tmp_path / "started").unlink()
        assert run_experiment(grid(2, "loss"))["p"].metric == 0
        assert run_experiment(grid(2))["p"].metric == 3
    else:
        assert run_experiment(grid(3, "loss"))["p"].metric == 3
        assert run_experiment(grid(4))["p"].metric == 3
    # A plain rerun finds the earlier attempts again.
    run_experiment(grid(2 if ended == "stopped" else 4))
    assert count_launches(launches) == 4

    assert run_experiment(grid(3 if ended == "stopped" else 5))["p"].metric == 2

    assert count_launches(launches) == 5
    results = [path.read_text(encoding="utf-8") for path in (tmp_path / "runs").rglob("r.json")]
    assert json.dumps({"loss": 0}) in results


@pytest.mark.integration
def test_a_widened_search_keeps_the_retries_of_a_crashed_repeat_group(tmp_path: Path) -> None:
    """The best group crashed and its retries scored. A wider search with room for two groups ranks the group by the retries and trains nothing."""
    _trainer(tmp_path)
    pairs = _p(1, 2, **_RANDOM, seeds=[0, 1])
    (tmp_path / "crash").write_text("[2]", encoding="utf-8")
    run_experiment(_experiment(tmp_path, Step([pairs], 4)))
    (tmp_path / "crash").unlink()
    retried = run_experiment(_experiment(tmp_path, Step([{**pairs, "n_trials": 6}], 2)))["p"]
    launched = _launched(tmp_path)
    assert (retried.params["x"], len(launched)) == (2, 6)

    wider = _p(1, 2, 7, **_RANDOM, seeds=[0, 1], n_trials=4)
    kept = run_experiment(_experiment(tmp_path, Step([wider], 0)))["p"]

    assert kept.params == retried.params
    assert _launched(tmp_path) == launched


@pytest.mark.integration
@pytest.mark.parametrize("earlier", ["other-phase", "other-fixed-value"])
def test_a_changed_metric_leaves_a_result_and_its_retry_paid(tmp_path: Path, earlier: str) -> None:
    """A repeats phase could not read a result, one it took or its own, and retried it. Another metric reads both, and the retry keeps its trial, so no new group starts. More trials of the same search under another fixed value change nothing."""
    _late_loss_trainer(tmp_path)
    best_x = 4

    def pairs(n_trials: int, key: str = "loss", z: int = 0) -> Experiment:
        search = _grid("q", "x", 1, 2, 4, 5, **_RANDOM, seeds=[0, 1], n_trials=n_trials)
        search["fixed_overrides"] = {"z": z}
        return _experiment(tmp_path, Step([search], 0, key=key))

    if earlier == "other-phase":
        run_experiment(_experiment(tmp_path, Step([_p(4)], 1, key="loss2")))
    else:
        run_experiment(pairs(6, z=1))
        best_x = json.loads(_launched(tmp_path)[0])[0]
        _late_loss_trainer(tmp_path, best_x)
    before = len(_launched(tmp_path)) - (earlier == "other-phase")
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(pairs(2))
    for n_trials in (3, 4):
        run_experiment(pairs(n_trials))
    launched = _launched(tmp_path)
    assert [json.loads(line)[0] for line in launched[before:]] == [best_x] * 3

    after = run_experiment(pairs(4, "loss2"))

    assert _launched(tmp_path) == launched
    assert after["q"].params["x"] == best_x


@pytest.mark.integration
def test_an_added_repeat_value_goes_to_the_best_configurations(tmp_path: Path) -> None:
    """The target pays for the third seed of two configurations, not of the two drawn first."""
    _trainer(tmp_path)
    search = {**_part(10, 6), **_RANDOM}
    pairs, triples = (
        {**search, "repeats": {"key": "seed", "values": values}} for values in ([0, 1], [0, 1, 2])
    )
    before = run_experiment(_experiment(tmp_path, Step([pairs], 6)))
    drawn = [json.loads(line)[0] for line in _launched(tmp_path)]
    assert before["q"].params["x"] == drawn[-1]

    after = run_experiment(_experiment(tmp_path, Step([triples], 2)))

    assert after["q"].params == before["q"].params
    assert len(_launched(tmp_path)) == 6 + 2


@pytest.mark.integration
def test_finished_repeat_groups_go_before_an_interrupted_one(tmp_path: Path) -> None:
    """The target holds two pairs and a remainder. The pair that Ctrl-C stopped waits, since the two finished ones fill it."""
    _trainer(tmp_path, hold_x=7)
    search = {**_part(10, 5), **_RANDOM, "repeats": {"key": "seed", "values": [0, 1]}}

    def within(high: int) -> Experiment:
        space: JsonObject = {"x": {"type": "int", "low": 1, "high": high}}
        return _experiment(tmp_path, Step([{**search, "search_space": space}], 0))

    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", within(10))):
        pass
    narrow = run_experiment(within(6))
    launched = _launched(tmp_path)

    widened = run_experiment(within(12))

    assert widened["q"].params == narrow["q"].params
    assert _launched(tmp_path) == launched


@pytest.mark.integration
def test_a_retained_crash_does_not_supply_a_result_to_a_later_phase(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A grid expansion spends the raised target on its new cell, leaving its old crash for the later phase, whose search is its own, to train."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    crash = tmp_path / "crash"
    crash.write_text("[1]", encoding="utf-8")
    run_experiment(_experiment(tmp_path, Step([_p(1, 2)], 2)))
    crash.unlink()
    expanded = _experiment(tmp_path, Step([_p(1, 2, 3), _grid("q", "x", 2, 1)], 2))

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

    assert _counted(edited, caplog) == (1, 1)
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
    _trainer(tmp_path)
    search = _part(2, 1, sampler={"type": "random", "seed": None})
    experiment = _experiment(tmp_path, Step([_p(1), search], 1, open=True), persistent=False)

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
@pytest.mark.parametrize(
    ("before", "after", "counted", "launched"),
    [
        pytest.param(
            [_p(), _part(12, 6)], [_p(), _part(12, 8)], (0, 2), 1, id="raised-partial-tpe"
        ),
        pytest.param(
            [_part(6, 3, name="p", **_RANDOM)],
            [_part(6, 5, name="p", **_RANDOM), _part(6, 4, **_RANDOM)],
            (3, 3),
            3,
            id="raised-parent-and-an-added-phase",
        ),
    ],
)
def test_a_corrected_metric_leaves_the_planned_launches_as_narrow_as_they_are_known(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    before: list[JsonObject],
    after: list[JsonObject],
    counted: tuple[int, int],
    launched: int,
) -> None:
    """Trials that only have to be read again fill their slots in the plan, so its count covers the launches left and no more."""
    caplog.set_level(logging.INFO)
    _trainer(tmp_path)
    run_experiment(_experiment(tmp_path, Step(before, 0, key="loss2")))
    trained = len(_launched(tmp_path))
    corrected = _experiment(tmp_path, Step(after, launched))

    assert _counted(corrected, caplog) == counted
    run_experiment(corrected)
    assert len(_launched(tmp_path)) - trained == launched


@pytest.mark.integration
def test_a_parallel_tpe_keeps_its_workers_while_a_saved_result_stays_undrawn(
    tmp_path: Path,
) -> None:
    """A phase that may still draw what another trained launches as many trials at once as ``n_jobs`` allows."""
    # Each of the search's trainers waits for a second one, so one at a time never meets.
    write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, os, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        for name in ("x", "y", "z", "seed"):
            ap.add_argument("--" + name, type=float)
        args = ap.parse_args()
        here = Path({str(tmp_path)!r})
        if args.x != 35:
            (here / f"alive-{{os.getpid()}}").touch()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not (here / "met").exists():
                if len(list(here.glob("alive-*"))) > 1:
                    (here / "met").touch()
                time.sleep(0.01)
            (here / f"alive-{{os.getpid()}}").unlink()
        Path(args.out).write_text(json.dumps({{"loss": args.x}}))
        """,
    )
    search = _part(40, 4, n_jobs=2, allow_no_gpu_isolation=True)

    run_experiment(_experiment(tmp_path, Step([_p(35), search], 5)))

    assert (tmp_path / "met").exists()


@pytest.mark.integration
def test_a_parallel_tpe_trains_nothing_another_phase_finished(tmp_path: Path) -> None:
    """Three workers draw before any of their trials records its params, and still launch the batch that was checked."""
    _trainer(tmp_path)
    sampler: JsonObject = {"type": "tpe", "seed": 6, "n_startup_trials": 1}
    search = _part(30, 8, n_jobs=3, allow_no_gpu_isolation=True, sampler=sampler)

    run_experiment(_experiment(tmp_path, Step([_p(*range(1, 31, 2)), search], 0)))

    launched = _launched(tmp_path)
    assert len(launched) == len(set(launched))


@pytest.mark.integration
def test_cmaes_searches_beside_a_finished_phase_as_it_does_alone(tmp_path: Path) -> None:
    """The phase may still draw what the grid trained, and its draws follow its own results all the same."""
    space: JsonObject = {key: {"type": "int", "low": 0, "high": 20} for key in ("x", "y")}
    search: JsonObject = {**_drawn("cmaes", 0.0, 12), "name": "q", "search_space": space}
    drawn = []
    for place, phases in (("alone", [search]), ("beside", [_p(0, 20), search])):
        root = tmp_path / place
        root.mkdir()
        _trainer(root)
        experiment = _experiment(root, Step(phases, 0))
        run_experiment(experiment)
        drawn.append([row.params for row in phase_trials(experiment, "q")])

    assert drawn[0] == drawn[1]


@pytest.mark.integration
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("key", ["loss", "loss2"])
def test_a_kept_draw_takes_another_phases_measurement_after_a_crash(
    tmp_path: Path, repeated: bool, key: str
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

    reread = run_experiment(_experiment(tmp_path, Step(phases, 0, key=key)))

    assert reread["p"].params == original["q"].params
    assert reread["p"].metric == (2 if key == "loss2" else 1) * original["q"].metric
    assert log.read_text() == before


@pytest.mark.integration
def test_an_unseeded_finite_search_takes_the_draw_its_mirrors_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Share one temporary seed so a partial search takes the input its live sampler would draw."""
    # A fresh seed of 1 draws x=1 in q. Further independent seeds of 0 would draw x=2.
    seeds = itertools.chain([1], itertools.repeat(0))
    monkeypatch.setattr(optuna_ops, "getrandbits", lambda _: next(seeds))
    _trainer(tmp_path)
    search = _part(2, 1, sampler={"type": "random", "seed": None})
    experiment = _experiment(tmp_path, Step([_p(1), search], 1, open=True), persistent=False)

    winners = run_experiment(experiment)

    assert len(_launched(tmp_path)) == 1
    assert winners["q"].params == {"x": 1}
    assert winners["q"].attempt_id == winners["p"].attempt_id
    assert experiment.phases[1].sampler.seed is None


@pytest.mark.integration
def test_an_interrupted_trial_that_finished_leaves_no_trial_for_a_changed_metric(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The spare trial went to one of two crashed values, so reading another key launches nothing for the other."""
    caplog.set_level(logging.INFO)
    _, log = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 1:
            {announce_start(tmp_path / "started")}
            time.sleep(60)
        if launch in (3, 4):
            raise SystemExit(1)
        out.write_text(json.dumps({{"loss": launch, "loss2": launch}}))
        """,
    )
    phase = _p(n_trials=4)
    experiment = _experiment(tmp_path, Step([phase], 5))
    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", experiment)):
        pass
    run_experiment(experiment)
    launched = log.read_text()
    assert len(launched.splitlines()) == 5

    edited = _experiment(tmp_path, Step([phase], 0, key="loss2"))
    assert _counted(edited, caplog) == (0, 0)
    run_experiment(edited)
    assert log.read_text() == launched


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
            _p(1, 2, 5, n_trials=6),
            [5, 1],
            Step([_p(1, 2, 5, n_trials=6)], 1, key="loss2"),
            [1],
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
@pytest.mark.parametrize("search", ["finite", "continuous", "renamed"])
def test_changing_the_metric_preserves_spent_repeat_slots(
    tmp_path: Path, search: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The trials that retried a group without the metric stay spent once another metric can read that group."""
    caplog.set_level(logging.INFO)
    _, log = write_launching_trainer(
        tmp_path,
        """
        metrics = {"loss2": 0} if launch <= 2 else {"loss": launch, "loss2": launch}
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
    before = log.read_text()

    name = "q" if search == "renamed" else "p"
    edited = _experiment(tmp_path, Step([{**phase, "name": name}], 0, key="loss2"))
    assert _counted(edited, caplog) == (0, 0)
    assert run_experiment(edited)[name].metric == 3.5
    assert run_experiment(edited)[name].metric == 3.5
    assert log.read_text() == before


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
def test_a_raise_that_launched_nothing_is_spent_for_a_taken_result(tmp_path: Path) -> None:
    """A child holds only the result it took from its parent, and a raise finds nothing to train. A gate that refuses that result then leaves nothing to train either."""
    _trainer(tmp_path)
    child: JsonObject = {"name": "c", "inherits": ["p"], "n_trials": 1, "search_space": {}}
    run_experiment(_experiment(tmp_path, Step([_p(), child], 3)))
    run_experiment(_experiment(tmp_path, Step([_p(), {**child, "n_trials": 2}], 0)))
    gate: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 0.0}
    gated = _experiment(tmp_path, Step([_p(), {**child, "n_trials": 2, "gates": [gate]}], 0))

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(gated)

    assert len(_launched(tmp_path)) == 3


@pytest.mark.integration
@pytest.mark.parametrize("retried", ["before-the-take", "after-the-take"])
def test_a_raise_trains_a_refused_value_that_another_phase_tried_twice(
    tmp_path: Path, retried: str
) -> None:
    """Two phases refuse x=4, and the first one tried it twice. The second took one of those results, so its raise trains the value instead of taking the other one."""
    _trainer(tmp_path)
    first = _p(2, 4, **_REFUSES_4)
    second = _grid("q", "x", 2.5, 4, **(_KEEPS_2 if retried == "before-the-take" else _REFUSES_4))
    again = {**first, "n_trials": 3}
    earlier = Step([again], 1) if retried == "before-the-take" else Step([first, second], 1)
    raised = Step([again, {**second, "n_trials": 3}], 1)

    for step in (Step([first], 2), earlier, Step([again, second], 1), raised):
        before = len(_launched(tmp_path))
        run_experiment(_experiment(tmp_path, step))
        assert len(_launched(tmp_path)) == before + step.needed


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
        (0.0, -0.0, True),
        (-0.0, 0, True),
        (0, False, False),
        (1, 1.0, False),
        (1, True, False),
        (0.3, 0.3, True),
        (0.3, 0.1 + 0.2, False),
        (0.3, 0.3001, False),
        ("1", 1, False),
    ],
)
@pytest.mark.parametrize("override_format", ["argparse", "json_file"])
def test_a_searched_value_is_the_base_value_it_equals_for_a_trainer(
    override_format: str, base: JsonValue, choice: JsonValue, same: bool
) -> None:
    """Only numeric zeros match across types, and the draw keeps the sampler's spelling."""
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

    assert repr(drawn) == repr({"optim.wd": choice} if same else None)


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
