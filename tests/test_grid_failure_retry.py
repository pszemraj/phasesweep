"""Raised persistent grid and seeded random repeat targets retry failed draws without repeating completed ones.

A phase that stopped or has no winner names the lowest target that launches trials again, and a
winner chosen while some cell failed says so through its survivorship check.
"""

from __future__ import annotations

import logging
import re
import signal
from functools import partial
from pathlib import Path
from typing import Literal

import optuna
import pytest

import phasesweep.engine.phase as phase_ops
import phasesweep.engine.reread as reread_ops
from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Repeats,
    Sampler,
    SearchParam,
)
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsInfeasibleError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.engine.optuna import (
    DrawHistory,
    _trial_run_state,
)
from phasesweep.engine.paths import GENERATION_SUMMARY_FILENAME, _experiment_dir
from phasesweep.engine.state import (
    LEFT_NOTHING_TO_SCORE_ATTR,
    RERUN_OF_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
)
from phasesweep.engine.study_policy import _load_phase_policy_state
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.models import LogRegexExtractor, RequiredFileGate
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.terminal import plural
from tests.conftest import (
    addressed_phase_study,
    bounded_metric,
    count_launches,
    held_run,
    invoke_cli_boundary,
    json_key_metric,
    make_experiment,
    phase_study,
    phase_trials,
    study_name,
    trial_outcome,
    write_call_indexed_trainer,
    write_experiment_config,
    write_flaky_trainer,
    write_launching_trainer,
    write_trainer,
    write_xy_trainer,
)
from tests.experiments import write_experiment
from tests.plan_helpers import most_launches, plan_lines, plan_total


def _grid(
    tmp_path: Path,
    trainer: Path,
    target: int,
    *,
    repeats: bool = False,
    cells: int = 2,
    metric: Metric | None = None,
    n_jobs: int = 1,
) -> Experiment:
    """Build a persistent grid of ``cells`` cells, or two with the repeat axis."""
    phase = Phase(
        name="p",
        n_trials=target,
        n_jobs=n_jobs,
        gpu_policy="none",
        allow_no_gpu_isolation=n_jobs > 1,
        max_consecutive_failures=2,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=1 if repeats else cells)},
        repeats=Repeats(key="seed", values=[1, 2]) if repeats else None,
    )
    return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase], metric=metric)


@pytest.mark.integration
@pytest.mark.parametrize("repeats", [False, True], ids=["grid", "repeat-grid"])
def test_partly_failed_grid_retries_the_failed_cell_only(tmp_path: Path, repeats: bool) -> None:
    """A successful cell closes even when another cell needs an extra attempt."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)
    original = _grid(tmp_path, trainer, 2, repeats=repeats)
    if repeats:
        with pytest.raises(NoFeasibleTrialError) as refused:
            run_experiment(original)
        assert str(refused.value) == (
            "Phase 'p' has no winner: no repeat group is complete; each needs all 2 trials inside "
            "the bounds. phases[p].n_trials=3 runs the 1 missing result."
        )
    else:
        assert run_experiment(original)["p"].metric == 1.0
    assert count_launches(calls) == 2

    raised = _grid(tmp_path, trainer, 3, repeats=repeats)
    assert run_experiment(raised)["p"].metric == 1.0
    trials = phase_trials(raised)
    assert [trial.state.name for trial in trials] == ["FAIL", "COMPLETE", "COMPLETE"]
    assert trials[2].params == trials[0].params
    assert trials[2].params != trials[1].params
    for target in (3, 4):
        assert run_experiment(_grid(tmp_path, trainer, target, repeats=repeats))["p"].metric == 1.0
    assert count_launches(calls) == 3


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "script", "limit", "configured", "named", "covers", "launches"),
    [
        pytest.param({}, "FF", 9, 2, 4, True, 2, id="failed-grid"),
        pytest.param({"high": 3}, "NNN", 9, 3, 6, True, 3, id="fixed-trainer-output"),
        pytest.param({"high": 8}, "FFFFF", 5, 8, 13, True, 8, id="failed-grid-streak"),
        pytest.param({"high": 3}, "FF", 2, 9, 10, True, 3, id="streak-under-a-spare-target"),
        # A raise to 5 would launch one member and complete no group.
        pytest.param({"repeats": 2}, "FFFF", 9, 4, 8, True, 4, id="failed-grid-groups"),
        pytest.param({}, "FI", 9, 2, 3, True, 1, id="grid-one-cell-failed"),
        pytest.param({}, "IF", 2, 2, 3, True, 1, id="mixed-streak"),
        # The target asked for two of the five cells, which the three never drawn and the failed ones can be.
        pytest.param(
            {"high": 5, "allow_partial_grid": True}, "FF", 9, 2, 4, True, 2, id="partial-grid"
        ),
        pytest.param(
            {"high": 3, "allow_partial_grid": True}, "II", 9, 2, 3, False, 1, id="cell-never-drawn"
        ),
        pytest.param({"space": False}, "F", 9, 1, 2, True, 1, id="fixed-configuration"),
        pytest.param({"sampler": "tpe", "high": 9}, "II", 9, 2, 3, False, 1, id="tpe"),
        pytest.param({"sampler": "tpe", "high": 9}, "FF", 2, 5, 7, True, 5, id="tpe-streak"),
        pytest.param(
            {"sampler": "tpe", "high": None}, "FFFF", 4, 4, 8, True, 4, id="all-crashed-tpe"
        ),
        pytest.param(
            {"sampler": "random", "high": None}, "FFFF", 9, 4, 8, True, 4, id="all-crashed-random"
        ),
        pytest.param(
            {"sampler": "random", "high": None}, "NN", 9, 2, 4, True, 2, id="unread-endless"
        ),
        pytest.param(
            {"sampler": "tpe", "high": None}, "NN", 2, 3, 5, True, 3, id="unread-endless-streak"
        ),
        # Nothing is left to retry, so 7 and 8 fill no new group of three and launch nothing.
        pytest.param(
            {"sampler": "random", "repeats": 3, "high": 9},
            "IIIIII",
            9,
            6,
            9,
            False,
            3,
            id="next-group",
        ),
    ],
)
def test_the_target_a_phase_without_a_winner_names_runs_every_result_it_lacks(
    tmp_path: Path,
    shape: dict[str, object],
    script: str,
    limit: int,
    configured: int,
    named: int,
    covers: bool,
    launches: int,
) -> None:
    """The live stop and the next run name a target that covers the requested results, or the next draw or whole group when no result is owed."""
    trainer, calls = _scripted_trainer(tmp_path, script)

    shaped = partial(_shaped, tmp_path, trainer, limit=limit, **shape)

    sentence = (
        f" phases[p].n_trials={named} runs the {plural(launches, 'missing result')}."
        if covers
        else f" It runs again once phases[p].n_trials is at least {named}."
    )
    with pytest.raises(NoFeasibleTrialError) as live:
        run_experiment(shaped(configured))
    with pytest.raises((PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError)) as refused:
        run_experiment(shaped(configured))
    for error in (live.value, refused.value):
        assert error.remediation is None
        assert str(error).endswith(sentence), error
    assert len(calls.read_text().splitlines()) == len(script)
    if not covers:
        for target in range(configured + 1, named):
            with pytest.raises((PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError)):
                run_experiment(shaped(target))

    run_experiment(shaped(named))

    assert len(calls.read_text().splitlines()) == len(script) + launches
    if covers:
        trials = phase_trials(shaped(named))
        measured = [trial for trial in trials if trial.state.name == "COMPLETE"]
        assert len(DrawHistory(trials).measured) == len(measured)


@pytest.mark.integration
def test_the_named_target_trains_the_crashed_values_and_not_the_diverged_one(
    tmp_path: Path,
) -> None:
    """The first value ended with NaN, which training it again would repeat. The named target has a slot for each of the two that crashed, and they get it."""
    trainer, _ = _scripted_trainer(tmp_path, "NFF")
    with pytest.raises(NoFeasibleTrialError, match=r"phases\[p\]\.n_trials=5 runs the rest"):
        run_experiment(_shaped(tmp_path, trainer, 3, limit=9, high=3))

    raised = _shaped(tmp_path, trainer, 5, limit=9, high=3)
    run_experiment(raised)

    params = [trial.params for trial in phase_trials(raised)]
    assert params[3:] == params[1:3]


@pytest.mark.integration
def test_the_named_target_counts_the_trials_that_values_added_since_use_up(tmp_path: Path) -> None:
    """The phase stopped at a diverged value, gained one value with its trial, and stopped at a crash. The text names the five trials that run the crashed value and the two never tried, and leaves the diverged one, whose trainer finished, to corrected settings."""
    trainer, calls = _scripted_trainer(tmp_path, "NF")
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_shaped(tmp_path, trainer, 3, limit=1, high=3))
    with pytest.raises(NoFeasibleTrialError, match=r"1 of 2 trainers finished; .*=5 runs the rest"):
        run_experiment(_shaped(tmp_path, trainer, 4, limit=1, high=4))
    assert count_launches(calls) == 2

    named = _shaped(tmp_path, trainer, 5, limit=1, high=4)
    run_experiment(named)

    assert count_launches(calls) == 2 + 3
    diverged, *others = [trial.params["x"] for trial in addressed_phase_study(named).trials]
    assert diverged not in others


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["grid", "tpe"])
def test_spare_trials_do_not_train_a_diverged_value_again_until_the_target_is_raised(
    tmp_path: Path, sampler: Literal["grid", "tpe"]
) -> None:
    """Six trials for two values, of which the first ends with NaN, train two. A higher target, as after a fix in the trainer, runs the diverged value once more."""
    trainer, calls = _scripted_trainer(tmp_path, "N.")
    for _ in range(2):
        run_experiment(_shaped(tmp_path, trainer, 6, limit=9, high=2, sampler=sampler))
        assert count_launches(calls) == 2

    raised = _shaped(tmp_path, trainer, 7, limit=9, high=2, sampler=sampler)
    for _ in range(2):
        run_experiment(raised)
        assert count_launches(calls) == 3
    trials = phase_trials(raised)
    assert trials[2].params == trials[0].params


@pytest.mark.integration
@pytest.mark.parametrize("corrected", [True, False], ids=["corrected", "raised-alone"])
def test_a_value_that_always_crashes_beside_misread_ones_is_retried_once(
    tmp_path: Path, corrected: bool
) -> None:
    """The text offers corrected settings and an ``n_trials`` for the crashed value. Both edits together, or the raise alone, launch that value once and train no finished one again; after the raise alone the text names no further number, because the next retry would go to a finished value."""
    trainer, calls = _scripted_trainer(tmp_path, "F..FFFF")

    shaped = partial(_shaped, tmp_path, trainer, limit=9, high=3)

    with pytest.raises(NoFeasibleTrialError, match=r"phases\[p\]\.n_trials=4 runs the rest"):
        run_experiment(shaped(3, metric=_MISTYPED_X))
    if corrected:
        run_experiment(shaped(4))
    else:
        raised = shaped(4, metric=_MISTYPED_X)
        with pytest.raises(NoFeasibleTrialError, match=r"again without retraining\.$"):
            run_experiment(raised)

        trials = phase_trials(raised)
        assert trials[3].params == trials[0].params
    assert count_launches(calls) == 4


_DEFAULT_X = bounded_metric(max=1.0)
_BOUNDED_X = Metric(
    extractor=LogRegexExtractor(type="log_regex", pattern=r"^x=(?P<value>[\d.]+)"),
    max=1.0,
)
_MODEL = RequiredFileGate(type="required_file", path="model.bin")
_STDOUT = RequiredFileGate(type="required_file", path="stdout.log")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("taken", "edit", "targets"),
    [
        pytest.param(False, {}, (8,), id="none-targets0"),
        pytest.param(False, {"metric": _BOUNDED_X}, (8,), id="metric-targets1"),
        pytest.param(False, {"gates": (_STDOUT,)}, (8,), id="gate-targets2"),
        pytest.param(False, {"high": 5}, (8, 9), id="value-added-targets3"),
        pytest.param(False, {"high": 5}, (9,), id="value-added-targets4"),
        pytest.param(True, {}, (8,), id="taken-none"),
        pytest.param(True, {"gates": ()}, (8,), id="taken-no-gate"),
        pytest.param(True, {"gates": (_MODEL, _STDOUT)}, (8,), id="taken-gate"),
        pytest.param(True, {"metric": _BOUNDED_X}, (8,), id="taken-metric"),
        pytest.param(True, {"metric": _BOUNDED_X}, (7, 8), id="taken-metric-before-raise"),
    ],
)
def test_a_raise_by_one_launches_one_trial_after_a_retry_scored(
    tmp_path: Path, taken: bool, edit: dict[str, object], targets: tuple[int, ...]
) -> None:
    """All seven trials stay spent after a successful retry, including a borrowed result rejected by the file gate."""
    script = ".FF.FF." if taken else "FFN.FF."
    trainer, calls = _scripted_trainer(tmp_path, script, keeps_file_from=int(taken))
    grid = partial(_shaped, tmp_path, trainer, limit=9, high=4, gates=(_MODEL,) if taken else ())
    donor = None
    if taken:
        fixed = grid(1, gates=(), space={"x": IntParam(type="int", low=2, high=2)})
        donor = fixed.phase("p").model_copy(update={"name": "a"})

    edited = partial(grid, **edit)
    for target, build in [(4, grid), (7, grid), *((n, edited) for n in (*targets, targets[-1]))]:
        experiment = build(target)
        if donor is not None:
            experiment = experiment.model_copy(update={"phases": [donor, *experiment.phases]})
        run_experiment(experiment)
        assert count_launches(calls) == target


@pytest.mark.integration
@pytest.mark.parametrize(
    ("failures", "limit", "edit"),
    [("FFFF", 5, None), ("FFFF", 5, "gate"), ("FFFF", 4, "dropped-value"), ("IFFF", 5, None)],
    ids=["raise", "raise-and-gate", "raise-and-dropped-value", "beside-a-bound"],
)
def test_a_raise_after_crashes_starts_the_failure_count_anew(
    tmp_path: Path, failures: str, limit: int, edit: str | None
) -> None:
    """No value of a phase has a usable result, most because they crashed. A raise trains every value that still lacks one, although the first crashes once more, which would reach the failure limit with the failures from before. A whole streak after the raise still stops the phase."""
    values = 3 if edit == "dropped-value" else 4
    retried = min(values, failures.count("F"))
    script = failures + "F" + "." * (retried - 1) + "F" * limit
    trainer, calls = _scripted_trainer(tmp_path, script)

    shaped = partial(_shaped, tmp_path, trainer, limit=limit)
    gates = (RequiredFileGate(type="required_file", path="stdout.log"),) if edit == "gate" else ()

    with pytest.raises(PhaseSweepError):
        run_experiment(shaped(4, high=4))

    raised = 4 + retried
    run_experiment(shaped(raised, high=values, gates=gates))
    assert len(calls.read_text().splitlines()) == raised

    with pytest.raises(PhaseSweepError, match=f"{limit} consecutive trials failed"):
        run_experiment(shaped(raised + limit + 4, high=values + limit + 4, gates=gates))
    assert len(calls.read_text().splitlines()) == raised + limit


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["grid", "tpe"])
@pytest.mark.parametrize(("target", "retries"), [(5, 1), (6, 2)], ids=["used-up", "one-lapsed"])
@pytest.mark.parametrize("lowered", [2, 4])
def test_a_lowered_target_gives_no_trial_back(
    tmp_path: Path, lowered: int, target: int, retries: int, sampler: Literal["grid", "tpe"]
) -> None:
    """Two of three values crash twice each, which uses up five trials. An edit that also lowers ``n_trials`` launches nothing, and neither does the return to the earlier target, also when that was above five. The next raise by one launches as many retries as it makes room for."""
    trainer, calls = _scripted_trainer(tmp_path, "FF.FFF")

    shaped = partial(
        _shaped,
        tmp_path,
        trainer,
        limit=9,
        high=3,
        sampler=sampler,
        allow_partial_grid=sampler == "grid",
    )
    run_experiment(shaped(target))
    for n_trials, launched in ((lowered, 5), (target, 5), (target + 1, 5 + retries)):
        run_experiment(shaped(n_trials, metric=_BOUNDED_X))
        assert len(calls.read_text().splitlines()) == launched


@pytest.mark.integration
@pytest.mark.parametrize(
    ("edit", "sampler"),
    [
        ("same-reading", "grid"),
        ("new-gate", "grid"),
        ("reorder", "grid"),
        ("range", "grid"),
        ("same-reading", "random"),
        ("same-reading", "tpe"),
        ("switch-sampler", "tpe"),
        ("new-value", "grid"),
        ("restored-value", "tpe"),
    ],
)
def test_a_raise_after_narrowing_retries_the_retained_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    edit: str,
    sampler: Literal["grid", "random", "tpe"],
) -> None:
    """After six values shrink to three, the fourth slot retries the failed value across samplers, equivalent grids and gate edits."""
    trainer, calls = write_launching_trainer(
        tmp_path,
        """
        result = {} if args.x == 2 and not saves else {"loss": abs(args.x - 2)}
        out.write_text(json.dumps(result))
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )
    caplog.set_level(logging.INFO)
    steps = [(6, 6, 6), (3, 3, 0)]
    if edit in ("new-value", "restored-value"):
        steps.extend([(4, 5, 2 if edit == "new-value" else 1), (4, 5, 0)])
    else:
        steps.extend([(3, 4, 1), (3, 4, 0), (6, 6, 0)])
    for cells, target, expected in steps:
        space: dict[str, SearchParam] | bool = True
        if edit == "new-value" and cells == 4:
            space = {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 7])}
        if edit in ("reorder", "range") and not (edit == "range" and target == 4):
            values = list(range(1, cells + 1))
            if target == 4:
                values.reverse()
            space = {"x": CategoricalParam(type="categorical", choices=values)}
        config = _shaped(
            tmp_path,
            trainer,
            target,
            limit=2,
            high=cells,
            metric=json_key_metric("loss"),
            space=space,
            sampler="grid" if edit == "switch-sampler" and target != 4 else sampler,
            gates=(_STDOUT,) if edit == "new-gate" and target == 4 else (),
        )
        before = count_launches(calls)
        caplog.clear()
        run_experiment(config, dry_run=True)
        assert most_launches(caplog, "p") == expected
        winner = run_experiment(config)["p"]
        assert count_launches(calls) - before == expected
        assert (winner.params["x"] == 2) == (before + expected > 6)
        (tmp_path / "saves").touch()


_THREE_CELLS: dict[str, SearchParam] = {
    "x": CategoricalParam(type="categorical", choices=[1, 2, 3])
}
_FIXED_W: dict[str, SearchParam] = {"w": CategoricalParam(type="categorical", choices=[1])}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("targets", "choices", "singleton", "edited", "named"),
    [
        ([3, 6], [1, 2, 3, 4], False, 4, (11, 4)),
        ([4], [1, 2, 3, 4, 5], False, 4, (8, 4)),
        ([5], [1, 2, 3], True, 3, (8, 3)),
    ],
    ids=["value-added", "more-values-than-trials", "singleton-added"],
)
def test_the_target_a_stopped_phase_names_after_a_search_edit_launches_what_it_says(
    tmp_path: Path,
    targets: list[int],
    choices: list[int],
    singleton: bool,
    edited: int,
    named: tuple[int, int],
) -> None:
    """Every trial crashes, some values twice. An edit of the search comes with a lower ``n_trials``, and the phase then names the target that runs its missing results. That target launches as many trials, whatever the phase had retried before the edit."""
    trainer, calls = _scripted_trainer(tmp_path, "F" * 30)

    shaped = partial(
        _shaped, tmp_path, trainer, limit=99, allow_partial_grid=True, trainer_config={"w": 1}
    )
    for target in targets:
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(shaped(target, space=_THREE_CELLS))

    space: dict[str, SearchParam] = {"x": CategoricalParam(type="categorical", choices=choices)}
    if singleton:
        space.update(_FIXED_W)
    with pytest.raises(NoFeasibleTrialError) as stopped:
        run_experiment(shaped(edited, space=space))
    assert f"n_trials={named[0]} runs the {named[1]} missing results." in str(stopped.value)

    before = count_launches(calls)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(shaped(named[0], space=space))
    assert count_launches(calls) - before == named[1]


@pytest.mark.integration
@pytest.mark.parametrize("lowered", [1, 2])
@pytest.mark.parametrize("sampler", ["grid", "tpe", "random"])
def test_the_target_named_after_an_edit_finds_the_best_value_once_the_trainer_works(
    tmp_path: Path, sampler: Literal["grid", "tpe", "random"], lowered: int
) -> None:
    """Every trial crashes, one value of the finite search twice. The metric is corrected and ``n_trials`` lowered in one edit, and the trainer is fixed afterwards. The target that the stopped phase names measures as many values as it says, all that ``n_trials`` covers, so the best one wins and the child inherits it. An endless search trains on at the target it names."""
    calls, fixed = tmp_path / "calls.log", tmp_path / "fixed"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys
        from pathlib import Path

        args = dict(arg.lstrip("-").split("=", 1) for arg in sys.argv[1:] if "=" in arg)
        with Path({str(calls)!r}).open("a") as log:
            log.write(args["x"] + "\\n")
        if not Path({str(fixed)!r}).exists():
            sys.exit(1)
        print("x=" + str(3 - float(args["x"])))
        """,
    )
    child = Phase(
        name="q",
        inherits=["p"],
        n_trials=1,
        sampler=Sampler(type="grid"),
        search_space={"y": CategoricalParam(type="categorical", choices=[7])},
    )

    def chain(target: int, metric: Metric) -> Experiment:
        experiment = _shaped(
            tmp_path,
            trainer,
            target,
            limit=9,
            sampler=sampler,
            high=None if sampler == "random" else 2,
            allow_partial_grid=sampler == "grid",
        )
        phases = [*experiment.phases, child]
        return experiment.model_copy(update={"phases": phases, "metric": metric})

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(chain(3, _EITHER_NAME))
    with pytest.raises(NoFeasibleTrialError) as stopped:
        run_experiment(chain(lowered, _ANY_VALUE))
    named = re.search(r"n_trials(?:=| is at least )(\d+)(?: runs the (\d+))?", str(stopped.value))
    assert named is not None
    fixed.touch()
    before = count_launches(calls)

    winners = run_experiment(chain(int(named[1]), _ANY_VALUE))

    trained = [float(line) for line in calls.read_text().splitlines()[before:]]
    assert trained[-1] == winners["p"].params["x"] == max(trained[:-1])
    if sampler != "random":
        assert len(trained[:-1]) == int(named[2]) >= lowered
    run_experiment(chain(int(named[1]), _ANY_VALUE))
    assert count_launches(calls) == before + len(trained)


@pytest.mark.integration
def test_a_retry_without_a_result_owes_nothing_once_a_later_one_crashed(tmp_path: Path) -> None:
    """Two of three values crash. The first one's retry leaves no result, so it runs again and crashes, and the second one's retry crashes too. A corrected metric launches nothing. A raise by one beside an earlier phase that trains the second value launches that training alone: the phase takes it as its next trial and owes the first value no further run."""
    trainer, calls = _scripted_trainer(tmp_path, "FF.NFF")

    def launched(target: int, *, corrected: bool = True, lent: bool = False) -> int:
        experiment = _shaped(tmp_path, trainer, target, limit=9, high=3)
        phase = experiment.phases[0]
        space = {"x": IntParam(type="int", low=2, high=2)}
        lender = phase.model_copy(update={"name": "a", "n_trials": 1, "search_space": space})
        update: dict[str, object] = {"phases": [lender, phase] if lent else [phase]}
        if corrected:
            update["metric"] = _BOUNDED_X
        before = count_launches(calls)
        run_experiment(experiment.model_copy(update=update))
        return count_launches(calls) - before

    assert launched(5, corrected=False) == 6
    assert launched(5) == 0
    assert launched(6, lent=True) == 1


@pytest.mark.integration
def test_a_replaced_value_leaves_the_trials_spent_before_it(tmp_path: Path) -> None:
    """Two of three values crash twice each, and a fourth value takes the trial of one retry. Replacing it with a fifth and raising ``n_trials`` by two launches that value and one retry, as adding the fifth at once does."""
    trainer, calls = _scripted_trainer(tmp_path, "FF.FF..FF")

    shaped = partial(_shaped, tmp_path, trainer, limit=9)
    run_experiment(shaped(5, space=_THREE_CELLS))
    for target, added, launches in ((5, 4, 5 + 1), (7, 5, 5 + 1 + 2)):
        space = {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, added])}
        run_experiment(shaped(target, space=space))
        assert count_launches(calls) == launches


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["metric", "singleton-added", "choices-reversed", "sampler"])
@pytest.mark.parametrize("targets", [[4, 5], [5]], ids=["then-raised", "beside-a-raise"])
def test_an_edit_undone_leaves_the_trials_spent_under_it(
    tmp_path: Path, edit: str, targets: list[int]
) -> None:
    """Two of three values crash, and one of them again in a raise by one with an edit that changes no trainer input. Undoing that edit launches nothing, and the next raise by one retries the other value alone, whether they come together or apart."""
    trainer, calls = _scripted_trainer(tmp_path, "FF.F")

    shaped = partial(_shaped, tmp_path, trainer, limit=9, trainer_config={"w": 1})
    space = _THREE_CELLS
    if edit == "choices-reversed":
        space = {"x": CategoricalParam(type="categorical", choices=[3, 2, 1])}
    elif edit == "singleton-added":
        space = space | _FIXED_W
    edited = shaped(
        4,
        space=space,
        sampler="random" if edit == "sampler" else "grid",
        metric=_BOUNDED_X if edit == "metric" else _DEFAULT_X,
    )
    run_experiment(shaped(3, space=_THREE_CELLS))
    run_experiment(edited)
    for target in targets:
        run_experiment(shaped(target, space=_THREE_CELLS))
        assert count_launches(calls) == target


@pytest.mark.integration
@pytest.mark.parametrize("gated", [False, True], ids=["raise", "raise-and-gate"])
def test_a_raise_past_a_streak_that_an_unread_result_ended_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gated: bool
) -> None:
    """Two crashes and a result without the metric reach the failure limit after a success. A raise starts the count anew, also when the same edit adds a gate and the last result is read again."""
    trainer, calls = _scripted_trainer(tmp_path, ".FFN")
    stopped = _shaped(tmp_path, trainer, 4, limit=3, high=4)
    run_experiment(stopped)
    raised = _shaped(tmp_path, trainer, 6, limit=3, high=4)
    if gated:
        gate = RequiredFileGate(type="required_file", path="stdout.log")
        phase = raised.phase("p").model_copy(update={"gates": [gate]})
        raised = raised.model_copy(update={"phases": [phase]})

    with caplog.at_level(logging.INFO):
        run_experiment(raised, dry_run=True)
    assert plan_total(caplog).startswith("would launch 2 trials")
    run_experiment(raised)

    assert count_launches(calls) == 4 + 2


@pytest.mark.integration
def test_the_dry_run_counts_no_more_launches_than_the_target_leaves(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two of four values crashed, and a doubled target comes with another metric. Whatever the re-reads and launches give, the run cannot launch more trials than are left."""
    trainer, _ = _scripted_trainer(tmp_path, "FF")
    run_experiment(_shaped(tmp_path, trainer, 4, limit=9, high=4))
    edited = _shaped(tmp_path, trainer, 8, limit=9, high=4, metric=_BOUNDED_X)

    with caplog.at_level(logging.INFO):
        run_experiment(edited, dry_run=True)

    assert most_launches(caplog, "p") == 8 - 4


def _ordered_trainer(
    tmp_path: Path, order: list[tuple[int, str]], *, workers: int, held: bool = False
) -> tuple[Path, Path]:
    """Write a trainer whose trials, listed by number, end in this order, each once every worker has its next one: ``F`` crashes, ``N`` prints no metric, ``Y`` prints it as ``y`` and any other letter as ``x``. A trial that is not listed scores at once, or with ``held`` hangs once all of those ended and crashes after the test wrote ``released``."""
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, sys, time
        from pathlib import Path

        calls = Path({str(calls)!r})
        with calls.open("a") as log:
            log.write("run\\n")
        order = {order!r}
        ends = dict(order)
        trial = int(os.environ["PHASESWEEP_TRIAL_ID"])
        ledger = Path({str(tmp_path / "studies.journal")!r})
        if {held} and trial not in ends:
            while ledger.read_text().count({TRIAL_OUTCOME_ATTR!r}) < len(order):
                time.sleep(0.05)
            while not Path({str(tmp_path / "released")!r}).exists():
                Path({str(tmp_path / "started")!r}).touch()
                time.sleep(0.05)
            sys.exit(1)
        ahead = [number for number, _ in order].index(trial) if trial in ends else 0
        started = min(ahead + {workers}, len(order))
        while (
            ledger.read_text().count({TRIAL_OUTCOME_ATTR!r}) < ahead
            or len(calls.read_text().splitlines()) < started
        ):
            time.sleep(0.05)
        end = ends.get(trial, ".")
        if end == "F":
            sys.exit(1)
        print({{"N": "nothing", "Y": "y=0.5"}}.get(end, "x=0.5"))
        """,
    )
    return trainer, calls


_MISTYPED_X = Metric(
    extractor=LogRegexExtractor(type="log_regex", pattern=r"lsos=(?P<value>\S+)"),
    max=1.0,
)

#: Two more patterns for the value those trainers print. The first reads it under the name ``y`` too.
_EITHER_NAME, _ANY_VALUE = (
    Metric(extractor=LogRegexExtractor(type="log_regex", pattern=pattern))
    for pattern in (r"[xy]=(?P<value>.+)", r"x=(?P<value>.+)")
)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("workers", "order", "written", "launched"),
    [
        pytest.param(2, [(1, "."), (0, "F"), (2, "F"), (3, ".")], None, 0, id="stands"),
        # The rows of trials 0 and 1 are in, and that of the first one to crash is not.
        pytest.param(3, [(2, "F"), (1, "F"), (0, "F"), (3, ".")], 2, 0, id="cut-short"),
        pytest.param(2, [(1, "."), (0, "Y"), (2, "F"), (3, ".")], None, 4, id="one-now-scores"),
    ],
)
def test_a_changed_metric_keeps_the_stop_that_a_parallel_trial_outlived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    order: list[tuple[int, str]],
    written: int | None,
    launched: int,
) -> None:
    """Two trials fail in a row and stop the phase while another one trains on and scores. Read by another metric the phase stays stopped, also when Ctrl-C cuts the first such run after two rows, unless that metric reads one of the failures."""
    trainer, calls = _ordered_trainer(tmp_path, order, workers=workers)
    with pytest.raises(PhaseSweepError, match="2 consecutive trials failed"):
        run_experiment(_grid(tmp_path, trainer, 8, cells=8, n_jobs=workers))
    assert count_launches(calls) == 4
    edited = _grid(tmp_path, trainer, 8, cells=8, n_jobs=workers, metric=_EITHER_NAME)
    if written is not None:
        write = reread_ops._write_adopted

        def cut(study: optuna.Study, step: reread_ops.Adopt) -> None:
            write(study, step)
            if len(study.get_trials(deepcopy=False)) == written:
                raise KeyboardInterrupt

        with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
            patched.setattr(reread_ops, "_write_adopted", cut)
            run_experiment(edited)

    if launched:
        run_experiment(edited)
    else:
        # A second edit reads the results of the study that the first one opened.
        for each in (edited, _grid(tmp_path, trainer, 8, cells=8, metric=_ANY_VALUE)):
            for dry_run in (True, False):
                with pytest.raises(PhaseSweepError, match="2 consecutive trials failed"):
                    run_experiment(each, dry_run=dry_run)
    assert count_launches(calls) == 4 + launched


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "targets", "repeats", "metric"),
    [
        pytest.param(".FFFF", (6, 8), False, _ANY_VALUE, id="grid"),
        pytest.param(".F.FF", (2, 7), True, _BOUNDED_X, id="repeated-random"),
    ],
)
def test_a_changed_metric_keeps_the_stop_that_followed_a_raise(
    tmp_path: Path, script: str, targets: tuple[int, int], repeats: bool, metric: Metric
) -> None:
    """The raise answers the first stop and can complete a repeat group. A metric edit then respects the streak that followed the raise."""
    trainer, calls = _scripted_trainer(tmp_path, script)
    initial, raised = targets
    streak = "2 consecutive trials failed"
    if repeats:
        shaped = partial(
            _shaped, tmp_path, trainer, limit=2, sampler="random", high=None, repeats=2
        )
    else:
        shaped = partial(_grid, tmp_path, trainer, cells=6)

    error = NoFeasibleTrialError if repeats else PhaseSweepError
    with pytest.raises(error, match=None if repeats else streak):
        run_experiment(shaped(initial))
    for experiment in (shaped(raised), shaped(raised, metric=metric)):
        with pytest.raises(PhaseSweepError, match=streak):
            run_experiment(experiment)

    assert count_launches(calls) == 5


@pytest.mark.integration
@pytest.mark.parametrize(
    ("workers", "order", "launched"),
    [
        pytest.param(2, [(1, "N"), (0, "."), (2, "N")], 2, id="a-score-between"),
        pytest.param(3, [(0, "."), (2, "."), (3, "Y"), (1, "Y")], 0, id="the-last-two"),
    ],
)
def test_a_changed_metric_counts_failures_in_the_order_the_trials_ended(
    tmp_path: Path, workers: int, order: list[tuple[int, str]], launched: int
) -> None:
    """Another metric reads no value for two trials that were launched apart, or one after the other, and ended the other way round. Two failures in a row end the retries of a raise in the same edit, and two with a score between them do not."""
    trainer, calls = _ordered_trainer(tmp_path, order, workers=workers)
    cells = len(order)

    grid = partial(_grid, tmp_path, trainer, cells=cells, n_jobs=workers)

    run_experiment(grid(cells, metric=_EITHER_NAME))
    run_experiment(grid(cells + 2, metric=_ANY_VALUE))

    assert count_launches(calls) == cells + launched


@pytest.mark.integration
@pytest.mark.parametrize(
    ("workers", "order", "launched"),
    [
        (1, [(0, "."), (1, "Y"), (2, "F")], 0),
        (1, [(0, "."), (1, "F"), (2, "Y")], 0),
        (1, [(0, "Y"), (1, "."), (2, "F")], 1),
        (2, [(1, "F"), (0, "."), (2, "F")], 1),
        (2, [(1, "."), (0, "Y"), (2, "F")], 0),
        (3, [(0, "F"), (2, "."), (1, "F")], 1),
    ],
)
def test_the_failure_limit_after_an_edit_counts_every_result_before_a_ctrl_c(
    tmp_path: Path, workers: int, order: list[tuple[int, str]], launched: int
) -> None:
    """Ctrl-C stops a search before two failures in a row did. The metric is then edited so that it no longer reads one of the results, and each further trial crashes. The phase stops after the second failure in a row, counted in the order the trials ended, those before the edit among them."""
    trainer, calls = _ordered_trainer(tmp_path, order, workers=workers, held=True)
    config = write_experiment_config(
        tmp_path / "experiment.yaml",
        _grid(tmp_path, trainer, 8, cells=8, n_jobs=workers, metric=_EITHER_NAME),
    )
    with held_run(tmp_path, config):
        pass
    (tmp_path / "released").touch()
    before = count_launches(calls)
    edited = _grid(tmp_path, trainer, 8, cells=8, metric=_ANY_VALUE)

    for _ in range(2):
        with pytest.raises(PhaseSweepError, match="2 consecutive trials failed"):
            run_experiment(edited)
        assert count_launches(calls) == before + launched


@pytest.mark.integration
def test_a_crash_is_no_final_refusal_while_a_child_is_to_train_that_value(tmp_path: Path) -> None:
    """The one value of a phase crashed. Added before it are a phase whose winner is still open and a child of it that searches the crashed value. The dry run goes on as the run does, which takes the child's result."""
    trainer, launches = write_xy_trainer(tmp_path, fail_x=2)

    def grid(name: str, key: str, *values: int, target: int, parent: str | None = None) -> Phase:
        return Phase(
            name=name,
            n_trials=target,
            allow_partial_grid=True,
            inherits=[] if parent is None else [parent],
            sampler=Sampler(type="grid", seed=0),
            search_space={key: CategoricalParam(type="categorical", choices=list(values))},
        )

    def sweep(*phases: Phase) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            trainer_config={"y": 1},
            metric=json_key_metric("loss"),
            phases=list(phases),
        )

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(sweep(grid("p", "x", 2, target=1)))
    write_xy_trainer(tmp_path)
    grown = sweep(
        grid("a", "y", 1, 2, target=2),
        grid("q", "x", 1, 2, target=2, parent="a"),
        grid("p", "x", 2, 4, target=1),
    )

    run_experiment(grown, dry_run=True)
    assert run_experiment(grown)["p"].params == {"x": 2}
    assert count_launches(launches) == 1 + 4


@pytest.mark.integration
def test_a_dry_run_names_the_abort_that_a_changed_gate_leaves_standing(tmp_path: Path) -> None:
    """A crash stopped the phase with a value untried, and a gate is added. The run reads the measured trial again, which cannot undo the abort, so the plan names it as the run does."""
    trainer, calls = _scripted_trainer(tmp_path, ".F")
    stopped = _shaped(tmp_path, trainer, 3, limit=1, high=3)
    with pytest.raises(PhaseSweepError):
        run_experiment(stopped)
    gate = RequiredFileGate(type="required_file", path="stdout.log")
    phase = stopped.phases[0].model_copy(update={"gates": [gate]})
    edited = stopped.model_copy(update={"phases": [phase]})

    for dry_run in (True, False):
        with pytest.raises(PhaseSweepError, match=r"n_trials=4 runs the 2 missing results"):
            run_experiment(edited, dry_run=dry_run)
    assert count_launches(calls) == 2


@pytest.mark.integration
@pytest.mark.parametrize("tightened", [False, True], ids=["bound-kept", "bound-added"])
def test_a_raise_measures_on_past_results_outside_the_bounds(
    tmp_path: Path, tightened: bool
) -> None:
    """Two trials end outside the bounds, which hits the failure limit, or an edit moves the bounds past both. Either way a raised ``n_trials`` goes on until two more in a row end outside."""
    trainer, calls = _scripted_trainer(tmp_path, "IIIIII")

    shaped = partial(_shaped, tmp_path, trainer, limit=2, sampler="tpe", high=None)

    if tightened:
        run_experiment(shaped(2, metric=bounded_metric(max=1000.0)))
    with pytest.raises(NoFeasibleTrialError, match="corrected bound judges them again"):
        run_experiment(shaped(2))
    assert count_launches(calls) == 2
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(shaped(3))
    assert count_launches(calls) == 3
    with pytest.raises(PhaseSweepError, match="2 consecutive trials"):
        run_experiment(shaped(9))

    assert count_launches(calls) == 5


@pytest.mark.integration
def test_a_value_interrupted_twice_trains_before_the_queued_retries(tmp_path: Path) -> None:
    """Two of three values crash and Ctrl-C stops the third, twice. Its next run goes before the retries that ``n_trials`` pays for, and at an ``n_trials`` lowered to the three values it is the only one."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch < 3:
            raise SystemExit(1)
        if launch < 5:
            Path({str(tmp_path / "started")!r}).touch()
            time.sleep(60)
        print(f"x={{launch / 10}}")
        """,
    )

    shaped = partial(_shaped, tmp_path, trainer, limit=9, high=3)

    config = write_experiment_config(tmp_path / "experiment.yaml", shaped(5))
    for _ in range(2):
        with held_run(tmp_path, config):
            pass
        (tmp_path / "started").unlink()
    assert count_launches(launches) == 4

    assert run_experiment(shaped(3))["p"].metric == 0.5
    assert count_launches(launches) == 5
    run_experiment(shaped(5))
    assert count_launches(launches) == 7


@pytest.mark.integration
def test_a_target_raised_one_at_a_time_takes_turns_between_the_failures(tmp_path: Path) -> None:
    """The first value crashes again when it is retried. The next raise goes to the value that finished without a score, whose trainer may be fixed by now, and not to the crash once more."""
    trainer, _ = _scripted_trainer(tmp_path, "FNF")
    for target in (2, 3):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(_shaped(tmp_path, trainer, target, limit=9, high=2))

    raised = _shaped(tmp_path, trainer, 4, limit=9, high=2)
    run_experiment(raised)

    params = [trial.params for trial in phase_trials(raised)]
    assert params[2:] == params[:2]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "script", "limit", "configured", "trainers", "results", "raised", "left"),
    [
        ({}, "..", 9, 2, "All 2 trainers", "their results", None, 0),
        ({"high": 3}, "..", 2, 3, "All 2 trainers", "their results", None, 1),
        ({}, "F.", 9, 2, "1 of 2 trainers", "its result", 3, 1),
        ({"space": False}, ".", 9, 1, "The trainer", "its result", None, 0),
    ],
    ids=["target-met", "streak", "beside-a-crash", "fixed-configuration"],
)
def test_correcting_a_read_needs_no_retraining_even_when_a_trainer_fix_would(
    tmp_path: Path,
    shape: dict[str, object],
    script: str,
    limit: int,
    configured: int,
    trainers: str,
    results: str,
    raised: int | None,
    left: int,
) -> None:
    """A corrected pattern publishes finished results for free. Only a trainer fix needs the extra trials named in the advice."""
    trainer, calls = _scripted_trainer(tmp_path, script)
    corrected = _shaped(tmp_path, trainer, configured, limit=limit, **shape)
    mistyped = corrected.model_copy(update={"metric": _MISTYPED_X})

    with pytest.raises(NoFeasibleTrialError) as live:
        run_experiment(mistyped)
    with pytest.raises((PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError)) as refused:
        run_experiment(mistyped)

    closing = (
        f" {trainers} finished; corrected metric, constraint or gate settings read {results} "
        "again without retraining."
    )
    if raised is not None:
        closing += f" phases[p].n_trials={raised} runs the rest."
    else:
        if left:
            closing += (
                " If you can skip the failed values, phases[p].max_consecutive_failures above 2 "
                "runs the rest."
            )
        closing += (
            f" If you fixed the trainer's output, phases[p].n_trials={len(script) + configured} "
            f"runs the {plural(configured, 'missing result')}."
        )
    for error in (live.value, refused.value):
        assert str(error).endswith(closing), error
    assert len(calls.read_text().splitlines()) == len(script)

    followed = _shaped(tmp_path, trainer, raised or configured, limit=limit, **shape)
    assert run_experiment(followed)["p"].metric == 0.5
    assert len(calls.read_text().splitlines()) == len(script) + left


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "script", "limit"),
    [
        ({"high": 6}, "NN", 2),
        ({"sampler": "tpe", "high": None}, "NN", 2),
        ({"sampler": "tpe", "high": None}, "FF", 2),
        ({"sampler": "random", "repeats": 3, "high": 9}, "F", 1),
    ],
    ids=["diverged-grid", "diverged-endless", "crashed-endless", "crashed-member"],
)
def test_a_streak_that_left_trials_names_the_limit_that_runs_them(
    tmp_path: Path, shape: dict[str, object], script: str, limit: int
) -> None:
    """A higher failure limit spends only the remaining budget. A separate target covers missing results after a trainer fix."""
    trainer, calls = _scripted_trainer(tmp_path, script)
    step = f"phases[p].max_consecutive_failures above {limit} runs the rest."
    if "N" in script:
        step = f"without retraining. If you can skip the failed values, {step}"
        target = 8 if shape["high"] is None else 11
        step += f" If you fixed the trainer's output, phases[p].n_trials={target} runs the 6 missing results."
    elif shape["high"] is None:
        step = (
            "phases[p].max_consecutive_failures=3 runs the 4 remaining trials. "
            "For full coverage instead, phases[p].n_trials=8 runs the 6 missing results."
        )
    for error in (NoFeasibleTrialError, PhaseAbortRefusedError):
        with pytest.raises(error, match=re.escape(step) + "$"):
            run_experiment(_shaped(tmp_path, trainer, 6, limit=limit, **shape))

    above = _shaped(tmp_path, trainer, 6, limit=limit + 1, **shape)
    run_experiment(above)

    assert count_launches(calls) == 6
    assert not any(RERUN_OF_ATTR in trial.user_attrs for trial in phase_trials(above))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("steps", "limit", "failures"),
    [
        pytest.param([(6, 9, 6), (9, 12, 6)], 3, 6, id="replace-crashes"),
        pytest.param([(2, 4, 2), (8, 15, 8)], 5, 7, id="request-more-results"),
    ],
)
def test_repeated_crashes_respect_the_continuous_result_target(
    tmp_path: Path, steps: list[tuple[int, int, int]], limit: int, failures: int
) -> None:
    """A recovery raise replaces failed attempts. A larger raise requests more measured results."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=failures)
    shaped = partial(_shaped, tmp_path, trainer, sampler="random", high=None, limit=limit)
    for target, named, goal in steps:
        with pytest.raises(
            NoFeasibleTrialError, match=rf"n_trials={named} runs the {goal} missing results\.$"
        ):
            run_experiment(shaped(target))

    _, target, goal = steps[-1]
    recovered = shaped(target)
    run_experiment(recovered)
    assert count_launches(calls) == target
    assert sum(row.state.name == "COMPLETE" for row in phase_trials(recovered)) == goal


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sampler", "configured", "cells", "repeats"),
    [("tpe", 15, 14, 0), ("random", 15, 14, 0), ("random", 10, 2, 5)],
    ids=["tpe", "random", "five-repeats"],
)
def test_an_all_crash_streak_names_the_cheapest_way_to_finish_its_target(
    tmp_path: Path,
    sampler: Literal["tpe", "random"],
    configured: int,
    cells: int,
    repeats: int,
) -> None:
    """A repaired trainer can finish the original target without paying for every failed draw."""
    trainer, calls = _scripted_trainer(tmp_path, "FFFFF")
    shaped = partial(
        _shaped, tmp_path, trainer, configured, sampler=sampler, high=cells, repeats=repeats
    )
    for error in (NoFeasibleTrialError, PhaseAbortRefusedError):
        with pytest.raises(error) as stopped:
            run_experiment(shaped(limit=5))
        assert (
            "After fixing the trainer, phases[p].max_consecutive_failures=6 "
            f"runs the {configured - 5} remaining trials." in str(stopped.value)
        )
        requested = cells * (repeats or 1)
        assert (
            f"For full coverage instead, phases[p].n_trials={requested + 5} runs the {requested} missing results."
            in str(stopped.value)
        )
    assert count_launches(calls) == 5

    assert run_experiment(shaped(limit=6))["p"].metric == 0.5

    assert count_launches(calls) == configured


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "judged"), [("II", "them"), ("FI", "the 1 outside it")], ids=["all", "and-a-crash"]
)
def test_results_outside_the_bounds_of_a_random_search_are_offered_a_corrected_bound(
    tmp_path: Path, script: str, judged: str
) -> None:
    """A raised ``n_trials`` would launch another draw, and the text also names the bound, which publishes one of the measured trials without training, whether or not another trial crashed."""
    trainer, calls = _scripted_trainer(tmp_path, script)
    with pytest.raises(NoFeasibleTrialError, match=f"corrected bound judges {judged} .*n_trials"):
        run_experiment(_shaped(tmp_path, trainer, 2, limit=9, sampler="tpe", high=9))

    run_experiment(
        _shaped(
            tmp_path, trainer, 2, limit=9, sampler="tpe", high=9, metric=bounded_metric(max=1000.0)
        )
    )

    assert count_launches(calls) == 2


@pytest.mark.integration
def test_repeat_groups_the_bounds_leave_incomplete_name_the_bound(tmp_path: Path) -> None:
    """With every member measured and one of each group outside the bounds, a raised ``n_trials`` launches nothing, so the live text and the next run's refusal say that a corrected bound judges the trials again, and it then publishes without training."""
    trainer, calls = _scripted_trainer(tmp_path, "IOOI")

    shaped = partial(_shaped, tmp_path, trainer, 4, limit=9, repeats=2)

    for _ in range(2):
        with pytest.raises(NoFeasibleTrialError) as refused:
            run_experiment(shaped())
        assert str(refused.value) == (
            "Phase 'p' has no winner: no repeat group is complete; each needs all 2 trials inside "
            "the bounds. A corrected bound judges them again without retraining."
        )
    run_experiment(shaped(metric=bounded_metric(max=1000.0)))
    assert count_launches(calls) == 4


@pytest.mark.integration
@pytest.mark.parametrize("limit", [2, 9], ids=["streak", "target-met"])
def test_a_fully_measured_grid_names_no_target_and_a_corrected_bound_settles_it(
    tmp_path: Path, limit: int
) -> None:
    """No raised target runs a cell of a grid measured in full, so the text says what a corrected bound does, and that bound publishes without a launch. A cell added to the grid is still trained."""
    trainer, calls = _scripted_trainer(tmp_path, "II")

    attempt = partial(_shaped, tmp_path, trainer, limit=limit)

    with pytest.raises(PhaseTrialsInfeasibleError) as live:
        run_experiment(attempt(2))
    for target in (2, 3, 9):
        with pytest.raises((PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError)) as refused:
            run_experiment(attempt(target))
        for error in (live.value, refused.value):
            assert str(error).endswith("corrected bound judges them again without retraining.")
            assert "n_trials" not in str(error)
    assert count_launches(calls) == 2

    assert run_experiment(attempt(2, metric=bounded_metric(max=1000.0)))["p"].metric == 100.0
    assert count_launches(calls) == 2
    assert run_experiment(attempt(3, high=3))["p"].metric == 0.5
    assert count_launches(calls) == 3


@pytest.mark.integration
def test_grid_retry_queue_recovers_after_target_was_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An accepted raised target remains retryable if enqueueing never happened."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=2)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_grid(tmp_path, trainer, 2))
    raised = _grid(tmp_path, trainer, 3)

    def fail_before_enqueue(*args: object) -> None:
        raise RuntimeError("stopped before enqueue")

    with monkeypatch.context() as patch:
        patch.setattr(phase_ops, "_record_reruns", fail_before_enqueue)
        with pytest.raises(RuntimeError, match="stopped before enqueue"):
            run_experiment(raised)
    assert len(phase_trials(raised)) == 2
    assert run_experiment(raised)["p"].metric == 1.0
    assert count_launches(calls) == 3


@pytest.mark.integration
def test_grid_seed_audit_retries_only_its_failed_repeat(tmp_path: Path) -> None:
    """A grid with no search keys can recover one failed repeat member."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    def attempt(target: int) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=target,
            sampler=Sampler(type="grid", seed=0),
            fixed_overrides={"x": 1},
            repeats=Repeats(key="seed", values=[1, 2]),
        )
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(attempt(2))
    recovered = attempt(3)
    assert run_experiment(recovered)["p"].metric == 1.0
    trials = phase_trials(recovered)
    assert trials[2].params == trials[0].params
    assert count_launches(calls) == 3


def _seeded_random(
    tmp_path: Path, trainer: Path, target: int, *, repeat_count: int = 3
) -> Experiment:
    """Build a persistent seeded random phase.

    :param Path tmp_path: Directory for the study and artifacts.
    :param Path trainer: Trainer the phase launches.
    :param int target: Configured number of trials.
    :param int repeat_count: Number of members in each repeat group.
    :return Experiment: Experiment with one seeded random phase.
    """
    phase = Phase(
        name="p",
        n_trials=target,
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=9)},
        repeats=Repeats(key="seed", values=list(range(1, repeat_count + 1))),
    )
    return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])


@pytest.mark.integration
def test_seeded_random_retries_a_failed_repeat_member_in_its_group(tmp_path: Path) -> None:
    """A seeded random target one above its whole group retries the failed member in its slot and draws nothing new."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)
    with pytest.raises(NoFeasibleTrialError, match=r"phases\[p\]\.n_trials is at least 4\.$"):
        run_experiment(_seeded_random(tmp_path, trainer, 3))

    raised = _seeded_random(tmp_path, trainer, 4)
    winner = run_experiment(raised)["p"]

    trials = phase_trials(raised)
    assert len(trials) == 4
    assert trials[3].user_attrs[RERUN_OF_ATTR] == 0
    assert trials[3].params == trials[0].params
    assert winner.repeats is not None
    assert sorted(member["trial_number"] for member in winner.repeats["members"]) == [1, 2, 3]
    assert count_launches(calls) == 4


@pytest.mark.parametrize(
    "retry", ["WAITING", "RUNNING", "INTERRUPTED", "UNSCORED", "COMPLETE", "FAIL"]
)
def test_a_member_retry_holds_its_slot_from_the_moment_it_exists(retry: str) -> None:
    """The target counts a retry as spent while it is queued, running or owed a rerun, as once it finished, so status and a captured snapshot never show a target its settlement takes back. An unscored retry is the rerun of an interrupted trial that left nothing to score, which is owed another."""
    phase = Phase(
        name="p",
        n_trials=4,
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=9)},
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    study = optuna.create_study()
    launched = {TRIAL_TARGET_ATTR: 3}
    for first, value in (("COMPLETE", 1.0), ("FAIL", None)):
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState[first], value=value, user_attrs=launched
            )
        )
    state = "FAIL" if retry in ("INTERRUPTED", "UNSCORED") else retry
    marks: dict[str, object] = {}
    if retry == "INTERRUPTED":
        marks = {TRIAL_OUTCOME_ATTR: trial_outcome(1, "interrupted")}
    elif retry == "UNSCORED":
        marks = {LEFT_NOTHING_TO_SCORE_ATTR: True}
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState[state],
            value=1.0 if retry == "COMPLETE" else None,
            user_attrs={
                RERUN_OF_ATTR: 1,
                **launched,
                **marks,
            },
        )
    )
    # The raise since a failed retry owes its member one more, which the target's remainder pays for.
    assert DrawHistory(study.get_trials()).target(phase) == (4 if retry == "FAIL" else 3)


def _lowered_target_status(
    config: Path,
    lowered: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> str:
    """Capture the trial table under a lower target than the saved config."""
    capsys.readouterr()
    argv = ["status", str(config), "--trials", "--set", f"phases[p].n_trials={lowered}"]
    invoke_cli_boundary(argv, monkeypatch)
    return capsys.readouterr().out


@pytest.mark.integration
def test_status_under_a_lowered_target_counts_the_trials_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under an n_trials below the retries a seeded random study spent, ``status`` counts every trial and refuses nothing, and the run keeps the winner without a launch."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=3)

    def experiment(target: int) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=target,
            max_consecutive_failures=10,
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=1, high=9)},
            repeats=Repeats(key="seed", values=[1, 2]),
        )
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    # Each raise by one retries one failed member: three fail, then both members measure.
    for target in (2, 3, 4):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment(target))
    assert run_experiment(experiment(5))["p"].metric == 1.0
    assert count_launches(calls) == 5
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment(5))

    status = _lowered_target_status(config, 2, monkeypatch, capsys)
    heading, below = status.split("\np: ")[1].splitlines()[:2]
    assert heading == "5 trials (n_trials=2), objective (lower is better)"
    assert below.split()[0] == "trial"

    assert run_experiment(experiment(2))["p"].metric == 1.0
    assert count_launches(calls) == 5


@pytest.mark.integration
@pytest.mark.parametrize(("repeat_count", "lowered"), [(2, 2), (3, 6)])
def test_status_under_a_lowered_target_with_two_measured_groups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repeat_count: int,
    lowered: int,
) -> None:
    """Status shows the configured target when two measured groups and one retry exceed it."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)
    finished = 2 * repeat_count + 1
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_seeded_random(tmp_path, trainer, repeat_count, repeat_count=repeat_count))
    experiment = _seeded_random(tmp_path, trainer, finished, repeat_count=repeat_count)
    assert run_experiment(experiment)["p"].metric == 1.0
    assert len(calls.read_text().splitlines()) == finished
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)

    status = _lowered_target_status(config, lowered, monkeypatch, capsys)
    assert f"\np: {finished} trials (n_trials={lowered}), objective" in status


@pytest.mark.integration
def test_an_interrupted_member_retry_keeps_its_slot_when_the_target_rises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry interrupted before it finished still spends its slot of ``n_trials``: a target one above it reruns that retry and starts no member of a group it cannot fill."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_seeded_random(tmp_path, trainer, 2, repeat_count=2))
    # A Ctrl-C lands as the retry launches, so it is recorded interrupted and owes a rerun.
    shutdowns = iter([signal.SIGINT])
    with monkeypatch.context() as patch:
        patch.setattr(phase_ops, "servicing_shutdown_signal", lambda: next(shutdowns, None))
        with pytest.raises(PhaseSweepError, match="interrupted trial left to rerun"):
            run_experiment(_seeded_random(tmp_path, trainer, 3, repeat_count=2))
    assert count_launches(calls) == 2

    raised = _seeded_random(tmp_path, trainer, 4, repeat_count=2)
    winner = run_experiment(raised)["p"]

    trials = phase_trials(raised)
    assert [_trial_run_state(trial) for trial in trials] == [
        "FAIL",
        "COMPLETE",
        "INTERRUPTED",
        "COMPLETE",
    ]
    assert trials[3].user_attrs[RERUN_OF_ATTR] == 2
    assert winner.repeats is not None
    assert sorted(member["trial_number"] for member in winner.repeats["members"]) == [1, 3]
    assert count_launches(calls) == 3


@pytest.mark.integration
@pytest.mark.parametrize("failures", [0, 1], ids=["unused-retry", "used-retry"])
def test_seeded_random_preview_distinguishes_extra_member_retries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, failures: int
) -> None:
    """The preview reports the possible retry before launch and the effective target on replay."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=failures)
    experiment = _seeded_random(tmp_path, trainer, 4)
    caplog.set_level(logging.INFO)
    run_experiment(experiment, dry_run=True)
    assert "p  would launch 3 trials" in plan_lines(caplog)
    assert "p  budget allows up to 1 additional rerun if trials fail" in plan_lines(caplog)
    assert plan_total(caplog) == "would launch 3 trials across 1 phase"
    assert not calls.exists()

    caplog.clear()
    winner = run_experiment(experiment)["p"]
    caplog.clear()
    run_experiment(experiment, dry_run=True)

    effective = 3 + failures
    assert f"p  nothing to run, {effective} trials already finished" in plan_lines(caplog)
    assert plan_total(caplog) == "would launch 0 trials"
    assert len(phase_trials(experiment)) == effective
    assert len(calls.read_text().splitlines()) == effective
    assert winner.repeats is not None
    assert len(list(_experiment_dir(experiment).rglob(GENERATION_SUMMARY_FILENAME))) == 1


def test_fixed_seeded_random_preview_bounds_retries_by_the_failure_limit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A large budget for one repeat group cannot spend retries past its failure limit."""
    phase = Phase(
        name="p",
        n_trials=20,
        gpu_policy="none",
        max_consecutive_failures=2,
        sampler=Sampler(type="random", seed=0),
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    experiment = make_experiment(persistent=tmp_path, phases=[phase])
    caplog.set_level(logging.INFO)

    run_experiment(experiment, dry_run=True)

    assert "p  would launch 2 trials" in plan_lines(caplog)
    retry = "up to 2 additional reruns if trials fail"
    assert f"p  budget allows {retry}" in plan_lines(caplog)
    assert plan_total(caplog) == "would launch 2 trials across 1 phase"


@pytest.mark.integration
def test_seeded_random_remainder_does_not_retire_an_abort_it_cannot_follow(tmp_path: Path) -> None:
    """A raise below a whole group, with no failed member to retry, leaves an infeasible-streak abort standing with its own text."""
    trainer = write_trainer(tmp_path / "trainer.py", 'print("x=100.0")')

    experiment = partial(
        _shaped,
        tmp_path,
        trainer,
        limit=6,
        sampler="random",
        high=9,
        repeats=3,
        metric=bounded_metric(max=10.0),
    )

    with pytest.raises(PhaseTrialsInfeasibleError):
        run_experiment(experiment(6))
    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(experiment(7))

    assert str(refused.value).endswith(_ALL_OUTSIDE)


def _scripted_trainer(
    tmp_path: Path, script: str, *, keeps_file_from: int = 0
) -> tuple[Path, Path]:
    """Write a trainer whose nth call fails for ``F``, prints ``nan``, which no pattern here reads, for ``N``, measures infeasible for ``I`` and feasible past the script or for any other letter. Calls from ``keeps_file_from`` on leave a ``model.bin``."""
    return write_call_indexed_trainer(
        tmp_path,
        f"""
        import os
        step = {script!r}[seen] if seen < {len(script)} else "."
        if step == "F":
            raise SystemExit(1)
        if seen >= {keeps_file_from}:
            Path(os.environ["PHASESWEEP_TRIAL_DIR"], "model.bin").touch()
        print("x=" + {{"I": "100.0", "N": "nan"}}.get(step, "0.5"))
        """,
    )


def _shaped(
    tmp_path: Path,
    trainer: Path,
    target: int,
    *,
    limit: int,
    sampler: Literal["random", "grid", "tpe"] = "grid",
    high: int | None = 2,
    space: dict[str, SearchParam] | bool = True,
    repeats: int = 0,
    allow_partial_grid: bool = False,
    metric: Metric = _DEFAULT_X,
    gates: tuple[RequiredFileGate, ...] = (),
    trainer_config: JsonObject | None = None,
) -> Experiment:
    """Build a persistent phase with an explicit search space, or with the range from 1 to ``high`` when ``space`` is true.

    :param Path tmp_path: Directory for the study and artifacts.
    :param Path trainer: Trainer the phase launches.
    :param int target: Configured number of trials.
    :param int limit: Consecutive failure limit.
    :param str sampler: Seeded sampler type.
    :param int | None high: Inclusive integer upper bound, or None for an endless float range.
    :param dict[str, SearchParam] | bool space: Explicit space, True for the default range, or False for one fixed configuration.
    :param int repeats: Number of members per group, or zero for no repeats.
    :param bool allow_partial_grid: Whether the grid may stop before drawing every cell.
    :param Metric metric: How to read and bound the trainer's result.
    :param tuple[RequiredFileGate, ...] gates: Files each trial must produce.
    :param JsonObject | None trainer_config: Fixed inputs supplied to the trainer.
    :return Experiment: Experiment with one shaped phase.
    """
    if space is True:
        space = {
            "x": FloatParam(type="float", low=1.0, high=2.0)
            if high is None
            else IntParam(type="int", low=1, high=high)
        }
    phase = Phase(
        name="p",
        n_trials=target,
        max_consecutive_failures=limit,
        sampler=Sampler(type=sampler, seed=0),
        search_space={} if space is False else space,
        fixed_overrides={"x": 1} if space is False else {},
        gates=[*gates],
        repeats=Repeats(key="seed", values=list(range(1, repeats + 1))) if repeats else None,
        allow_partial_grid=allow_partial_grid,
    )
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[phase],
        metric=metric,
        trainer_config=trainer_config,
    )


@pytest.mark.integration
def test_a_lowered_target_still_names_the_trials_a_raise_launches(tmp_path: Path) -> None:
    """A raise has to pass the target the abort stopped at, so after a lowered ``n_trials`` it also draws values that one no longer asked for, and the text counts them."""
    trainer, calls = _scripted_trainer(tmp_path, "IIF")

    shaped = partial(_shaped, tmp_path, trainer, limit=3, sampler="random", high=6)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(shaped(5))
    with pytest.raises(PhaseAbortRefusedError, match=r"n_trials=6 runs the 3 missing results\.$"):
        run_experiment(shaped(4))

    run_experiment(shaped(6))
    assert count_launches(calls) == 6


@pytest.mark.integration
def test_raised_failure_limit_runs_the_members_a_streak_left_unrun(tmp_path: Path) -> None:
    """A streak outside the bounds that trips with trials still left stops at that count, and a higher limit runs exactly those trials."""
    trainer, calls = _scripted_trainer(tmp_path, "III")

    attempt = partial(_shaped, tmp_path, trainer, 6, sampler="random", high=9, repeats=3)

    with pytest.raises(PhaseTrialsInfeasibleError) as aborted:
        run_experiment(attempt(limit=3))
    assert str(aborted.value) == (
        "Phase 'p' stopped after 3 of 6 trials: 3 consecutive trials failed or were outside the "
        f"bounds (max_consecutive_failures=3). {_ALL_OUTSIDE}"
    )
    assert count_launches(calls) == 3

    assert run_experiment(attempt(limit=4))["p"].metric == 0.5
    assert count_launches(calls) == 6


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "grid"])
def test_a_measured_repeat_group_of_one_configuration_names_no_target(
    tmp_path: Path, sampler: Literal["random", "grid"]
) -> None:
    """A repeat group over an empty search space, measured in full outside the bounds, is never trained again: no raised target runs anything, and a corrected bound judges it without a launch."""
    trainer, calls = _scripted_trainer(tmp_path, "III")

    attempt = partial(_shaped, tmp_path, trainer, limit=3, sampler=sampler, space=False, repeats=3)

    with pytest.raises(PhaseTrialsInfeasibleError) as aborted:
        run_experiment(attempt(3))
    assert str(aborted.value).endswith(_ALL_OUTSIDE)
    for target in (3, 6):
        with pytest.raises(PhaseAbortRefusedError) as refused:
            run_experiment(attempt(target))
        assert str(refused.value).endswith(_ALL_OUTSIDE)
    assert count_launches(calls) == 3

    assert run_experiment(attempt(3, metric=bounded_metric(max=1000.0)))["p"].metric == 100.0
    assert count_launches(calls) == 3


#: What closes the text of a phase stopped by a streak whose trials were all measured.
_ALL_OUTSIDE = (
    "All of them were outside the bounds; a corrected bound judges them again without retraining."
)


def _write_cell_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Write a trainer that logs its cell and measures out of bounds for x of 3 or more."""
    calls = tmp_path / "cells.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys
        from pathlib import Path

        x = next(int(arg.removeprefix("--x=")) for arg in sys.argv if arg.startswith("--x="))
        with Path({str(calls)!r}).open("a") as log:
            log.write(f"{{x}}\\n")
        print(f"loss={{5.0 if x >= 3 else 0.5}}")
        """,
    )
    return trainer, calls


def _untried_cells_config(tmp_path: Path, trainer: Path, *, limit: int) -> Path:
    """Write a four-cell grid whose first two cells measure infeasible, with auto storage."""
    return write_experiment(
        tmp_path / "exp.yaml",
        experiment="t",
        trial_command=f"python {trainer} {{overrides}}",
        override_format="argparse",
        metric={
            "extractor": {"type": "log_regex", "pattern": r"loss=(?P<value>[0-9.eE+-]+)"},
            "max": 1.0,
        },
        storage="auto",
        workdir=str(tmp_path / "runs"),
        provenance={"revision": "test"},
        phases=[
            {
                "name": "p",
                "n_trials": 4,
                "max_consecutive_failures": limit,
                "sampler": {"type": "grid", "seed": 0},
                "search_space": {"x": {"type": "int", "low": 1, "high": 4}},
            }
        ],
    )


@pytest.mark.integration
def test_raised_failure_limit_runs_only_the_cells_an_infeasible_streak_left_unrun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A limit above the recorded streak retires the abort, and the dry run predicts the same."""
    caplog.set_level(logging.INFO)
    trainer, calls = _write_cell_trainer(tmp_path)

    config = partial(_untried_cells_config, tmp_path, trainer)

    def ran() -> list[str]:
        return sorted(calls.read_text().splitlines())

    assert invoke_cli_boundary(["run", str(config(limit=2))], monkeypatch) != 0
    aborted = capsys.readouterr().err
    cause = (
        "after 2 of 4 trials: 2 consecutive trials failed or were outside the bounds "
        f"(max_consecutive_failures=2). {_ALL_OUTSIDE}"
    )
    assert f"Phase 'p' stopped {cause}" in aborted
    measured = ran()
    assert sorted(measured) == ["3", "4"]

    # A limit that is no higher than the recorded streak leaves the abort in place.
    for limit in (1, 2):
        for argv in (["run"], ["run", "--dry-run"]):
            assert invoke_cli_boundary([*argv, str(config(limit=limit))], monkeypatch) != 0
            refused = capsys.readouterr().err
            assert f"Phase 'p' stopped in an earlier run {cause}" in refused
    assert ran() == measured

    # The dry run predicts the recovery: it launches the two unrun cells, and writes nothing.
    caplog.clear()
    assert invoke_cli_boundary(["run", str(config(limit=3)), "--dry-run"], monkeypatch) == 0
    study = study_name(load_experiment(config(limit=3)))
    lines = plan_lines(caplog)
    assert "p  would launch 2 trials (2 already finished)" in lines
    assert f"p  study: {study}" in lines
    assert ran() == measured

    recovered = config(limit=3)
    assert invoke_cli_boundary(["run", str(recovered)], monkeypatch) == 0
    assert list((tmp_path / "runs").rglob("winner.yaml"))
    # Each cell ran exactly once: the completed ones were not repeated.
    assert ran() == ["1", "2", "3", "4"]
    experiment = load_experiment(recovered)
    trials = phase_trials(experiment)
    assert [trial.state.name for trial in trials] == ["COMPLETE"] * 4
    assert sorted(trial.params["x"] for trial in trials[2:]) == [1, 2]
    study = phase_study(experiment)
    assert _load_phase_policy_state(study, experiment).abort is None

    # The recovery spent no further work, and a later lower limit never reinterprets its outcomes.
    for limit in (3, 2):
        assert invoke_cli_boundary(["run", str(config(limit=limit))], monkeypatch) == 0
    assert ran() == ["1", "2", "3", "4"]
    capsys.readouterr()
    assert invoke_cli_boundary(["show-winners", str(recovered)], monkeypatch) == 0
    assert "=== p ===" in capsys.readouterr().out


def _survivorship_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the selection warnings that carry a flagged survivorship check."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "phasesweep.engine.selection" and "survivorship:" in record.message
    ]


@pytest.mark.integration
@pytest.mark.parametrize(("failed", "cells", "target"), [(5, 8, 13), (2, 6, 11)])
def test_a_trainer_fix_recovers_the_winning_cell_after_unusable_outputs(
    tmp_path: Path, failed: int, cells: int, target: int
) -> None:
    """The target for a repaired trainer covers both the untried cells and the unreadable ones."""
    best = tmp_path / "best"
    trainer, calls = write_launching_trainer(
        tmp_path,
        f"""
        best = Path({str(best)!r})
        if launch == 1:
            best.write_text(str(args.x))
        if launch <= {failed}:
            print("no loss")
        else:
            print("x=0.1" if args.x == int(best.read_text()) else "x=0.9")
        """,
        arguments=('"--out", required=True', '"--x", type=int, required=True'),
    )
    shaped = partial(_shaped, tmp_path, trainer, high=cells, limit=failed)
    with pytest.raises(NoFeasibleTrialError) as stopped:
        run_experiment(shaped(cells))
    assert count_launches(calls) == failed
    assert (
        f"If you fixed the trainer's output, phases[p].n_trials={target} runs the {cells} missing results."
        in str(stopped.value)
    )
    fixed = shaped(target)
    winner = run_experiment(fixed)["p"]
    assert count_launches(calls) == failed + cells
    assert winner.params == {"x": int(best.read_text())}
    assert winner.metric == 0.1
    assert run_experiment(fixed)["p"].attempt_id == winner.attempt_id
    assert count_launches(calls) == failed + cells


@pytest.mark.integration
@pytest.mark.parametrize("high", [None, 10], ids=["continuous", "partial"])
def test_survivorship_does_not_offer_a_raise_that_draws_another_value(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, high: int | None
) -> None:
    """A failed draw is reported even when the next raise will sample a different value."""
    trainer, calls = _scripted_trainer(tmp_path, "F")
    shaped = partial(_shaped, tmp_path, trainer, sampler="random", high=high, limit=5)
    run_experiment(shaped(6))
    (warning,) = _survivorship_warnings(caplog)
    assert "1 of 6 configurations has no result" in warning
    assert "n_trials" not in warning
    run_experiment(shaped(7))
    trials = phase_trials(shaped(7))
    assert count_launches(calls) == 7
    assert len({trial.params["x"] for trial in trials}) == 7


@pytest.mark.integration
def test_winner_from_a_partly_failed_grid_names_the_cell_that_never_succeeded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A raised target that retries one of two failed cells publishes, and the log names the other."""
    trainer, _calls = write_flaky_trainer(tmp_path, failures=2)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_grid(tmp_path, trainer, 2))
    raised = _grid(tmp_path, trainer, 3)

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        assert run_experiment(raised)["p"].metric == 1.0
    trials = phase_trials(raised)
    assert [trial.state.name for trial in trials] == ["FAIL", "FAIL", "COMPLETE"]
    (warning,) = _survivorship_warnings(caplog)
    assert (
        f"survivorship: 1 of 2 configurations has no result (trial 1 x={trials[1].params['x']} "
        "failed)"
    ) in warning

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        assert run_experiment(raised)["p"].metric == 1.0
    # A replay selects the same winner and logs the same warning as the run that published it.
    assert _survivorship_warnings(caplog) == [warning]


@pytest.mark.integration
def test_a_raised_grid_target_draws_every_unvisited_cell_before_a_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A grid stopped partway draws its last cell, then retries, though one parallel batch fits both."""
    trainer, _calls = write_flaky_trainer(tmp_path, failures=2)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_grid(tmp_path, trainer, 3, cells=3))
    raised = _grid(tmp_path, trainer, 4, cells=3, n_jobs=2)

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        assert run_experiment(raised)["p"].metric == 1.0
    trials = phase_trials(raised)
    assert [trial.state.name for trial in trials] == ["FAIL", "FAIL", "COMPLETE", "COMPLETE"]
    assert RERUN_OF_ATTR not in trials[2].user_attrs
    assert trials[3].user_attrs[RERUN_OF_ATTR] == 0
    (warning,) = _survivorship_warnings(caplog)
    assert (
        f"survivorship: 1 of 3 configurations has no result (trial 1 x={trials[1].params['x']} "
        "failed)"
    ) in warning

    # The next raise retries the cell still without a result, and nothing flags afterwards.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        assert run_experiment(_grid(tmp_path, trainer, 5, cells=3))["p"].metric == 1.0
    assert {trial.params["x"] for trial in phase_trials(raised)} == {1, 2, 3}
    assert _survivorship_warnings(caplog) == []


@pytest.mark.integration
def test_repeat_grid_winner_names_the_group_its_failed_member_left_without_a_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A repeat group that lost a member cannot rank; the warning names the member's params."""
    trainer, _calls = write_flaky_trainer(tmp_path, failures=1)
    phase = Phase(
        name="p",
        n_trials=4,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=2)},
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.selection"):
        assert run_experiment(experiment)["p"].metric == 1.0
    (failed,) = (trial for trial in phase_trials(experiment) if trial.state.name == "FAIL")
    (warning,) = _survivorship_warnings(caplog)
    assert (
        f"survivorship: 1 of 2 configurations has no result (trial {failed.number} "
        f"x={failed.params['x']} seed={failed.params['seed']} failed)"
    ) in warning
