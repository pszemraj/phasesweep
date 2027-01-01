"""Reruns of a phase an earlier run aborted: what refuses, and which edit continues it."""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine import phase as phase_module
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
)
from phasesweep.engine.paths import _last_successful_generation_path
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.models import LogRegexExtractor
from tests.conftest import (
    count_launches,
    held_run,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)


def _experiment(
    tmp_path: Path, *, n_trials: int = 5, max_consecutive_failures: int = 2
) -> Experiment:
    """Build a persistent phase whose trainer logs each launch and scores the first, and every later one once ``healthy`` exists."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, sys
        from pathlib import Path
        root = Path({str(tmp_path)!r})
        with (root / "launches").open("a") as log:
            log.write("run\\n")
        if os.environ["PHASESWEEP_TRIAL_ID"] != "0" and not (root / "healthy").exists():
            sys.exit(1)
        print("x=0.5")
        """,
    )
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=n_trials,
        max_consecutive_failures=max_consecutive_failures,
        gpu_policy="none",
        sampler={"type": "random", "seed": 7},
    )


@pytest.mark.integration
def test_topup_after_abort_runs_new_work_and_clears_durable_abort(tmp_path: Path) -> None:
    """An aborted phase stays refused on an unchanged or lowered target, launching and publishing nothing, until a run at the target the refusal names adds every result it lacks."""
    launches = tmp_path / "launches"
    with pytest.raises(NoFeasibleTrialError, match="stopped after 3 of 5 trials"):
        run_experiment(_experiment(tmp_path))
    (tmp_path / "healthy").touch()

    with pytest.raises(PhaseAbortRefusedError, match=r"n_trials=7 runs the 4 missing results\.$"):
        run_experiment(_experiment(tmp_path))
    with pytest.raises(PhaseAbortRefusedError, match=r"n_trials=6 runs the 3 missing results\.$"):
        run_experiment(_experiment(tmp_path, n_trials=4))
    assert count_launches(launches) == 3
    assert not _last_successful_generation_path(_experiment(tmp_path)).exists()

    for _run in ("tops up", "replays"):
        assert run_experiment(_experiment(tmp_path, n_trials=7))["p"].metric == 0.5
        assert count_launches(launches) == 7


@pytest.mark.integration
def test_raised_failure_limit_retires_a_streak_abort_while_trials_remain(tmp_path: Path) -> None:
    """A ``max_consecutive_failures`` above the recorded streak continues the phase within its target; one at or below it, or a preview, changes nothing."""
    launches = tmp_path / "launches"
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_experiment(tmp_path))
    (tmp_path / "healthy").touch()

    for dry_run in (True, False):
        with pytest.raises(PhaseAbortRefusedError):
            run_experiment(_experiment(tmp_path, max_consecutive_failures=1), dry_run=dry_run)
    raised = _experiment(tmp_path, max_consecutive_failures=3)
    run_experiment(raised, dry_run=True)
    assert count_launches(launches) == 3

    run_experiment(raised)
    assert [trial.state.name for trial in phase_trials(raised)] == [
        "COMPLETE",
        "FAIL",
        "FAIL",
        "COMPLETE",
        "COMPLETE",
    ]


@pytest.mark.integration
@pytest.mark.parametrize("continued", [False, True], ids=["stopped", "stopped-again"])
def test_a_raised_failure_limit_continues_toward_a_lowered_target(
    tmp_path: Path, continued: bool
) -> None:
    """A stop holds no target, nor does going on past an earlier one: with a higher failure limit the phase runs what a lowered ``n_trials`` has left."""
    with pytest.raises(NoFeasibleTrialError, match="stopped after 3 of 9 trials"):
        run_experiment(_experiment(tmp_path, n_trials=9))
    finished = 3
    if continued:
        with pytest.raises(NoFeasibleTrialError, match="stopped after 6 of 9 trials"):
            run_experiment(_experiment(tmp_path, n_trials=9, max_consecutive_failures=3))
        finished = 6
    (tmp_path / "healthy").touch()

    run_experiment(_experiment(tmp_path, n_trials=finished + 1, max_consecutive_failures=9))

    assert count_launches(tmp_path / "launches") == finished + 1


@pytest.mark.integration
def test_raised_failure_limit_does_not_retire_a_fatal_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An abort for an engine error records no streak, so only a raised target continues the phase."""

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated objective defect")

    with monkeypatch.context() as patch:
        patch.setattr(phase_module, "prepare_trainer_input", explode)
        with pytest.raises(RuntimeError, match="simulated objective defect"):
            run_experiment(_experiment(tmp_path))
    (tmp_path / "healthy").touch()

    for dry_run in (True, False):
        with pytest.raises(
            PhaseAbortRefusedError, match=r"n_trials=6 runs the 5 missing results\.$"
        ):
            run_experiment(_experiment(tmp_path, max_consecutive_failures=5), dry_run=dry_run)
    assert count_launches(tmp_path / "launches") == 0

    assert run_experiment(_experiment(tmp_path, n_trials=6))["p"].metric == 0.5
    assert count_launches(tmp_path / "launches") == 5


#: What the scripted trainers print: the first pattern reads it under either name, the second only as ``x``.
_EITHER_NAME, _ONLY_X = (r"[xy]=(?P<value>.+)", r"x=(?P<value>.+)")


def _scripted_trainer(tmp_path: Path, script: str) -> tuple[Path, Path]:
    """Write a trainer whose nth launch crashes for ``F``, prints its score as ``y`` for ``Y``, nothing for ``N``, hangs for ``H`` and prints ``x`` for any other letter and past the script, for ``W`` once a stop is recorded."""
    return write_launching_trainer(
        tmp_path,
        f"""
        step = {script!r}[launch - 1] if launch <= {len(script)} else "."
        if step == "F":
            raise SystemExit(1)
        if step == "H":
            Path({str(tmp_path / "started")!r}).touch()
            time.sleep(60)
        while step == "W" and '"max_consecutive_failures"' not in Path({str(tmp_path / "studies.journal")!r}).read_text():
            time.sleep(0.05)
        if step != "N":
            print(("y" if step == "Y" else "x") + "=0.5")
        """,
    )


def _search(
    tmp_path: Path,
    trainer: Path,
    n_trials: int,
    pattern: str,
    *,
    values: int = 8,
    limit: int = 2,
    n_jobs: int = 1,
    high: float | None = None,
) -> Experiment:
    """Build a grid that may stay partial and reads its trainer's output with ``pattern``."""
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(extractor=LogRegexExtractor(type="log_regex", pattern=pattern), max=high),
        n_trials=n_trials,
        n_jobs=n_jobs,
        allow_no_gpu_isolation=n_jobs > 1,
        max_consecutive_failures=limit,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=values)},
        allow_partial_grid=True,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "values", "targets", "n_jobs"),
    [("XWFF", 8, (1, 8), 2), ("FFFF", 3, (4, 5), 1)],
    ids=["beside-a-later-score", "after-an-earlier-stop"],
)
def test_undoing_a_metric_edit_keeps_the_stop_that_came_under_it(
    tmp_path: Path, script: str, values: int, targets: tuple[int, int], n_jobs: int
) -> None:
    """A search goes on under another pattern that reads the same results, and two crashes stop it, also while a parallel trainer goes on and scores. Going back to the first pattern launches nothing."""
    trainer, launches = _scripted_trainer(tmp_path, script)
    first, later = targets
    for n_trials, pattern, workers in ((first, _EITHER_NAME, 1), (later, _ONLY_X, n_jobs)):
        edited = _search(tmp_path, trainer, n_trials, pattern, values=values, n_jobs=workers)
        if n_trials == 1:
            run_experiment(edited)
        else:
            with pytest.raises(NoFeasibleTrialError, match="2 consecutive trials failed"):
                run_experiment(edited)
    assert count_launches(launches) == len(script)

    for _ in range(2):
        with pytest.raises(PhaseAbortRefusedError, match="2 consecutive trials failed"):
            run_experiment(_search(tmp_path, trainer, later, _EITHER_NAME, values=values))
    assert count_launches(launches) == len(script)


@pytest.mark.integration
def test_a_corrected_pattern_continues_past_a_rerun_that_left_nothing_to_score(
    tmp_path: Path,
) -> None:
    """The pattern misses one result, and an interrupted trial's rerun prints none, which stops the phase. The corrected pattern reads the first, so the rerun only left nothing to score, and the phase trains on."""
    trainer, launches = _scripted_trainer(tmp_path, "YHN")
    config = write_experiment_config(
        tmp_path / "experiment.yaml", _search(tmp_path, trainer, 8, _ONLY_X)
    )
    with held_run(tmp_path, config):
        pass
    with pytest.raises(PhaseSweepError, match="2 consecutive trials failed"):
        run_experiment(_search(tmp_path, trainer, 8, _ONLY_X))
    assert count_launches(launches) == 3

    corrected = _search(tmp_path, trainer, 8, _EITHER_NAME)
    assert run_experiment(corrected)["p"].metric == 0.5
    assert count_launches(launches) == 3 + 7
    run_experiment(corrected)
    assert count_launches(launches) == 3 + 7


@pytest.mark.integration
def test_a_raise_that_already_launched_trials_answers_no_later_stop(tmp_path: Path) -> None:
    """``n_trials`` goes from three to eight and the search trains on until Ctrl-C. A tighter bound then rules every result out, which stops the phase at the same ``n_trials``, and one more raise continues it."""
    trainer, launches = _scripted_trainer(tmp_path, "XFXXXH")

    search = partial(_search, tmp_path, trainer, pattern=_ONLY_X, limit=3)

    run_experiment(search(3))
    with held_run(tmp_path, write_experiment_config(tmp_path / "experiment.yaml", search(8))):
        pass
    with pytest.raises(PhaseAbortRefusedError, match="5 consecutive trials"):
        run_experiment(search(8, high=0.1))
    assert count_launches(launches) == 6

    with pytest.raises(PhaseSweepError, match="3 consecutive trials"):
        run_experiment(search(9, high=0.1))
    assert count_launches(launches) == 9


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "values", "streak"),
    [("FXXXXX", 7, 5), ("XXXXXF", 11, 6)],
    ids=["crash-first", "crash-last"],
)
def test_a_mistyped_metric_beside_added_values_names_what_continues_the_phase(
    tmp_path: Path, script: str, values: int, streak: int
) -> None:
    """Five of six trials scored and one crashed, first or last. Values are added and the pattern is mistyped in one edit. Nothing launches, also after a raise, and the text names the failure limit, which does continue the phase."""
    trainer, launches = _scripted_trainer(tmp_path, script)
    run_experiment(_search(tmp_path, trainer, 6, _EITHER_NAME, values=6, limit=5))
    mistyped = r"never=(?P<value>.+)"
    for n_trials in (values, values + 1):
        with pytest.raises(PhaseAbortRefusedError) as stopped:
            run_experiment(_search(tmp_path, trainer, n_trials, mistyped, values=values, limit=5))
        assert f"max_consecutive_failures above {streak} runs the rest" in str(stopped.value)
        if script.startswith("F"):
            assert (
                "If you fixed the trainer's output, phases[p].n_trials=13 runs the 7 missing results."
                in str(stopped.value)
            )
        else:
            assert "n_trials=" not in str(stopped.value)
    assert count_launches(launches) == 6

    with pytest.raises(PhaseSweepError):
        run_experiment(_search(tmp_path, trainer, values, mistyped, values=values, limit=20))
    assert count_launches(launches) == values
    corrected = _search(tmp_path, trainer, values, _EITHER_NAME, values=values, limit=5)
    assert run_experiment(corrected)["p"].metric == 0.5
    assert count_launches(launches) == values


@pytest.mark.integration
@pytest.mark.parametrize(("targets", "limits"), [((8, 9), (2, 2)), ((8, 8), (2, 3))])
def test_another_mistyped_pattern_launches_nothing_after_an_answered_stop(
    tmp_path: Path, targets: tuple[int, int], limits: tuple[int, int]
) -> None:
    """A stop on unread results is answered by a raise or a higher limit, and the phase stops again. A second pattern that reads none of them either finds the later stop standing, not only the answered one."""
    trainer, launches = _scripted_trainer(tmp_path, "")
    for n_trials, limit in zip(targets, limits, strict=True):
        with pytest.raises(PhaseTrialsFailedError):
            run_experiment(
                _search(tmp_path, trainer, n_trials, r"never=(?P<value>.+)", limit=limit)
            )
    before = count_launches(launches)

    with pytest.raises(PhaseAbortRefusedError):
        run_experiment(
            _search(tmp_path, trainer, targets[1], r"nor=(?P<value>.+)", limit=limits[1])
        )
    assert count_launches(launches) == before


@pytest.mark.integration
def test_the_target_named_at_a_lowered_n_trials_launches(tmp_path: Path) -> None:
    """One value scored and the other crashed, and its retry was interrupted. A lowered ``n_trials`` and a bound that refuses the score leave the phase without a winner at its target. The ``n_trials`` its text names passes the streak those trials form."""
    trainer, launches = _scripted_trainer(tmp_path, ".FH")
    run = partial(_search, tmp_path, trainer, pattern=_EITHER_NAME, values=2)
    with held_run(tmp_path, write_experiment_config(tmp_path / "held.yaml", run(3))):
        pass
    with pytest.raises(PhaseSweepError) as stopped:
        run_experiment(run(2, high=0.4))
    named = re.search(r"n_trials=(\d+) runs the 1 missing result", str(stopped.value))
    assert named is not None
    assert count_launches(launches) == 3

    with pytest.raises(PhaseSweepError):
        run_experiment(run(int(named[1]), high=0.4))
    assert count_launches(launches) == 4
