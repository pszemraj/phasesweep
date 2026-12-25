"""Reruns of a phase an earlier run aborted: what refuses, and which edit continues it."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine import phase as phase_module
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
)
from phasesweep.engine.paths import _last_successful_generation_path
from tests.conftest import count_launches, make_experiment, phase_trials, write_trainer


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
