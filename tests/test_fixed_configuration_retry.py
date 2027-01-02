"""A fixed configuration is retried by raising ``n_trials`` until it has a result, which is final."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.engine.state import RERUN_OF_ATTR, TRIAL_DIR_ATTR, TRIAL_TARGET_ATTR
from tests.conftest import (
    bounded_metric,
    cli_refusal_text,
    count_launches,
    make_experiment,
    phase_trials,
    write_flaky_trainer,
)


def _fixed(tmp_path: Path, trainer: Path, n_trials: int) -> Experiment:
    """Build a persistent experiment of one fixed configuration, whose ``x`` may not exceed 1."""
    fixed = Phase(name="p", n_trials=n_trials, fixed_overrides={"x": 1})
    return make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[fixed], metric=bounded_metric(max=1.0)
    )


def test_a_failed_retry_before_directory_allocation_has_a_finite_recovery_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry that fails during setup still records the budget a later raise must pass."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_fixed(tmp_path, trainer, 1))

    def fail_setup(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("cannot allocate directory")

    with monkeypatch.context() as patch:
        patch.setattr("phasesweep.engine.phase._trial_dir_for_attempt", fail_setup)
        with pytest.raises(RuntimeError, match="cannot allocate directory"):
            run_experiment(_fixed(tmp_path, trainer, 2))
    assert phase_trials(_fixed(tmp_path, trainer, 2))[-1].user_attrs[TRIAL_TARGET_ATTR] == 2
    with pytest.raises(PhaseAbortRefusedError, match=r"n_trials=3 runs the 1 missing result"):
        run_experiment(_fixed(tmp_path, trainer, 2), dry_run=True)
    assert run_experiment(_fixed(tmp_path, trainer, 3))["p"].metric == 1.0
    assert count_launches(calls) == 2


def test_failed_fixed_configuration_is_retried_by_raising_n_trials(tmp_path: Path) -> None:
    """At its spent target a failed configuration launches nothing; a raise by any amount retries it once in its directory, and its result is final."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    for _run in ("fails", "replays the failure"):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(_fixed(tmp_path, trainer, 1))
        assert count_launches(calls) == 1

    for target in (6, 6, 7):
        assert run_experiment(_fixed(tmp_path, trainer, target))["p"].metric == 1.0
        assert count_launches(calls) == 2
    first, retry = phase_trials(_fixed(tmp_path, trainer, 7))
    assert retry.user_attrs[RERUN_OF_ATTR] == first.number
    assert retry.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]


def test_measured_infeasible_fixed_configuration_names_no_target(tmp_path: Path) -> None:
    """A measured fixed configuration outside the bounds never runs again, so its refusals name no ``n_trials`` and say what a corrected bound does."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=0, value=5.0)

    with pytest.raises(NoFeasibleTrialError) as infeasible:
        run_experiment(_fixed(tmp_path, trainer, 1))
    with pytest.raises(ReplayWithoutFeasibleTrialError) as refused:
        run_experiment(_fixed(tmp_path, trainer, 1))
    for error in (infeasible.value, refused.value):
        message = cli_refusal_text(error)
        assert "corrected bound judges it again without retraining" in message
        assert "n_trials" not in message

    with pytest.raises(ReplayWithoutFeasibleTrialError):
        run_experiment(_fixed(tmp_path, trainer, 3))
    assert count_launches(calls) == 1
