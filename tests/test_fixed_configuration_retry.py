"""A fixed configuration is retried by raising ``n_trials`` until it has a result, which is final.

A fixed configuration draws nothing, so every attempt runs the same trial. ``n_trials`` counts
terminal attempts, failed ones included, so a failed one needs a higher target to run again.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.engine.state import RERUN_OF_ATTR, TRIAL_DIR_ATTR
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.mcp import failures as mcp_failures
from tests.conftest import (
    cli_refusal_text,
    make_experiment,
    phase_trials,
    write_flaky_trainer,
)
from tests.plan_helpers import plan_lines


def _call_count(calls: Path) -> int:
    """Return how many times the trainer ran."""
    return len(calls.read_text().splitlines()) if calls.exists() else 0


def _fixed(
    tmp_path: Path,
    trainer: Path,
    n_trials: int,
    *,
    max_consecutive_failures: int = 5,
    sampler: Sampler | None = None,
    metric: Metric | None = None,
) -> Experiment:
    """Build a persistent experiment of one fixed configuration, default tpe sampler unless given."""
    fixed = Phase(
        name="p",
        n_trials=n_trials,
        max_consecutive_failures=max_consecutive_failures,
        sampler=Sampler() if sampler is None else sampler,
        fixed_overrides={"x": 1},
    )
    return make_experiment(persistent=tmp_path, trainer=trainer, phases=[fixed], metric=metric)


def _states(exp: Experiment) -> list[str]:
    """Return the state name of every trial in the experiment's only phase."""
    return [trial.state.name for trial in phase_trials(exp)]


@pytest.mark.parametrize("raised", [2, 6])
@pytest.mark.parametrize(
    ("sampler", "max_failures", "repeat_error"),
    [
        pytest.param(None, 5, NoFeasibleTrialError, id="default_tpe"),
        pytest.param(None, 1, PhaseAbortRefusedError, id="default_tpe_abort_recorded"),
        pytest.param(Sampler(type="random", seed=0), 5, NoFeasibleTrialError, id="random"),
        pytest.param(Sampler(type="grid"), 5, NoFeasibleTrialError, id="grid"),
    ],
)
def test_failed_fixed_configuration_is_retried_by_raising_n_trials(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    sampler: Sampler | None,
    max_failures: int,
    repeat_error: type[Exception],
    raised: int,
) -> None:
    """A raise by any amount retries a failed attempt under any sampler, and a result is final."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    def attempt(n_trials: int) -> Experiment:
        return _fixed(
            tmp_path, trainer, n_trials, max_consecutive_failures=max_failures, sampler=sampler
        )

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(attempt(1))
    assert _call_count(calls) == 1

    # The failed attempt used the target up, so repeating it launches nothing: it replays the
    # failure, or the recorded abort refuses it.
    with pytest.raises(repeat_error):
        run_experiment(attempt(1))
    assert _call_count(calls) == 1

    caplog.set_level(logging.INFO)
    run_experiment(attempt(raised), dry_run=True)
    assert (
        plan_lines(caplog)[0] == "p  would launch 1 trial, 1 of them a rerun (1 already finished)"
    )
    winners = run_experiment(attempt(raised))
    assert _call_count(calls) == 2
    assert winners["p"].metric == 1.0
    assert _states(attempt(raised)) == ["FAIL", "COMPLETE"]
    first, retry = phase_trials(attempt(raised))
    assert retry.user_attrs[RERUN_OF_ATTR] == first.number
    assert retry.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]

    # A finished target, raised again or not, replays its result without launching.
    for target in (raised, raised + 1):
        assert run_experiment(attempt(target))["p"].metric == 1.0
    assert _call_count(calls) == 2


def _bounded() -> Metric:
    """Return a ``x=<value>`` metric whose upper bound a logged 5.0 exceeds."""
    return Metric(
        extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.eE+-]+)"),
        max=1.0,
    )


@pytest.mark.parametrize("aborts", [True, False], ids=["abort", "replay"])
def test_measured_infeasible_fixed_configuration_names_no_target(
    tmp_path: Path, aborts: bool
) -> None:
    """A measured fixed configuration outside the bounds never runs again, so the CLI and MCP name no ``n_trials`` and say what a corrected bound does."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=0, value=5.0)
    experiment = _fixed(
        tmp_path, trainer, 1, max_consecutive_failures=1 if aborts else 5, metric=_bounded()
    )

    with pytest.raises(NoFeasibleTrialError) as infeasible:
        run_experiment(experiment)
    refused_type = PhaseAbortRefusedError if aborts else ReplayWithoutFeasibleTrialError
    with pytest.raises(refused_type) as refused:
        run_experiment(experiment)
    for error in (infeasible.value, refused.value):
        message = cli_refusal_text(error)
        assert message.endswith("corrected bound judges it again without retraining."), message
        assert "phases[p]" not in message and "fix:" not in message
        failure = mcp_failures.terminal_failure_payload(
            error, run_id="run-fixed", stage="execution", cleanup_confirmed=True
        )
        assert str(failure["remediation"]).startswith(str(error))
    assert _call_count(calls) == 1

    with pytest.raises((PhaseAbortRefusedError, ReplayWithoutFeasibleTrialError)):
        run_experiment(
            _fixed(
                tmp_path, trainer, 3, max_consecutive_failures=1 if aborts else 5, metric=_bounded()
            )
        )
    assert _call_count(calls) == 1
