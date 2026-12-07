"""A fixed configuration is retried by raising ``n_trials``, one attempt per failed one.

A fixed configuration draws nothing, so every attempt runs the same trial. ``n_trials`` counts
terminal attempts, failed ones included, which would leave a failed fixed configuration stuck
unless raising the target may replace its failures. It may, by one attempt per failure while
nothing completed, and never once something did. An interrupted attempt never counts: it reruns
at the same target.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    ReplayWithoutFeasibleTrialError,
    TrialTargetRefusedError,
)
from phasesweep.engine.preview import validate_trial_targets
from phasesweep.engine.state import RERUN_OF_ATTR, TRIAL_DIR_ATTR
from phasesweep.errors import REJUDGE_BOUNDS_STEP
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.mcp import failures as mcp_failures
from tests.conftest import (
    cli_refusal_text,
    make_experiment,
    phase_trials,
    write_flaky_trainer,
)

_FRESH_THREE = "phases[p].n_trials=3 with an empty search_space would run 3 identical trials."
_FRESH_THREE_REMEDY = "Use n_trials: 1."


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
    sampler: Sampler | None,
    max_failures: int,
    repeat_error: type[Exception],
) -> None:
    """One failed attempt buys one retry under any sampler, and a result is final."""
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

    with pytest.raises(TrialTargetRefusedError) as refused:
        run_experiment(attempt(3))
    assert str(refused.value) == (
        "phases[p] is a fixed configuration with 1 failed attempt and no completed one; "
        "raising n_trials retries it one attempt at a time."
    )
    assert refused.value.remediation == "Use n_trials at most 2, not 3."
    assert _call_count(calls) == 1

    winners = run_experiment(attempt(2))
    assert _call_count(calls) == 2
    assert winners["p"].metric == 1.0
    assert _states(attempt(2)) == ["FAIL", "COMPLETE"]
    first, retry = phase_trials(attempt(2))
    assert retry.user_attrs[RERUN_OF_ATTR] == first.number
    assert retry.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]

    with pytest.raises(TrialTargetRefusedError) as repeated:
        run_experiment(attempt(3))
    assert str(repeated.value) == (
        "phases[p] is a fixed configuration that already has a COMPLETE or INFEASIBLE trial; "
        "n_trials=3 would run the same configuration again."
    )
    assert repeated.value.remediation == "Keep n_trials at 2."
    assert _call_count(calls) == 2

    # The finished target still replays its result without launching.
    assert run_experiment(attempt(2))["p"].metric == 1.0
    assert _call_count(calls) == 2


def _bounded() -> Metric:
    """Return a ``x=<value>`` metric whose upper bound a logged 5.0 exceeds."""
    return Metric(
        extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.eE+-]+)"),
        max=1.0,
    )


@pytest.mark.parametrize("aborts", [True, False], ids=["abort", "replay"])
def test_measured_infeasible_fixed_configuration_says_nothing_can_continue(
    tmp_path: Path, aborts: bool
) -> None:
    """CLI and MCP advise re-judging a measured fixed configuration that can't run again."""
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
        if aborts:
            assert "Its configuration was measured and is not feasible" in message
            assert "phases[p]" not in message
        assert REJUDGE_BOUNDS_STEP in message
        failure = mcp_failures.terminal_failure_payload(
            error, run_id="run-fixed", stage="execution", cleanup_confirmed=True
        )
        remediation = str(failure["remediation"])
        assert "metric.max" in remediation
        assert "give the phase a new `name` to try a different configuration" in remediation
        assert "raise" not in remediation
    assert _call_count(calls) == 1


def test_fresh_persistent_fixed_configuration_refuses_a_larger_target_before_any_launch(
    tmp_path: Path,
) -> None:
    """Run and the dry run refuse it up front, so an earlier phase never launches first."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=0)
    searching = Phase(
        name="a",
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=10)},
    )
    fixed = Phase(name="p", n_trials=3, inherits=["a"])
    exp = make_experiment(persistent=tmp_path, trainer=trainer, phases=[searching, fixed])

    with pytest.raises(TrialTargetRefusedError) as dry:
        run_experiment(exp, dry_run=True)
    assert str(dry.value) == _FRESH_THREE
    assert dry.value.remediation == _FRESH_THREE_REMEDY
    assert not (tmp_path / "studies.journal").exists()

    with pytest.raises(TrialTargetRefusedError) as launched:
        run_experiment(exp)
    assert str(launched.value) == _FRESH_THREE
    assert launched.value.remediation == _FRESH_THREE_REMEDY
    assert _call_count(calls) == 0

    # The MCP runner calls run_experiment, so this is the failure it records for a launch.
    failure = mcp_failures.terminal_failure_payload(
        launched.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["code"] == "trial_target_refused"
    assert failure["actor"] == "operator"

    # The same tree runs once the fixed configuration asks for its one trial.
    ok = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[searching, fixed.model_copy(update={"n_trials": 1})],
    )
    assert set(run_experiment(ok)) == {"a", "p"}
    assert _call_count(calls) == 2


def test_dry_run_and_validate_read_the_recorded_attempts_of_a_persistent_fixed_configuration(
    tmp_path: Path,
) -> None:
    """Both agree with a launch: a raised target passes after a failure, not after a result."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_fixed(tmp_path, trainer, 1))

    for check in (
        validate_trial_targets,
        lambda experiment: run_experiment(experiment, dry_run=True),
    ):
        check(_fixed(tmp_path, trainer, 2))
        with pytest.raises(TrialTargetRefusedError, match="1 failed attempt") as refused:
            check(_fixed(tmp_path, trainer, 3))
        assert refused.value.remediation == "Use n_trials at most 2, not 3."
    assert _call_count(calls) == 1

    run_experiment(_fixed(tmp_path, trainer, 2))
    for check in (
        validate_trial_targets,
        lambda experiment: run_experiment(experiment, dry_run=True),
    ):
        check(_fixed(tmp_path, trainer, 2))
        with pytest.raises(
            TrialTargetRefusedError, match="already has a COMPLETE or INFEASIBLE trial"
        ):
            check(_fixed(tmp_path, trainer, 3))
    assert _call_count(calls) == 2
