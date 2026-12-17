"""Raised persistent grid and seeded random repeat targets retry failed draws without repeating completed ones.

Recovery messages name the target that retries every failed cell, and a winner chosen while
some cell failed, says so through its survivorship check.
"""

from __future__ import annotations

import logging
import signal
from pathlib import Path
from typing import Literal

import optuna
import pytest

import phasesweep.engine.phase as phase_ops
from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import (
    IntParam,
    Repeats,
    Sampler,
    drawn_cells,
    retry_target_ceiling,
)
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    PhaseTrialsInfeasibleError,
    ReplayWithoutFeasibleTrialError,
    TrialTargetRefusedError,
)
from phasesweep.engine.optuna import _trial_run_state, _trial_target
from phasesweep.engine.paths import GENERATION_SUMMARY_FILENAME, _experiment_dir
from phasesweep.engine.state import PHASE_RECOVERY_ATTR, RERUN_OF_ATTR, TRIAL_OUTCOME_ATTR
from phasesweep.engine.study_policy import _load_phase_policy_state
from phasesweep.errors import (
    REJUDGE_BOUNDS_STEP,
    PhaseSweepError,
    grown_grid_step,
    new_configuration_step,
)
from phasesweep.mcp.failures import terminal_failure_payload
from tests.conftest import (
    bounded_metric,
    invoke_cli_boundary,
    make_experiment,
    phase_study,
    phase_trials,
    study_name,
    trial_outcome,
    write_experiment_config,
    write_flaky_trainer,
    write_trainer,
)
from tests.experiments import write_experiment
from tests.plan_helpers import plan_lines, plan_total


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
        assert "raise phases[p].n_trials from 2 to 3" in str(refused.value.remediation)
    else:
        assert run_experiment(original)["p"].metric == 1.0
    with pytest.raises(TrialTargetRefusedError):
        run_experiment(_grid(tmp_path, trainer, 4, repeats=repeats))
    assert len(calls.read_text().splitlines()) == 2

    raised = _grid(tmp_path, trainer, 3, repeats=repeats)
    assert run_experiment(raised)["p"].metric == 1.0
    trials = phase_trials(raised)
    assert [trial.state.name for trial in trials] == ["FAIL", "COMPLETE", "COMPLETE"]
    assert trials[2].params == trials[0].params
    assert trials[2].params != trials[1].params
    assert run_experiment(raised)["p"].metric == 1.0
    assert len(calls.read_text().splitlines()) == 3


@pytest.mark.integration
@pytest.mark.parametrize(
    "open_slot", [None, "undrawn", "failed"], ids=["measured", "undrawn", "failed"]
)
def test_replayed_infeasible_grid_advises_only_available_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    open_slot: str | None,
) -> None:
    """A fully measured grid can only rejudge bounds or change its space, while a grid with work left can use a higher target."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=int(open_slot == "failed"), value=2.0)
    cells = 3 if open_slot == "undrawn" else 2
    base = _grid(tmp_path, trainer, cells, cells=cells, metric=bounded_metric(max=1.0))
    phase = base.phases[0].model_copy(
        update={
            "n_trials": 2,
            "allow_partial_grid": open_slot == "undrawn",
            "max_consecutive_failures": 4,
        }
    )
    original = base.model_copy(update={"phases": [phase]})
    initial_error = PhaseTrialsFailedError if open_slot == "failed" else PhaseTrialsInfeasibleError
    with pytest.raises(initial_error, match="No completed trials in phase"):
        run_experiment(original)

    with pytest.raises(ReplayWithoutFeasibleTrialError, match="launched no trial") as replay:
        run_experiment(original)
    assert len(calls.read_text().splitlines()) == 2
    payload = terminal_failure_payload(
        replay.value, run_id="replay", stage="preflight", cleanup_confirmed=True
    )
    assert payload["code"] == "replay_without_feasible_trial"
    mcp_remedy = str(payload["remediation"])

    raised = original.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 3})]})
    if open_slot is not None:
        assert "raise `phases[p].n_trials`" in mcp_remedy
        with pytest.raises(NoFeasibleTrialError, match="No completed trials in phase"):
            run_experiment(raised)
        assert len(calls.read_text().splitlines()) == 3
        last = phase_trials(raised)[-1]
        assert last.user_attrs.get(RERUN_OF_ATTR) == (0 if open_slot == "failed" else None)
        return

    with pytest.raises(TrialTargetRefusedError, match="exceeds what the grid allows"):
        run_experiment(raised)
    assert len(calls.read_text().splitlines()) == 2
    config = write_experiment_config(tmp_path / "experiment.yaml", original)
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) != 0
    cli_error = capsys.readouterr().err
    assert "launched no trial" in cli_error
    assert len(calls.read_text().splitlines()) == 2

    # A raised target alone is refused above; it runs only the cells added values make.
    assert "so more trials run" not in mcp_remedy
    assert "add values to the search space and raise `phases[p].n_trials`" in mcp_remedy
    assert grown_grid_step("phases[p].n_trials") in cli_error
    for remedy in (cli_error, mcp_remedy):
        assert "metric.max" in remedy
        assert "search space" in remedy
    runtime = (Path(__file__).parents[1] / "docs" / "runtime.md").read_text(encoding="utf-8")
    assert grown_grid_step("`n_trials`") in runtime


@pytest.mark.integration
def test_an_exhausted_grid_streak_names_the_target_that_covers_added_cells(tmp_path: Path) -> None:
    """A streak that measured every cell out of bounds advises added values with the target that covers them, which the grown grid needs and the abort's retirement accepts, and that step runs the new cell."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=0, value=2.0)
    metric = bounded_metric(max=1.0)
    with pytest.raises(PhaseTrialsInfeasibleError) as aborted:
        run_experiment(_grid(tmp_path, trainer, 2, metric=metric))
    remedy = str(aborted.value.remediation)
    assert aborted.value.exhausted_target == "grid"
    assert remedy.endswith(
        f"Every cell was measured and none is feasible, so correct the bounds, or "
        f"{grown_grid_step('phases[p].n_trials')}."
    ), remedy
    assert len(calls.read_text().splitlines()) == 2

    with pytest.raises(PhaseTrialsInfeasibleError, match="No completed trials in phase"):
        run_experiment(_grid(tmp_path, trainer, 3, cells=3, metric=metric))
    assert len(calls.read_text().splitlines()) == 3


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
    assert len(calls.read_text().splitlines()) == 3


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
    assert len(calls.read_text().splitlines()) == 3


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
    with pytest.raises(NoFeasibleTrialError) as refused:
        run_experiment(_seeded_random(tmp_path, trainer, 3))
    assert "raise phases[p].n_trials from 3 to 4 and rerun to retry its 1 failed member." in str(
        refused.value.remediation
    )

    raised = _seeded_random(tmp_path, trainer, 4)
    winner = run_experiment(raised)["p"]

    trials = phase_trials(raised)
    assert len(trials) == 4
    assert trials[3].user_attrs[RERUN_OF_ATTR] == 0
    assert trials[3].params == trials[0].params
    assert winner.repeats is not None
    assert sorted(member["trial_number"] for member in winner.repeats["members"]) == [1, 2, 3]
    assert len(calls.read_text().splitlines()) == 4


@pytest.mark.parametrize("retry", ["WAITING", "RUNNING", "INTERRUPTED", "COMPLETE", "FAIL"])
def test_a_member_retry_holds_its_slot_from_the_moment_it_exists(retry: str) -> None:
    """The target counts a retry as spent while it is queued, running or owed a rerun, as once it finished, so status and a captured snapshot never show a target its settlement takes back."""
    phase = Phase(
        name="p",
        n_trials=4,
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=9)},
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    study = optuna.create_study()
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.COMPLETE, value=1.0))
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    state = "FAIL" if retry == "INTERRUPTED" else retry
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState[state],
            value=1.0 if retry == "COMPLETE" else None,
            user_attrs={
                RERUN_OF_ATTR: 1,
                **({TRIAL_OUTCOME_ATTR: trial_outcome(1, "interrupted")} if state != retry else {}),
            },
        )
    )
    # A failed retry leaves its member owing one more, which the target's remainder pays for.
    assert _trial_target(phase, study.get_trials()) == (4 if retry == "FAIL" else 3)


@pytest.mark.parametrize(
    ("repeat_count", "target", "finished", "measured", "retried", "cells", "ceiling"),
    [
        pytest.param(4, 4, 9, 4, 5, 0, 8, id="below-spent-retries"),
        pytest.param(2, 2, 5, 4, 1, 0, 2, id="buys-no-group"),
        pytest.param(3, 6, 7, 6, 1, 3, 6, id="buys-one-group"),
    ],
)
def test_lowered_target_counts_only_unmeasured_draws(
    repeat_count: int,
    target: int,
    finished: int,
    measured: int,
    retried: int,
    cells: int,
    ceiling: int,
) -> None:
    """When a lowered target buys fewer draws than the study has measured, no draws remain to retry."""
    phase = Phase(
        name="p",
        n_trials=target,
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=9)},
        repeats=Repeats(key="seed", values=list(range(1, repeat_count + 1))),
    )
    assert drawn_cells(phase, retried=retried) == cells
    assert (
        retry_target_ceiling(phase, finished=finished, measured=measured, retried=retried)
        == ceiling
    )


@pytest.mark.integration
def test_status_under_a_lowered_target_counts_the_trials_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``status`` read under an n_trials below the retries a seeded random study spent shows that target beside its refusal, never a target below it."""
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
    assert len(calls.read_text().splitlines()) == 5
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment(5))

    capsys.readouterr()
    argv = ["status", str(config), "--trials", "--set", "phases[p].n_trials=2"]
    invoke_cli_boundary(argv, monkeypatch)
    shown = capsys.readouterr().out
    assert "Phase 'p' already has 5 finished trials; the config requests n_trials=2." in shown
    assert "\np: 5 of 2 trials, objective" in shown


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

    capsys.readouterr()
    argv = ["status", str(config), "--trials", "--set", f"phases[p].n_trials={lowered}"]
    invoke_cli_boundary(argv, monkeypatch)
    assert f"\np: {finished} of {lowered} trials, objective" in capsys.readouterr().out


@pytest.mark.integration
def test_an_interrupted_member_retry_keeps_its_slot_when_the_target_rises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry interrupted before it finished still spends its slot of ``n_trials``: a target one above it reruns that retry and starts no member of a group it cannot fill."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    def experiment(target: int) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=target,
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=1, high=9)},
            repeats=Repeats(key="seed", values=[1, 2]),
        )
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment(2))
    # A Ctrl-C lands as the retry launches, so it is recorded interrupted and owes a rerun.
    shutdowns = iter([signal.SIGINT])
    with monkeypatch.context() as patch:
        patch.setattr(phase_ops, "servicing_shutdown_signal", lambda: next(shutdowns, None))
        with pytest.raises(PhaseSweepError, match="interrupted trial left to rerun"):
            run_experiment(experiment(3))
    assert len(calls.read_text().splitlines()) == 2

    raised = experiment(4)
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
    assert len(calls.read_text().splitlines()) == 3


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
    retry = "up to 1 additional rerun if repeat members fail"
    assert f"p  budget allows {retry}" in plan_lines(caplog)
    assert plan_total(caplog) == f"would launch 3 trials across 1 phase. The budget allows {retry}"
    assert not calls.exists()

    caplog.clear()
    winner = run_experiment(experiment)["p"]
    caplog.clear()
    run_experiment(experiment, dry_run=True)

    effective = 3 + failures
    assert (
        f"p  target met ({effective} of {effective} trials recorded): would replay its existing result"
    ) in plan_lines(caplog)
    assert plan_total(caplog) == "would launch 0 trials across 0 phases (1 other phase replays)"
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
    retry = "up to 2 additional reruns if repeat members fail"
    assert f"p  budget allows {retry}" in plan_lines(caplog)
    assert plan_total(caplog) == f"would launch 2 trials across 1 phase. The budget allows {retry}"


@pytest.mark.integration
def test_seeded_random_remainder_does_not_retire_an_abort_it_cannot_follow(tmp_path: Path) -> None:
    """A raise below a whole group, with no failed member to retry, leaves an infeasible-streak abort standing with its own advice."""
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        from pathlib import Path

        calls = Path({str(calls)!r})
        seen = len(calls.read_text().splitlines()) if calls.exists() else 0
        with calls.open("a") as log:
            log.write("run\\n")
        print("x=" + ("1.0" if seen < 3 else "100.0"))
        """,
    )

    def experiment(target: int) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=target,
            max_consecutive_failures=3,
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=1, high=9)},
            repeats=Repeats(key="seed", values=[1, 2, 3]),
        )
        return make_experiment(
            persistent=tmp_path, trainer=trainer, phases=[phase], metric=bounded_metric(max=10.0)
        )

    with pytest.raises(PhaseTrialsInfeasibleError):
        run_experiment(experiment(6))
    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(experiment(7))

    _assert_rejudge_remedy(str(refused.value.remediation))
    assert len(calls.read_text().splitlines()) == 6


def _scripted_trainer(tmp_path: Path, script: str) -> tuple[Path, Path]:
    """Write a trainer whose nth call fails for ``F``, measures infeasible for ``I`` and feasible past the script or for any other letter."""
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys
        from pathlib import Path

        calls = Path({str(calls)!r})
        seen = len(calls.read_text().splitlines()) if calls.exists() else 0
        with calls.open("a") as log:
            log.write("run\\n")
        step = {script!r}[seen] if seen < {len(script)} else "."
        if step == "F":
            sys.exit(1)
        print("x=" + ("100.0" if step == "I" else "0.5"))
        """,
    )
    return trainer, calls


def _group_experiment(
    tmp_path: Path,
    trainer: Path,
    target: int,
    *,
    limit: int,
    sampler: Literal["random", "grid"] = "random",
    space: bool = True,
    metric_max: float = 1.0,
) -> Experiment:
    """Build a persistent phase of three-member repeat groups over ``x``, or over one fixed configuration without ``space``."""
    phase = Phase(
        name="p",
        n_trials=target,
        max_consecutive_failures=limit,
        sampler=Sampler(type=sampler, seed=0),
        search_space={"x": IntParam(type="int", low=1, high=9)} if space else {},
        fixed_overrides={} if space else {"x": 1},
        repeats=Repeats(key="seed", values=[1, 2, 3]),
    )
    return make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[phase], metric=bounded_metric(max=metric_max)
    )


def _mcp_remedy(error: PhaseSweepError) -> str:
    """Return the remediation MCP words for a phase's terminal error."""
    payload = terminal_failure_payload(error, run_id="r", stage="trials", cleanup_confirmed=True)
    return str(payload["remediation"])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "limit"), [("...III", 3), ("IIIIII", 6)], ids=["second-group", "every-group"]
)
def test_seeded_random_with_nothing_left_advises_the_target_that_draws_the_next_group(
    tmp_path: Path, script: str, limit: int
) -> None:
    """An infeasible streak that ends on the target's last whole group advises raising n_trials to the next whole group, never "nothing is left", and that raise draws exactly one more group."""
    trainer, calls = _scripted_trainer(tmp_path, script)
    step = "Otherwise, raise phases[p].n_trials from 6 to 9 and rerun to draw a new group of 3 members."
    with pytest.raises(PhaseTrialsInfeasibleError) as aborted:
        run_experiment(_group_experiment(tmp_path, trainer, 6, limit=limit))
    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(_group_experiment(tmp_path, trainer, 6, limit=limit))
    for error in (aborted.value, refused.value):
        remedy = str(error.remediation)
        _assert_rejudge_remedy(remedy)
        assert remedy.endswith(step)
        assert error.exhausted_target is None
        # The MCP names only the raise that retires the abort, at the CLI's value: the limit
        # runs nothing here, and a raise short of the next group only adds lapsing headroom.
        mcp = _mcp_remedy(error)
        assert error.raised_n_trials == 9
        assert "raise `phases[p].n_trials` to 9" in mcp, mcp
        assert "max_consecutive_failures" not in mcp, mcp
    assert len(calls.read_text().splitlines()) == 6

    assert run_experiment(_group_experiment(tmp_path, trainer, 9, limit=limit))["p"].metric == 0.5
    assert len(calls.read_text().splitlines()) == 9


@pytest.mark.integration
def test_seeded_random_streak_with_trials_left_advises_the_failure_limit(tmp_path: Path) -> None:
    """A streak that trips with trials still left under the target advises the failure limit, not a raised target, and that limit runs exactly those trials."""
    trainer, calls = _scripted_trainer(tmp_path, "III")
    with pytest.raises(PhaseTrialsInfeasibleError) as aborted:
        run_experiment(_group_experiment(tmp_path, trainer, 6, limit=3))
    remedy = str(aborted.value.remediation)
    assert remedy.endswith(
        "Otherwise, raise phases[p].max_consecutive_failures above 3 and rerun to run the 3 "
        "trials still left."
    )
    assert "n_trials from" not in remedy
    mcp = _mcp_remedy(aborted.value)
    assert "`phases[p].max_consecutive_failures`" in mcp
    assert "n_trials" not in mcp, mcp
    assert len(calls.read_text().splitlines()) == 3

    assert run_experiment(_group_experiment(tmp_path, trainer, 6, limit=4))["p"].metric == 0.5
    assert len(calls.read_text().splitlines()) == 6


@pytest.mark.integration
def test_seeded_random_retry_advice_counts_members_not_cells(tmp_path: Path) -> None:
    """A failed first member's advice counts its retry and the rest of its draws as members, and the raise it names runs exactly those."""
    trainer, calls = _scripted_trainer(tmp_path, "F")
    step = (
        "Fix the failure, then raise phases[p].n_trials from 6 to 7 and rerun to retry its 1 "
        "failed member and run its 5 remaining members."
    )
    with pytest.raises(PhaseTrialsFailedError) as aborted:
        run_experiment(_group_experiment(tmp_path, trainer, 6, limit=1))
    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(_group_experiment(tmp_path, trainer, 6, limit=1))
    for error in (aborted.value, refused.value):
        assert str(error.remediation) == step
    assert len(calls.read_text().splitlines()) == 1

    assert run_experiment(_group_experiment(tmp_path, trainer, 7, limit=1))["p"].metric == 0.5
    assert len(calls.read_text().splitlines()) == 7


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "grid"])
def test_measured_infeasible_repeat_audit_advises_its_fixed_configuration(
    tmp_path: Path, sampler: Literal["random", "grid"]
) -> None:
    """A repeat group over an empty search space, measured in full and infeasible, names fixed_overrides and no search space, and no raised target runs anything; a corrected bound re-judges it without a launch."""
    trainer, calls = _scripted_trainer(tmp_path, "III")
    fixed = (
        "Its configuration was measured and is not feasible, so correct the bounds, or "
        f"{new_configuration_step('name')}."
    )
    with pytest.raises(PhaseTrialsInfeasibleError) as aborted:
        run_experiment(
            _group_experiment(tmp_path, trainer, 3, limit=3, sampler=sampler, space=False)
        )
    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(
            _group_experiment(tmp_path, trainer, 3, limit=3, sampler=sampler, space=False)
        )
    for error in (aborted.value, refused.value):
        remedy = str(error.remediation)
        _assert_rejudge_remedy(remedy)
        assert remedy.endswith(fixed)
        assert "search space" not in remedy
        assert error.exhausted_target == "fixed"
        assert "raise" not in _mcp_remedy(error)
    assert len(calls.read_text().splitlines()) == 3

    with pytest.raises(PhaseSweepError):
        run_experiment(
            _group_experiment(tmp_path, trainer, 6, limit=3, sampler=sampler, space=False)
        )
    assert len(calls.read_text().splitlines()) == 3
    rejudged = _group_experiment(
        tmp_path, trainer, 3, limit=3, sampler=sampler, space=False, metric_max=1000.0
    )
    assert run_experiment(rejudged)["p"].metric == 100.0
    assert len(calls.read_text().splitlines()) == 3


def _assert_advises_limit(message: str, above: int, left: int) -> None:
    """Assert the message tells the operator to raise phase ``p``'s failure limit."""
    assert f"phases[p].max_consecutive_failures above {above}" in message
    assert f"run the {left} trials still left" in message


def _assert_rejudge_remedy(message: str) -> None:
    """Assert the message says a corrected bound re-judges the recorded trials, and never sends an infeasible streak to a fresh study."""
    assert REJUDGE_BOUNDS_STEP in message
    assert "new `experiment` name" not in message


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

    def config(limit: int) -> Path:
        return _untried_cells_config(tmp_path, trainer, limit=limit)

    def ran() -> list[str]:
        return sorted(calls.read_text().splitlines())

    assert invoke_cli_boundary(["run", str(config(2))], monkeypatch) != 0
    aborted = capsys.readouterr().err
    assert "2 consecutive failed/infeasible trials reached max_consecutive_failures=2" in aborted
    _assert_advises_limit(aborted, 2, 2)
    # The target retries nothing: both measured cells are closed.
    assert "n_trials from" not in aborted
    _assert_rejudge_remedy(aborted)
    measured = ran()
    assert sorted(measured) == ["3", "4"]

    # A limit that is no higher than the recorded streak leaves the abort in place.
    for limit in (1, 2):
        for argv in (["run"], ["run", "--dry-run"]):
            assert invoke_cli_boundary([*argv, str(config(limit))], monkeypatch) != 0
            refused = capsys.readouterr().err
            assert "previously aborted" in refused
            _assert_advises_limit(refused, 2, 2)
    assert ran() == measured

    # The dry run predicts the recovery: it launches the two unrun cells, and writes nothing.
    caplog.clear()
    assert invoke_cli_boundary(["run", str(config(3)), "--dry-run"], monkeypatch) == 0
    study = study_name(load_experiment(config(3)))
    lines = plan_lines(caplog)
    assert "p  would launch 2 trials (2 already finished)" in lines
    assert f"p  study: {study}" in lines
    assert ran() == measured

    recovered = config(3)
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
    assert study.user_attrs[PHASE_RECOVERY_ATTR]["trial_target"] == 4

    # The recovery spent no further work, and a later lower limit never reinterprets its outcomes.
    for limit in (3, 2):
        assert invoke_cli_boundary(["run", str(config(limit))], monkeypatch) == 0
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
