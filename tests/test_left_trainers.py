"""A run waits for the trainers a killed run left running and keeps what they measure."""

from __future__ import annotations

import logging
import signal
import time
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Phase
from phasesweep.config.search import FloatParam, Sampler
from phasesweep.engine.cleanup import LeftTrials, stale_running_notice
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    PhaseTimeoutError,
    ReplayWithoutFeasibleTrialError,
    ResumeWinnerMissingError,
    StudyFingerprintMismatchError,
    TrialTargetRefusedError,
)
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import ATTEMPT_ID_ATTR, FAILURE_REASON_ATTR, _trial_attempt_dir
from phasesweep.runtime.supervisor import ATTEMPT_LIFECYCLE_FILE
from tests.conftest import (
    addressed_phase_study,
    json_key_metric,
    make_experiment,
    phase_trials,
    write_trainer,
)
from tests.plan_helpers import plan_lines, plan_warnings
from tests.recovery_helpers import RerunHarness

pytestmark = pytest.mark.integration

_WAITING = "left by an earlier run; waiting for its result; Ctrl-C stops it"
_STOPS = "the config has no trial left for it; the next run stops its trainer if still running."
_PHASE = Phase(
    name="p",
    n_trials=2,
    gpu_policy="none",
    sampler=Sampler(type="random", seed=0),
    search_space={"optimizer.lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
)


def _launches(harness: RerunHarness) -> int:
    """Count the trainings started so far."""
    return len(list((harness.gate / "launches").glob("*/*")))


def _finish_during_the_wait(harness: RerunHarness, config: Path, *, waiting: int) -> None:
    """Run ``config``, let every trainer end once the run waits for ``waiting`` of them, and require success."""
    run = harness.spawn(config)
    while harness.log.read_text().count(_WAITING) < waiting:
        assert run.poll() is None, harness.log.read_text()
        time.sleep(0.05)
    harness.release()
    assert run.wait(timeout=60) == 0, harness.log.read_text()


def test_two_live_trainers_are_waited_for_and_scored(harness: RerunHarness) -> None:
    """Two parallel trainers that outlived their killed run finish under the next one, which names each and trains only what is left."""
    phase = _PHASE.model_copy(update={"n_trials": 3, "n_jobs": 2, "allow_no_gpu_isolation": True})
    experiment = harness.experiment("killed", phase)
    config = harness.config(experiment)
    reached = [harness.gate / f"reached-{trial}" for trial in (0, 1)]
    for trial in (0, 1):
        (harness.gate / f"hold-{trial}").touch()
    harness.interrupt_when(
        config,
        lambda: all(path.exists() for path in reached),
        signal.SIGKILL,
        waiting_for="trials 0 and 1 started",
    )

    _finish_during_the_wait(harness, config, waiting=2)

    assert [_trial_run_state(trial) for trial in phase_trials(experiment)] == ["COMPLETE"] * 3
    assert _launches(harness) == 3


def test_a_pending_winner_can_end_a_failure_streak_at_a_lower_target(
    harness: RerunHarness, tmp_path: Path
) -> None:
    """A survivor that finishes the grid can turn a stop into a limit on retries only."""
    trainer = write_trainer(
        tmp_path / "training.py",
        f"""
        import os, time
        from pathlib import Path
        gate = Path({str(harness.gate)!r})
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
            while not (gate / "started").exists():
                time.sleep(0.05)
            raise SystemExit(1)
        (gate / "started").touch()
        while (gate / "hold-1").exists():
            time.sleep(0.05)
        (Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "r.json").write_text('{{"loss": 0.5}}')
        """,
    )
    phase = Phase.model_validate(
        {
            "name": "p",
            "n_trials": 3,
            "n_jobs": 2,
            "max_consecutive_failures": 1,
            "gpu_policy": "none",
            "allow_no_gpu_isolation": True,
            "sampler": {"type": "grid"},
            "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
        }
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=json_key_metric("loss"), phases=[phase]
    )
    (harness.gate / "hold-1").touch()
    harness.interrupt_when(
        harness.config(experiment),
        lambda: "  FAIL  " in harness.log.read_text(),
        signal.SIGKILL,
        waiting_for="the failure limit",
    )

    lowered = experiment.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 2})]})
    _finish_during_the_wait(harness, harness.config(lowered), waiting=1)
    assert run_experiment(lowered)["p"].trial_number == 1
    assert len(phase_trials(experiment)) == 2


def test_a_ctrl_c_during_the_wait_stops_the_trainer_and_the_trial_reruns(
    harness: RerunHarness,
) -> None:
    """Ctrl-C while a run waits stops the trainer and records its trial at once, and the next run reruns it."""
    experiment = harness.experiment("killed", _PHASE)
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)

    harness.interrupt_when(
        config,
        lambda: _WAITING in harness.log.read_text(),
        signal.SIGINT,
        waiting_for="the wait for trial 0",
    )

    log = harness.log.read_text()
    assert "Interrupted (SIGINT): no trial of this run is running." in log
    assert "was stopped" in log
    assert [_trial_run_state(trial) for trial in phase_trials(experiment)] == ["INTERRUPTED"]
    harness.complete(config)
    assert _launches(harness) == 3


def test_the_wait_ends_at_the_runs_deadline(harness: RerunHarness) -> None:
    """A trainer still training at the run's deadline is interrupted, and the next run reruns its trial."""
    experiment = harness.experiment("killed", _PHASE)
    harness.interrupt(harness.config(experiment), 0, signal.SIGKILL)

    with pytest.raises(PhaseTimeoutError, match="timeout_seconds_per_run"):
        run_experiment(experiment.model_copy(update={"timeout_seconds_per_run": 2.0}))
    run_experiment(experiment)

    states = [_trial_run_state(trial) for trial in phase_trials(experiment)]
    assert states == ["INTERRUPTED", "COMPLETE", "COMPLETE"]
    assert _launches(harness) == 3


def test_a_trainer_that_exceeds_its_timeout_during_the_wait_fails(harness: RerunHarness) -> None:
    """The wait ends a hung trainer at its trial's timeout as a live run does: the trial fails and is not trained again."""
    harness.interrupt(harness.config(harness.experiment("killed", _PHASE)), 0, signal.SIGKILL)
    phase = _PHASE.model_copy(update={"timeout_seconds_per_trial": 5.0})
    experiment = harness.experiment("killed", phase)

    assert run_experiment(experiment)["p"].trial_number == 1

    timed_out, _ = phase_trials(experiment)
    assert _trial_run_state(timed_out) == "FAIL"
    assert "timeout_seconds_per_trial" in timed_out.user_attrs[FAILURE_REASON_ATTR]
    assert _launches(harness) == 2


def test_a_refused_run_leaves_the_trainer_running(harness: RerunHarness) -> None:
    """A run its config edit rules out is refused without waiting for the trainer or stopping it, and the original config still gets the result."""
    experiment = harness.experiment("killed", _PHASE)
    config = harness.config(experiment)
    harness.interrupt(config, 1, signal.SIGKILL)
    # The deadline bounds the test: a run that waits is not refused before it.
    edit = {"trial_command": f"{experiment.trial_command} --a=1", "timeout_seconds_per_run": 5.0}

    with pytest.raises(StudyFingerprintMismatchError, match="trial_command"):
        run_experiment(experiment.model_copy(update=edit))

    assert _trial_run_state(phase_trials(experiment)[1]) == "RUNNING"
    _finish_during_the_wait(harness, config, waiting=1)
    assert _launches(harness) == 2


@pytest.mark.parametrize("refusal", ["target", "parent", "environment", "earlier", "removed"])
def test_a_refused_chain_leaves_its_child_trainer_running(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """A settled refusal leaves a later trainer alone even if the edit removed its phase."""
    monkeypatch.setenv("MODE", "a")
    parent = _PHASE.model_copy(update={"n_trials": 1})
    child = Phase(
        name="q",
        inherits=[] if refusal in ("earlier", "removed") else ["p"],
        n_trials=3,
        gpu_policy="none",
        sampler=_PHASE.sampler,
        search_space={"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
    )
    experiment = harness.experiment("killed", parent).model_copy(
        update={"phases": [parent, child], "execution": ExecutionContext(inherit_env=["MODE"])}
    )
    config = harness.config(experiment)
    harness.interrupt(config, 2, signal.SIGKILL)

    if refusal in ("parent", "earlier"):
        metric = experiment.metric.model_copy(update={"max": 0.0})
        later = child.model_copy(update={"n_trials": 2}) if refusal == "parent" else child
        with pytest.raises(ReplayWithoutFeasibleTrialError):
            run_experiment(
                experiment.model_copy(
                    update={
                        "phases": [parent, later],
                        "metric": metric,
                        "timeout_seconds_per_run": 5.0,
                    }
                )
            )
    elif refusal in ("environment", "removed"):
        monkeypatch.setenv("MODE", "b")
        phases = (
            [parent.model_copy(update={"n_trials": 2})]
            if refusal == "removed"
            else [parent, child.model_copy(update={"n_trials": 4})]
        )
        with pytest.raises(StudyFingerprintMismatchError, match='MODE "a" -> "b"'):
            run_experiment(
                experiment.model_copy(update={"phases": phases, "timeout_seconds_per_run": 5.0})
            )
        monkeypatch.setenv("MODE", "a")
    else:
        lowered = child.model_copy(update={"n_trials": 1})
        with pytest.raises(
            TrialTargetRefusedError, match="Phase 'q' already has 2 finished trials"
        ):
            run_experiment(experiment.model_copy(update={"phases": [parent, lowered]}))

    assert _trial_run_state(phase_trials(experiment, "q")[2]) == "RUNNING"
    _finish_during_the_wait(harness, config, waiting=1)
    assert _launches(harness) == 4


@pytest.mark.parametrize("refusal", ["changed-seed", "missing-winner", "missing-program"])
def test_a_refused_search_edit_leaves_its_excluded_trainer_running(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """An excluded trainer still finishes its original attempt after an incompatible edit is refused."""
    experiment = harness.experiment("killed", _PHASE).model_copy(
        update={"trainer_config": {"seed": 1}}
    )
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)
    (original,) = phase_trials(experiment)
    rate = original.params["optimizer.lr"]
    assert isinstance(rate, float) and rate > 1.1e-5
    space = {"optimizer.lr": FloatParam(type="float", low=1e-5, high=1.1e-5, log=True)}
    narrowed = _PHASE.model_copy(update={"search_space": space})
    error: type[ResumeWinnerMissingError | StudyFingerprintMismatchError | LaunchEnvironmentError]
    from_phase = "q" if refusal == "missing-winner" else None
    if refusal == "missing-program":
        edited = experiment.model_copy(update={"phases": [narrowed]})
        error, match = LaunchEnvironmentError, "is not on the trainer's PATH"
    elif from_phase is None:
        edited = experiment.model_copy(update={"phases": [narrowed], "trainer_config": {"seed": 2}})
        error, match = StudyFingerprintMismatchError, r"trainer_config\.seed"
    else:
        child = Phase(
            name=from_phase,
            inherits=["p"],
            n_trials=1,
            gpu_policy="none",
            sampler=_PHASE.sampler,
            search_space={"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
        )
        edited = experiment.model_copy(update={"phases": [narrowed, child]})
        error, match = ResumeWinnerMissingError, "Skipped phase 'p' has no published winner"

    with monkeypatch.context() as shell, pytest.raises(error, match=match):
        if refusal == "missing-program":
            shell.setenv("PATH", str(harness.gate))
        run_experiment(
            edited.model_copy(update={"timeout_seconds_per_run": 5.0}), from_phase=from_phase
        )

    (still_running,) = addressed_phase_study(experiment).trials
    assert _trial_run_state(still_running) == "RUNNING"
    _finish_during_the_wait(harness, config, waiting=1)
    finished, _ = addressed_phase_study(experiment).trials
    assert _trial_run_state(finished) == "COMPLETE"
    assert finished.user_attrs[ATTEMPT_ID_ATTR] == original.user_attrs[ATTEMPT_ID_ATTR]
    assert _launches(harness) == 2


def test_a_live_trainer_that_saved_nothing_refuses_another_shell(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer can still save or finish, so under another tracked variable the dry run refuses the study, as the run does."""
    monkeypatch.setenv("MODE", "a")
    execution = ExecutionContext(inherit_env=["MODE"])
    experiment = harness.experiment("killed", _PHASE).model_copy(update={"execution": execution})
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)

    monkeypatch.setenv("MODE", "b")
    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match='MODE "a" -> "b"'):
            run_experiment(experiment, dry_run=dry_run)

    monkeypatch.setenv("MODE", "a")
    _finish_during_the_wait(harness, config, waiting=1)
    assert _launches(harness) == 2


def test_the_last_result_is_read_from_another_shell(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tracked variable that differs refuses only a launch, so a run whose last trainer is still training waits and publishes."""
    monkeypatch.setenv("MODE", "a")
    execution = ExecutionContext(inherit_env=["MODE"])
    experiment = harness.experiment("killed", _PHASE).model_copy(update={"execution": execution})
    config = harness.config(experiment)
    harness.interrupt(config, 1, signal.SIGKILL)

    monkeypatch.setenv("MODE", "b")
    _finish_during_the_wait(harness, config, waiting=1)

    assert _launches(harness) == 2


@pytest.mark.parametrize("restore", [False, True], ids=["new", "restored"])
def test_a_wider_search_does_not_wait_past_its_lower_target(
    harness: RerunHarness, restore: bool
) -> None:
    """The earlier finished draw can fill the new target before the live trial ends."""
    space = {"optimizer.lr": FloatParam(type="float", low=1e-5, high=1.0, log=True)}
    wider = _PHASE.model_copy(update={"search_space": space, "n_trials": 1})
    experiment = harness.experiment("killed", wider)
    if restore:
        run_experiment(experiment)
        narrow = {"optimizer.lr": FloatParam(type="float", low=1e-5, high=1.1e-5, log=True)}
        interrupted = _PHASE.model_copy(update={"search_space": narrow})
    else:
        interrupted = _PHASE
    prior = harness.experiment("killed", interrupted)
    harness.interrupt(harness.config(prior), 1, signal.SIGKILL)
    first = addressed_phase_study(experiment if restore else prior).trials[0]
    result = run_experiment(experiment.model_copy(update={"timeout_seconds_per_run": 5.0}))
    assert result["p"].attempt_id == first.user_attrs[ATTEMPT_ID_ATTR]
    assert _launches(harness) == 2


@pytest.mark.parametrize(("high", "kept"), [(1.0, True), (1.1e-5, False)], ids=["wider", "without"])
def test_an_edited_search_waits_only_for_a_trainer_whose_value_it_still_holds(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture, high: float, kept: bool
) -> None:
    """A range that still holds the value keeps the result of the trainer the killed run left. One that lost it stops the trainer instead of waiting. The dry run says which."""
    harness.interrupt(harness.config(harness.experiment("killed", _PHASE)), 0, signal.SIGKILL)
    space = {"optimizer.lr": FloatParam(type="float", low=1e-5, high=high, log=True)}
    edited = harness.experiment("killed", _PHASE.model_copy(update={"search_space": space}))
    caplog.set_level(logging.INFO)
    run_experiment(edited, dry_run=True)
    waits = "the next run waits for its trainer if still running and reruns it only if it left no"
    assert any((waits if kept else _STOPS) in line for line in plan_lines(caplog))

    run = harness.spawn(harness.config(edited))
    if kept:
        while _WAITING not in harness.log.read_text():
            assert run.poll() is None, harness.log.read_text()
        harness.release()

    assert run.wait(timeout=60) == 0, harness.log.read_text()
    assert (_WAITING in harness.log.read_text()) == kept
    assert _launches(harness) == (2 if kept else 3)


def test_a_dry_run_names_the_trainer_a_renamed_phase_leaves_behind(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """The next run stops the trainer of a phase the config no longer names, which the plan says before it costs the training."""
    harness.interrupt(harness.config(harness.experiment("killed", _PHASE)), 0, signal.SIGKILL)
    caplog.set_level(logging.INFO)

    renamed = harness.experiment("killed", _PHASE.model_copy(update={"name": "q"}))
    run_experiment(renamed, dry_run=True)

    (warning,) = [line for line in plan_warnings(caplog) if "RUNNING" in line]
    assert warning.startswith("phase p: 1 trial is recorded RUNNING") and _STOPS in warning


def test_a_trainer_past_a_lowered_target_is_stopped(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """The run does not wait for a trial the lowered target has no slot for, and publishes the winner it has. The dry run and ``status`` say so."""
    config = harness.config(harness.experiment("killed", _PHASE))
    harness.interrupt(config, 1, signal.SIGKILL)
    lowered = harness.experiment("killed", _PHASE.model_copy(update={"n_trials": 1}))
    caplog.set_level(logging.INFO)
    run_experiment(lowered, dry_run=True)
    assert any(_STOPS in line for line in plan_lines(caplog))
    assert _STOPS in stale_running_notice(read_trial_tables(lowered).unsettled_trials)

    assert run_experiment(lowered)["p"].trial_number == 0

    assert _trial_run_state(phase_trials(lowered)[1]) == "INTERRUPTED"
    assert _launches(harness) == 2


@pytest.mark.parametrize("ended", [False, True], ids=["both-live", "one-ended"])
def test_a_lowered_target_takes_only_the_results_it_has_room_for(
    harness: RerunHarness, ended: bool
) -> None:
    """With room for one of two trainers the other is stopped before the wait, so the run ends in a winner instead of exceeding its target."""
    phase = _PHASE.model_copy(update={"n_trials": 3, "n_jobs": 2, "allow_no_gpu_isolation": True})
    config = harness.config(harness.experiment("killed", phase))
    holds = [harness.gate / f"hold-{trial}" for trial in (1, 2)]
    for hold in holds:
        hold.touch()
    harness.interrupt_when(
        config,
        lambda: all((harness.gate / f"reached-{trial}").exists() for trial in (1, 2)),
        signal.SIGKILL,
        waiting_for="trials 1 and 2 started",
    )
    lowered = harness.experiment("killed", phase.model_copy(update={"n_trials": 2}))
    assert read_trial_tables(lowered).unsettled_trials == LeftTrials(running=2, wanted=1)
    config = harness.config(lowered)

    if ended:
        holds[1].unlink()
        attempt = _trial_attempt_dir(phase_trials(lowered)[2], _experiment_dir(lowered))
        assert attempt is not None
        while "exited" not in (attempt / ATTEMPT_LIFECYCLE_FILE).read_text():
            time.sleep(0.05)
        harness.complete(config)
    else:
        _finish_during_the_wait(harness, config, waiting=1)

    states = [_trial_run_state(trial) for trial in phase_trials(lowered)]
    assert sorted(states) == ["COMPLETE", "COMPLETE", "INTERRUPTED"]
    assert _launches(harness) == 3
