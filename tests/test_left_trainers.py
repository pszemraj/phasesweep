"""A run waits for the trainers a killed run left running and keeps what they measure."""

from __future__ import annotations

import json
import logging
import os
import signal
import time
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Repeats, Sampler
from phasesweep.engine.adoption_plan import PendingNotice
from phasesweep.engine.cleanup import LeftTrials, stale_running_notice
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    ReplayWithoutFeasibleTrialError,
    ResumeWinnerMissingError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import inspect_status, read_trial_tables
from phasesweep.engine.state import ATTEMPT_ID_ATTR, FAILURE_REASON_ATTR, _trial_attempt_dir
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.models import RequiredFileGate
from phasesweep.runtime.json import JsonValue
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    is_same_live_process,
    read_stale_process_identity,
)
from phasesweep.runtime.supervisor import ATTEMPT_LIFECYCLE_FILE
from tests.conftest import (
    addressed_phase_study,
    cli_refusal_text,
    cut_trial_at_phase_deadline,
    invoke_cli,
    killed_while_training,
    phase_trials,
    wait_for_condition,
)
from tests.plan_helpers import plan_lines, plan_total, plan_warnings
from tests.recovery_helpers import RerunHarness

pytestmark = pytest.mark.integration

_WAITING = "left by an earlier run; waiting for its result; Ctrl-C stops it"
_STOPS = "the config cannot use its result; the next run stops its trainer if still running."
_PHASE = Phase(
    name="p",
    n_trials=2,
    gpu_policy="none",
    sampler=Sampler(type="random", seed=0),
    search_space={"optimizer.lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
)
_PAIR = _PHASE.model_copy(update={"n_trials": 3, "n_jobs": 2, "allow_no_gpu_isolation": True})


def _launches(harness: RerunHarness) -> int:
    """Count the trainings started so far."""
    return len(list((harness.gate / "launches").glob("*/*")))


def _only_notices(experiment: Experiment) -> bool:
    """Say whether ``status`` refuses no phase."""
    refusals = inspect_status(experiment, validate_ledger(experiment)).refusals
    return all(isinstance(each, PendingNotice) for each in refusals.values())


def _finish_during_the_wait(harness: RerunHarness, config: Path, *, waiting: int) -> None:
    """Run ``config``, let every trainer end once the run waits for ``waiting`` of them, and require success."""
    run = harness.spawn(config)
    while harness.log.read_text().count(_WAITING) < waiting:
        assert run.poll() is None, harness.log.read_text()
        time.sleep(0.05)
    harness.release()
    assert run.wait(timeout=60) == 0, harness.log.read_text()


def _run_under_tracked_mode(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch, phase: Phase
) -> Experiment:
    """Train the first results under the original value of the tracked variable.

    :param RerunHarness harness: Trainer and ledger for the interrupted rerun.
    :param pytest.MonkeyPatch monkeypatch: Set the original ``MODE`` value.
    :param Phase phase: Initial phase to complete before the edit.
    :return Experiment: Completed experiment that the rerun will extend.
    """
    monkeypatch.setenv("MODE", "a")
    experiment = harness.experiment("killed", phase).model_copy(
        update={"execution": ExecutionContext(inherit_env=["MODE"])}
    )
    run_experiment(experiment)
    return experiment


def _rates(*choices: float, name: str = "p", n_trials: int | None = None) -> Phase:
    """Search a grid of learning rates, one trial each unless ``n_trials`` covers only some."""
    space = {"optimizer.lr": CategoricalParam(type="categorical", choices=list(choices))}
    return Phase(
        name=name,
        n_trials=n_trials or len(choices),
        allow_partial_grid=n_trials is not None,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space=space,
    )


def _attempt(experiment: Experiment, number: int, phase: str = "p") -> Path:
    """Return the records directory of a trial's attempt."""
    trial = phase_trials(experiment, phase)[number]
    attempt = _trial_attempt_dir(trial, _experiment_dir(experiment))
    assert attempt is not None
    return attempt


def _await_end(experiment: Experiment, number: int, phase: str = "p") -> None:
    """Wait until the trainer that a killed run left in a trial has exited."""
    attempt = _attempt(experiment, number, phase)
    while "exited" not in (attempt / ATTEMPT_LIFECYCLE_FILE).read_text():
        time.sleep(0.05)


def _kill_beside_two_trainers(
    harness: RerunHarness, experiment: Experiment, *, ended: bool
) -> None:
    """Kill the run of a three-trial phase while its last two launches train, and let trial 2 finish if ``ended``."""
    holds = [harness.gate / f"hold-{launch}" for launch in (1, 2)]
    for hold in holds:
        hold.touch()
    harness.interrupt_when(
        harness.config(experiment),
        lambda: all((harness.gate / f"reached-{launch}").exists() for launch in (1, 2)),
        signal.SIGKILL,
        waiting_for="the last two launches",
    )
    if ended:
        holds[1].unlink()
        _await_end(experiment, 2)


@pytest.mark.parametrize("narrow", [False, True])
def test_two_live_trainers_are_waited_for_and_scored(harness: RerunHarness, narrow: bool) -> None:
    """Before waiting for useful survivors, the next run stops any trainer whose value was removed."""
    experiment = harness.experiment("killed", _PAIR)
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

    if narrow:
        kept = phase_trials(experiment)[0].params["optimizer.lr"]
        edited = harness.experiment("killed", _rates(kept))
        omitted = _attempt(experiment, 1) / ATTEMPT_LIFECYCLE_FILE
        run = harness.spawn(harness.config(edited))
        deadline = time.monotonic() + 15
        while _WAITING not in harness.log.read_text() or "exited" not in omitted.read_text():
            assert run.poll() is None and time.monotonic() < deadline, harness.log.read_text()
            time.sleep(0.05)
        harness.release()
        assert run.wait(timeout=60) == 0, harness.log.read_text()
        assert addressed_phase_study(edited).best_params == {"optimizer.lr": kept}
        assert _launches(harness) == 2
        return

    _finish_during_the_wait(harness, config, waiting=2)

    assert [_trial_run_state(trial) for trial in phase_trials(experiment)] == ["COMPLETE"] * 3
    assert _launches(harness) == 3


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


def test_a_trainer_without_its_supervisor_is_stopped_on_the_next_run(harness: RerunHarness) -> None:
    """Status and dry run report that recovery stops a live trainer whose parent run and supervisor died."""
    experiment = harness.experiment("killed", _rates(0.001))
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)
    attempt = _attempt(experiment, 0)
    identity = read_stale_process_identity(attempt, expected_attempt_id=attempt.name)
    assert is_same_live_process(identity.guardian_pid, identity.guardian_starttime)
    os.kill(identity.guardian_pid, signal.SIGKILL)
    assert wait_for_condition(
        lambda: not is_same_live_process(identity.guardian_pid, identity.guardian_starttime),
        timeout=5.0,
        interval=0.05,
    )
    assert is_same_live_process(identity.pid, identity.proc_starttime)

    for args in (
        ["status", str(config)],
        ["status", str(config), "--trials"],
        ["run", str(config), "--dry-run"],
    ):
        report = " ".join(invoke_cli(args).output.replace("\n#", " ").split())
        assert "lost its supervisor, so the next run stops it" in report
    assert is_same_live_process(identity.pid, identity.proc_starttime)
    assert _trial_run_state(phase_trials(experiment)[0]) == "RUNNING"

    harness.complete(config)
    assert not is_same_live_process(identity.pid, identity.proc_starttime)
    assert [_trial_run_state(trial) for trial in phase_trials(experiment)] == [
        "INTERRUPTED",
        "COMPLETE",
    ]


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


@pytest.mark.parametrize("refusal", ["parent", "environment", "earlier", "removed"])
def test_a_refused_chain_leaves_its_child_trainer_running(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """A settled refusal leaves a later trainer alone even if the edit removed its phase. ``status`` does not say that the next run stops the trainer when a bound leaves the parent without a winner."""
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
        left = read_trial_tables(experiment.model_copy(update={"metric": metric})).unsettled_trials
        assert left == LeftTrials(running=1, wanted=1)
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
    else:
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

    assert _trial_run_state(phase_trials(experiment, "q")[2]) == "RUNNING"
    _finish_during_the_wait(harness, config, waiting=1)
    assert _launches(harness) == 4


@pytest.mark.parametrize("case", ["abort", "abort-ended", "no-winner"])
def test_a_final_refusal_comes_before_a_childs_trainer_is_touched(
    harness: RerunHarness, case: str
) -> None:
    """Back under a search that settled without a winner, ``status``, the dry run and the run refuse at once, also if another phase trained a value that the search leaves out. The trainer that a child left under the later search runs on, and that search still takes its result."""
    ended = case == "abort-ended"
    settled = case == "no-winner"
    child = _PHASE.model_copy(
        update={
            "name": "q",
            "inherits": ["p"],
            "n_trials": 3,
            "search_space": {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
        }
    )

    def chain(*rates: float) -> Experiment:
        parent = _rates(*rates).model_copy(update={"max_consecutive_failures": 1})
        phases = [parent, child]
        if settled:
            sampled = {"n_trials": 1, "sampler": Sampler(type="tpe", seed=0)}
            parent = _rates(*rates).model_copy(update=sampled)
            phases = [_rates(1e-3, name="a"), parent, child]
        return harness.experiment("killed", parent).model_copy(update={"phases": phases})

    stopped, viable = chain(1e-5, 1e-4), chain(3e-4)
    if settled:
        run_experiment(stopped.model_copy(update={"phases": stopped.phases[:1]}))
    crash = harness.gate / "crash-0"
    crash.touch()
    with pytest.raises(PhaseSweepError):
        run_experiment(chain(1e-5) if settled else stopped)
    crash.unlink()
    if settled:
        stopped = chain(1e-5, 1e-3)
    config = harness.config(viable)
    harness.interrupt(config, 2, signal.SIGKILL)
    started = _launches(harness)
    trainer = json.loads((_attempt(viable, 2, "q") / PROCESS_IDENTITY_FILE).read_text())["pid"]
    if ended:
        harness.release()
        _await_end(viable, 2, "q")

    error = ReplayWithoutFeasibleTrialError if settled else PhaseAbortRefusedError
    assert isinstance(inspect_status(stopped, validate_ledger(stopped)).refusals["p"], error)
    for dry_run in (True, False):
        with pytest.raises(error):
            run_experiment(
                stopped.model_copy(update={"timeout_seconds_per_run": 5.0}), dry_run=dry_run
            )

    assert _trial_run_state(phase_trials(viable, "q")[2]) == "RUNNING"
    if ended:
        harness.complete(config)
    else:
        os.kill(trainer, 0)  # Raises once the process is gone.
        _finish_during_the_wait(harness, config, waiting=1)
    assert [_trial_run_state(trial) for trial in phase_trials(viable, "q")] == ["COMPLETE"] * 3
    assert _launches(harness) == started


@pytest.mark.parametrize("left", ["live", "ended", "phase-removed", "still-to-launch"])
def test_a_crash_is_no_final_refusal_while_an_earlier_phase_trains_that_value(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture, left: str
) -> None:
    """The one value a phase trained crashed. An earlier phase with a search of its own is added that trains it again, and the run is killed there. The next run does not refuse for the crash: it waits for that trainer, reads the one that ended, also of a phase since removed, or launches the value as the killed run would have. The phase takes the result in the crash's place, and nothing trains twice."""
    crash = harness.gate / "crash-0"
    crash.touch()
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(harness.experiment("killed", _rates(3e-4)))
    crash.unlink()
    phase = _rates(3e-4, 1e-4, n_trials=1)
    # A phase that searched the same values would count the crash as the renamed phase.
    earlier = _rates(3e-4, 1e-3, name="a", n_trials=2 if left == "still-to-launch" else 1)
    # The seed says which of the two values comes first.
    seed = 2 if left == "still-to-launch" else 1
    earlier = earlier.model_copy(update={"sampler": Sampler(type="grid", seed=seed)})
    experiment = harness.experiment("killed", phase)
    both = experiment.model_copy(update={"phases": [earlier, phase]})
    harness.interrupt(harness.config(both), 0, signal.SIGKILL)
    (running,) = phase_trials(both, "a")
    assert (running.params["optimizer.lr"] == 3e-4) == (left != "still-to-launch")
    if left != "live":
        harness.release()
        _await_end(both, 0, "a")
    edited = experiment if left == "phase-removed" else both

    caplog.set_level(logging.INFO)
    if left in ("live", "phase-removed"):
        run_experiment(edited, dry_run=True)
        assert plan_total(caplog).endswith("and take 1 from a")
    else:
        with pytest.raises(PhaseSweepError, match="'a' has a finished trial whose result no run"):
            run_experiment(edited, dry_run=True)
    if left == "live":
        _finish_during_the_wait(harness, harness.config(edited), waiting=1)
    else:
        harness.complete(harness.config(edited))

    started = 1 + len(phase_trials(both, "a"))
    assert _launches(harness) == started == (3 if left == "still-to-launch" else 2)
    assert run_experiment(edited)["p"].params == {"optimizer.lr": 3e-4}
    assert _launches(harness) == started


@pytest.mark.parametrize("edit", ["unchanged", "reordered", "tpe", "gate"])
def test_a_full_phase_waits_for_a_surviving_trainer_at_its_failed_draw(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture, edit: str
) -> None:
    """A trainer from a removed phase can replace a crash even when the phase has spent its target."""
    original = harness.experiment("killed", _rates(1e-4, 3e-4))
    crash = harness.gate / "crash-0"
    crash.touch()
    assert run_experiment(original)["p"].params == {"optimizer.lr": 1e-4}
    crash.unlink()
    retry = _rates(3e-4, name="retry")
    both = original.model_copy(update={"phases": [*original.phases, retry]})
    harness.interrupt(harness.config(both), 0, signal.SIGKILL)

    phase = original.phases[0]
    if edit == "reordered":
        phase = _rates(3e-4, 1e-4)
    elif edit == "tpe":
        phase = phase.model_copy(update={"sampler": Sampler(type="tpe", seed=12)})
    elif edit == "gate":
        gate = RequiredFileGate(type="required_file", path="stdout.log")
        phase = phase.model_copy(update={"gates": [gate]})
    resumed = harness.experiment("killed", phase)
    assert read_trial_tables(resumed).unsettled_trials == LeftTrials(1, 1)
    with caplog.at_level(logging.INFO):
        run_experiment(resumed, dry_run=True)
    assert all(_STOPS not in line for line in plan_lines(caplog))
    _finish_during_the_wait(harness, harness.config(resumed), waiting=1)
    winner = run_experiment(resumed)["p"]
    assert winner.params == {"optimizer.lr": 3e-4}
    assert winner.attempt_id == phase_trials(both, "retry")[-1].user_attrs[ATTEMPT_ID_ATTR]
    assert _launches(harness) == 3


def test_a_crash_is_no_final_refusal_while_a_later_child_trains_that_value(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """The one rate a phase trained crashed, and the phase left the config. The child of a phase that settled on the same dropout tries that rate again when the run is killed, and the first phase comes back ahead of both. ``status``, the dry run and the run wait for the child's trainer, whose result the phase then takes under its old target."""
    dropout = {"model.dropout": 0.1}

    def rates(*choices: float) -> Phase:
        return _rates(*choices, n_trials=1).model_copy(update={"fixed_overrides": dropout})

    crash = harness.gate / "crash-0"
    crash.touch()
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(harness.experiment("killed", rates(3e-4)))
    crash.unlink()
    phase = rates(3e-4, 1e-4)
    space = {"model.dropout": CategoricalParam(type="categorical", choices=[0.1])}
    parent = _rates(1e-5, name="a").model_copy(update={"search_space": space})
    child = _rates(3e-4, name="q").model_copy(update={"inherits": ["a"], "n_trials": 2})
    experiment = harness.experiment("killed", phase)
    pair = experiment.model_copy(update={"phases": [parent, child]})
    config = harness.config(pair)
    run_experiment(pair.model_copy(update={"phases": [parent]}))
    harness.interrupt(config, 1, signal.SIGKILL)
    assert _trial_run_state(phase_trials(pair, "q")[1]) == "RUNNING"
    started = _launches(harness)
    restored = experiment.model_copy(update={"phases": [phase, parent, child]})

    assert _only_notices(restored)
    # The child's possible score keeps the earlier phase viable, but it has no score yet.
    child_row = read_trial_tables(restored).phases[2].rows[1]
    assert (child_row["state"], child_row["value"]) == ("RUNNING", None)
    caplog.set_level(logging.INFO)
    run_experiment(restored, dry_run=True)
    assert plan_lines(caplog)[0].startswith("p  launch count unresolved until the results")
    _finish_during_the_wait(harness, harness.config(restored), waiting=1)

    assert run_experiment(restored)["p"].params == {"optimizer.lr": 3e-4}
    assert _launches(harness) == started


def test_a_child_waits_for_the_value_an_earlier_phase_trains_in_its_parents_place(
    harness: RerunHarness,
) -> None:
    """A phase has a winner although its better value crashed, and under that winner the child's only trial crashed. An earlier phase is added that trains the better value again, and the run is killed before it gets there. The next run does not refuse for the child, which starts anew under the winner that the phase then has."""
    child = _PHASE.model_copy(
        update={
            "name": "q",
            "inherits": ["p"],
            "n_trials": 1,
            "search_space": {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
        }
    )
    experiment = harness.experiment("killed", _PHASE)

    def chain(*phases: Phase) -> Experiment:
        return experiment.model_copy(update={"phases": [*phases, child]})

    crash = harness.gate / "crash-0"
    crash.touch()
    with pytest.raises(PhaseSweepError, match="'q'"):
        run_experiment(chain(_rates(1e-4, 3e-4)))
    crash.unlink()
    edited = chain(_rates(3e-4, 1e-3, name="a"), _rates(1e-4, 3e-4, 1e-5, n_trials=2))
    config = harness.config(edited)
    harness.interrupt(config, 0, signal.SIGKILL)
    assert phase_trials(edited, "a")[0].params == {"optimizer.lr": 1e-3}

    assert "q" not in inspect_status(edited, validate_ledger(edited)).refusals
    run_experiment(edited, dry_run=True)
    _finish_during_the_wait(harness, config, waiting=1)

    assert _launches(harness) == 2 + 1 + 2 + 1
    assert run_experiment(edited)["q"].effective_overrides["optimizer.lr"] == 3e-4
    assert _launches(harness) == 6


@pytest.mark.parametrize(
    ("values", "crashed_late"),
    [(2, False), (3, False), (3, True)],
    ids=["last-value", "one-value-left", "crash-after-the-kill"],
)
def test_a_parallel_trainer_can_undo_an_abort_only_with_the_last_value(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture, values: int, crashed_late: bool
) -> None:
    """One of two parallel trials crashes, which reaches the failure limit, before or after the run is killed, and the other trains on. If that one holds the last value, ``status`` and the dry run name no further launch, since the run that waits for it ends in its winner. If a value is left, all three refuse at once and leave the trainer to the raised ``n_trials`` they name."""
    phase = _rates(*(3e-4, 1e-4, 1e-5)[:values]).model_copy(
        update={"n_jobs": 2, "allow_no_gpu_isolation": True, "max_consecutive_failures": 1}
    )
    experiment = harness.experiment("killed", phase)
    (harness.gate / "hold-0").touch()
    (harness.gate / "crash-1").touch()
    config = harness.config(experiment)
    hold = harness.gate / "hold-1"
    if crashed_late:
        hold.touch()
    harness.interrupt_when(
        config,
        lambda: (
            (harness.gate / "reached-0").exists()
            and ((harness.gate / "reached-1").exists() or "FAIL" in harness.log.read_text())
        ),
        signal.SIGKILL,
        waiting_for="the crash beside a running trial",
    )
    if crashed_late:
        hold.unlink()
        # Either trial can have launched second.
        records = [_attempt(experiment, number) / ATTEMPT_LIFECYCLE_FILE for number in (0, 1)]
        while not any("exited" in record.read_text() for record in records):
            time.sleep(0.05)

    refusals = inspect_status(experiment, validate_ledger(experiment)).refusals
    if values == 2:
        assert refusals == {}
        caplog.set_level(logging.INFO)
        run_experiment(experiment, dry_run=True)
        assert plan_lines(caplog)[0].startswith("p  launch count unresolved until the results")
    else:
        bounded = experiment.model_copy(update={"timeout_seconds_per_run": 5.0})
        for dry_run in (True, False):
            with pytest.raises(PhaseAbortRefusedError) as refusal:
                run_experiment(bounded, dry_run=dry_run)
            assert str(refusal.value) == str(refusals["p"])
        assert "phases[p].n_trials=4 runs the 2 missing results." in str(refusals["p"])
        raised = phase.model_copy(update={"n_trials": 4})
        config = harness.config(experiment.model_copy(update={"phases": [raised]}))
    _finish_during_the_wait(harness, config, waiting=1)

    assert _launches(harness) == (2 if values == 2 else 2 + 2)


def test_an_invalid_correction_after_a_crash_leaves_a_trainer_running(
    harness: RerunHarness,
) -> None:
    """The corrected phase needs a fresh study, so check its command before stopping a removed phase's trainer."""
    experiment = harness.experiment("killed", _rates(1e-4))
    crash = harness.gate / "crash-0"
    crash.touch()
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(experiment)
    crash.unlink()

    active = _rates(2e-4, name="active")
    both = experiment.model_copy(update={"phases": [active, *experiment.phases]})
    harness.interrupt(harness.config(both), 0, signal.SIGKILL)
    (original,) = phase_trials(both, "active")
    edited = experiment.model_copy(update={"trial_command": "missing-trainer {overrides}"})
    for dry_run in (True, False):
        with pytest.raises(LaunchEnvironmentError, match="is not on the trainer's PATH"):
            run_experiment(edited, dry_run=dry_run)
        assert _trial_run_state(phase_trials(both, "active")[0]) == "RUNNING"

    resumed = harness.experiment("killed", active)
    _finish_during_the_wait(harness, harness.config(resumed), waiting=1)
    assert run_experiment(resumed)["active"].attempt_id == original.user_attrs[ATTEMPT_ID_ATTR]
    assert _launches(harness) == 2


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


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
def test_a_trainer_no_run_has_read_refuses_another_shell(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch, ended: bool
) -> None:
    """Launches are left whatever the trainer measures, so under another tracked variable the dry run and the run both refuse the study. Once it has finished they still do, before anything about its unread result, and do not offer to delete its directory."""
    monkeypatch.setenv("MODE", "a")
    execution = ExecutionContext(inherit_env=["MODE"])
    experiment = harness.experiment("killed", _PHASE).model_copy(update={"execution": execution})
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)

    if ended:
        harness.release()
        _await_end(experiment, 0)
    monkeypatch.setenv("MODE", "b")
    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match='MODE "a" -> "b"') as refusal:
            run_experiment(experiment, dry_run=dry_run)
        assert "deleting" not in cli_refusal_text(refusal.value)

    monkeypatch.setenv("MODE", "a")
    if ended:
        harness.complete(config)
    else:
        _finish_during_the_wait(harness, config, waiting=1)
    assert _launches(harness) == 2


@pytest.mark.parametrize("case", ["first-phase", "child", "narrowed"])
def test_the_last_result_is_read_from_another_shell(
    harness: RerunHarness,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """A tracked variable that differs refuses only a launch, so a run whose last trainer is still training waits and publishes, after a search edit that keeps its value too. The dry run refuses nothing either, and announces no rerun under the other value."""
    monkeypatch.setenv("MODE", "a")
    space = {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)}
    inheriting = _PHASE.model_copy(
        update={"name": "q", "inherits": ["p"], "search_space": space, "n_trials": 3}
    )
    choices = [1e-4, 1e-3, 1e-2]

    phases = {"child": [_PHASE, inheriting], "narrowed": [_rates(*choices)]}.get(case, [_PHASE])
    experiment = harness.experiment("killed", _PHASE).model_copy(
        update={"execution": ExecutionContext(inherit_env=["MODE"]), "phases": phases}
    )
    harness.interrupt(harness.config(experiment), 1 if case == "first-phase" else 2, signal.SIGKILL)
    started = _launches(harness)

    monkeypatch.setenv("MODE", "b")
    if case == "narrowed":
        choices.remove(phase_trials(experiment)[0].params["optimizer.lr"])
        experiment = experiment.model_copy(update={"phases": [_rates(*choices)]})
    caplog.set_level(logging.INFO)
    run_experiment(experiment, dry_run=True)
    assert not any("would rerun" in line for line in plan_lines(caplog))
    _finish_during_the_wait(harness, harness.config(experiment), waiting=1)

    assert _launches(harness) == started


def test_another_phases_trainer_fills_the_last_draw_from_another_shell(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase has one value left, which the trainer of an added earlier phase holds when the run is killed. Under another value of a tracked variable nothing is left to launch, so neither the dry run nor the run refuses the phase for its environment."""
    rates = (3e-4, 1e-4)
    first = _run_under_tracked_mode(harness, monkeypatch, _rates(*rates, n_trials=1))
    (last,) = {*rates} - {phase_trials(first)[0].params["optimizer.lr"]}
    raised = _rates(*rates, n_trials=2)
    experiment = first.model_copy(update={"phases": [_rates(last, name="a"), raised]})
    config = harness.config(experiment)
    harness.interrupt(config, 0, signal.SIGKILL)

    monkeypatch.setenv("MODE", "b")
    run_experiment(experiment, dry_run=True)
    _finish_during_the_wait(harness, config, waiting=1)

    assert len(phase_trials(experiment)) == 2
    assert _launches(harness) == 2


def _repeated_rates(n_trials: int, seeds: list[JsonValue]) -> Phase:
    """Vary the group size and target of the seeded learning-rate search.

    :param int n_trials: Total trials, counting all members of a repeat group.
    :param list[JsonValue] seeds: Seed values in each group.
    :return Phase: The learning-rate phase with the requested repeats and target.
    """
    return _PHASE.model_copy(
        update={"n_trials": n_trials, "repeats": Repeats(key="seed", values=seeds)}
    )


_REPEATS_BEFORE_EDIT = _repeated_rates(6, [1, 2, 3])


@pytest.mark.parametrize("target", [2, 4, 8], ids=["tied", "outnumbered", "both"])
def test_a_surviving_repeat_must_fit_a_group_the_edit_can_finish(
    harness: RerunHarness, target: int
) -> None:
    """Wait if the survivor can win a tie or both groups fit, but never if it cannot catch up."""

    initial = harness.experiment("killed", _REPEATS_BEFORE_EDIT)
    # A projected zero loses to every actual score in this maximization.
    metric = initial.metric.model_copy(update={"goal": "maximize"})
    first = initial.model_copy(update={"metric": metric})
    harness.interrupt(harness.config(first), 3, signal.SIGKILL)
    survivor = addressed_phase_study(first).trials[3]
    phase = _repeated_rates(target, [1, 4] if target == 2 else [1, 2, 3, 4])
    edited = first.model_copy(update={"phases": [phase]})
    assert read_trial_tables(edited).unsettled_trials.wanted == int(target != 4)
    if target != 4:
        _finish_during_the_wait(harness, harness.config(edited), waiting=1)
    else:
        run_experiment(edited.model_copy(update={"timeout_seconds_per_run": 5.0}))
    kept = {trial.user_attrs[ATTEMPT_ID_ATTR] for trial in addressed_phase_study(edited).trials}
    assert len(kept) == target
    assert (addressed_phase_study(first).trials[3].value is not None) == (target != 4)
    if target != 2:
        assert (survivor.user_attrs[ATTEMPT_ID_ATTR] in kept) == (target == 8)
    run_experiment(edited)
    assert _launches(harness) == (8 if target == 8 else 5)


@pytest.mark.parametrize("target", [4, 8])
def test_a_parent_top_up_does_not_open_an_extra_repeat_group(
    harness: RerunHarness, target: int
) -> None:
    """The survivor can only help if its parent wins again and its own group fits."""

    def search(layers: list[JsonValue], rates: Phase) -> Experiment:
        """Search learning rates under the winning model size.

        :param list[JsonValue] layers: Layer counts searched in the parent phase.
        :param Phase rates: Learning-rate phase that inherits the parent's winner.
        :return Experiment: The parent and child search.
        """
        parent = Phase(
            name="parent",
            gpu_policy="none",
            n_trials=len(layers),
            sampler=Sampler(type="grid"),
            search_space={"model.n_layers": CategoricalParam(type="categorical", choices=layers)},
        )
        child = rates.model_copy(update={"inherits": ["parent"]})
        return harness.experiment("killed", parent).model_copy(update={"phases": [parent, child]})

    first = search([8], _REPEATS_BEFORE_EDIT)
    harness.interrupt(harness.config(first), 3, signal.SIGKILL)
    original = phase_trials(first)[0].params["optimizer.lr"]
    edited = search([8, 10], _repeated_rates(target, [1, 2, 3, 4]))
    assert read_trial_tables(edited).unsettled_trials.wanted == int(target == 8)
    if target == 8:
        _finish_during_the_wait(harness, harness.config(edited), waiting=1)
    else:
        result = run_experiment(edited.model_copy(update={"timeout_seconds_per_run": 5.0}))
        assert result["p"].params["optimizer.lr"] == original
    assert run_experiment(edited)["parent"].params == {"model.n_layers": 8}
    assert _launches(harness) == 2 + (5 if target == 4 else 8)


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


def test_changed_reading_waits_for_trainer_in_the_matching_environment(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A result from a different environment cannot fill a surviving trainer's slot after a reading edit."""
    first = _rates(1e-3, 2e-3, name="a")
    second = _rates(1e-3, 2e-3, name="b")
    experiment = harness.experiment("killed", first).model_copy(
        update={"execution": ExecutionContext(inherit_env=["MODE"])}
    )
    monkeypatch.setenv("MODE", "a")
    harness.complete(harness.config(experiment))
    monkeypatch.setenv("MODE", "b")
    running = experiment.model_copy(update={"phases": [first, second]})
    harness.interrupt(harness.config(running), 1, signal.SIGKILL)
    survivor = phase_trials(running, "b")[1]

    changed = running.model_copy(
        update={"metric": running.metric.model_copy(update={"goal": "maximize"})}
    )
    assert read_trial_tables(changed).unsettled_trials.wanted == 1
    _finish_during_the_wait(harness, harness.config(changed), waiting=1)

    assert _launches(harness) == 4
    assert any(
        _trial_run_state(row) == "COMPLETE"
        and row.user_attrs[ATTEMPT_ID_ATTR] == survivor.user_attrs[ATTEMPT_ID_ATTR]
        for row in addressed_phase_study(changed, "b").get_trials(deepcopy=False)
    )


@pytest.mark.parametrize(
    ("space", "kept"),
    [
        ({"optimizer.lr": FloatParam(type="float", low=1e-5, high=1.0, log=True)}, True),
        ({"optimizer.lr": FloatParam(type="float", low=1e-5, high=1.1e-5, log=True)}, False),
        ({"model.dropout": FloatParam(type="float", low=0.0, high=0.5)}, False),
    ],
    ids=["wider", "without", "another-key"],
)
def test_an_edited_search_waits_only_for_a_trainer_whose_input_it_still_draws(
    harness: RerunHarness,
    caplog: pytest.LogCaptureFixture,
    space: dict[str, FloatParam],
    kept: bool,
) -> None:
    """A range that still holds the value keeps the result of the trainer the killed run left. A range that lost it, or a search over another key that leaves it unset, stops the trainer instead of waiting. The dry run says which."""
    harness.interrupt(harness.config(harness.experiment("killed", _PHASE)), 0, signal.SIGKILL)
    edited = harness.experiment("killed", _PHASE.model_copy(update={"search_space": space}))
    caplog.set_level(logging.INFO)
    run_experiment(edited, dry_run=True)
    waits = "the next run waits for its trainer if still running and reruns it only if it left no"
    assert any((waits if kept else _STOPS) in line for line in plan_lines(caplog))

    config = harness.config(edited)
    if kept:
        _finish_during_the_wait(harness, config, waiting=1)
    else:
        run = harness.spawn(config)
        assert run.wait(timeout=60) == 0, harness.log.read_text()
    assert (_WAITING in harness.log.read_text()) == kept
    assert _launches(harness) == (2 if kept else 3)


@pytest.mark.parametrize("name", ["p", "q"])
@pytest.mark.parametrize("settled", ["fixed-override", "trainer-config"])
def test_search_of_another_key_waits_for_trainer(
    harness: RerunHarness, name: str, settled: str
) -> None:
    """The value that a trainer runs at is settled, in the phase or in the trainer config, and the phase sweeps another key, under a new name too. It keeps the trainer. A finished trial at another value takes none of its slots."""
    rates = CategoricalParam(type="categorical", choices=[1e-4, 1e-3, 1e-2])
    searched = _PAIR.model_copy(update={"search_space": {"optimizer.lr": rates}})
    config: dict[str, dict[str, dict[str, float]]] = {"trainer_config": {"model": {"dropout": 0.0}}}
    experiment = harness.experiment("killed", searched).model_copy(update=config)
    _kill_beside_two_trainers(harness, experiment, ended=True)
    left, _ = (trial for trial in phase_trials(experiment) if _trial_run_state(trial) == "RUNNING")

    fixes = settled == "fixed-override"
    fixed = _PHASE.model_copy(
        update={
            "name": name,
            "n_trials": 1,
            "search_space": {"model.dropout": CategoricalParam(type="categorical", choices=[0.0])},
            "fixed_overrides": dict(left.params) if fixes else {},
        }
    )
    if not fixes:
        config["trainer_config"]["optimizer"] = {"lr": left.params["optimizer.lr"]}
    edited = harness.experiment("killed", fixed).model_copy(update=config)
    _finish_during_the_wait(harness, harness.config(edited), waiting=1)

    assert _launches(harness) == 3


def test_a_phase_that_inherits_nothing_now_does_not_wait_for_an_inherited_value(
    harness: RerunHarness,
) -> None:
    """A trainer that ran at a parent's value trains nothing of a phase that no longer inherits it."""
    parent = _PHASE.model_copy(update={"n_trials": 1})
    child = _PHASE.model_copy(
        update={
            "name": "q",
            "inherits": ["p"],
            "search_space": {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
        }
    )
    experiment = harness.experiment("killed", parent)
    chain = experiment.model_copy(update={"phases": [parent, child]})
    harness.interrupt(harness.config(chain), 1, signal.SIGKILL)
    assert read_trial_tables(chain).unsettled_trials == LeftTrials(running=1, wanted=1)

    alone = child.model_copy(update={"inherits": []})
    edited = experiment.model_copy(update={"phases": [parent, alone]})
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(running=1, wanted=0)


@pytest.mark.parametrize(
    ("edit", "kept", "launches"),
    [
        ("override", True, 0),
        ("bound", False, 4),
        ("search", False, 5),
        ("wider", True, 1),
        ("wider-bound", False, 5),
        ("wider-bound-reread", True, 5),
        ("wider-bound-fixed", True, 1),
    ],
)
def test_a_childs_trainer_is_judged_by_what_its_parent_selects_now(
    harness: RerunHarness, edit: str, kept: bool, launches: int
) -> None:
    """The run waits for a child's trainer after the child drops an override its parent selects anyway, since the input is the same. It stops the trainer at once if a bound now rejects the value it inherited, also while the parent has a value to train, or if that parent no longer searches it. The trainer stays if the parent can still select the value or has to read its result again, or if the child fixes that value itself and inherits another key. ``status`` says which."""

    child = _PHASE.model_copy(
        update={
            "name": "q",
            "inherits": ["p"],
            "n_trials": 4,
            "search_space": {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
        }
    )
    fixed = child.model_copy(update={"fixed_overrides": {"optimizer.lr": 3e-4}})
    before_edit = fixed if edit in ("override", "wider-bound-fixed") else child
    if edit == "wider-bound-fixed":
        child = fixed
    parent = _rates(3e-4) if edit == "search" else _rates(3e-4, 1e-4)
    if edit == "wider-bound-fixed":
        decay = CategoricalParam(type="categorical", choices=[0.05])
        parent = parent.model_copy(
            update={"search_space": {**parent.search_space, "optimizer.weight_decay": decay}}
        )
    killed = harness.experiment("killed", parent)
    started = killed.model_copy(update={"phases": [parent, before_edit]})
    # The wider parent launches three trials, none of which the hold may catch.
    harness.interrupt(harness.config(started), 3, signal.SIGKILL)
    before = _launches(harness)

    if edit == "search":
        parent = _rates(1e-4)
    elif "wider" in edit:
        widened = _rates(3e-4, 1e-4, 1e-5)
        parent = widened.model_copy(
            update={"search_space": {**parent.search_space, **widened.search_space}}
        )
    metric = killed.metric.model_copy(update={"min": 0.35 if "bound" in edit else None})
    if "reread" in edit:
        extractor = metric.extractor.model_copy(update={"expected_step": 100})
        metric = metric.model_copy(update={"extractor": extractor})
    edited = killed.model_copy(update={"phases": [parent, child], "metric": metric})
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(running=1, wanted=int(kept))

    config = harness.config(edited)
    if kept:
        _finish_during_the_wait(harness, config, waiting=1)
    else:
        harness.complete(config)
    assert (_WAITING in harness.log.read_text()) == kept
    assert _launches(harness) == before + launches


@pytest.mark.parametrize("reordered", [False, True], ids=["unchanged", "reordered"])
def test_ruled_out_parent_stops_grandchild_trainer(harness: RerunHarness, reordered: bool) -> None:
    """The run was killed in the last phase of a chain. The first phase gets another value, so it has yet to select, and a bound leaves out the trial that the second had selected. Whatever the first selects, the second cannot select that trial again, so the run stops the trainer and trains the last phase under the other."""

    def chain(*rates: float) -> list[Phase]:
        first = _rates(*rates).model_copy(
            update={"fixed_overrides": {"optimizer.weight_decay": 0.5}}
        )
        decays = CategoricalParam(type="categorical", choices=[0.05, 0.25])
        second = _rates(1.0, 2.0, name="q").model_copy(
            update={"inherits": ["p"], "search_space": {"optimizer.weight_decay": decays}}
        )
        dropout = FloatParam(type="float", low=0.0, high=0.5)
        third = _PHASE.model_copy(
            update={
                "name": "r",
                "inherits": ["q"],
                "n_trials": 4,
                "search_space": {"model.dropout": dropout},
            }
        )
        return [first, second, third]

    experiment = harness.experiment("killed", chain(3e-4, 1e-4)[0])
    killed = experiment.model_copy(update={"phases": chain(3e-4, 1e-4)})
    harness.interrupt(harness.config(killed), 3, signal.SIGKILL)
    before = _launches(harness)
    metric = killed.metric.model_copy(update={"min": 0.35})
    phases = chain(3e-4, 1e-4, 1e-5)
    if reordered:
        decays = CategoricalParam(type="categorical", choices=[0.25, 0.05])
        phases[1] = phases[1].model_copy(
            update={"search_space": {"optimizer.weight_decay": decays}}
        )
    edited = killed.model_copy(update={"phases": phases, "metric": metric})
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(running=1, wanted=0)

    harness.complete(harness.config(edited))

    assert _WAITING not in harness.log.read_text()
    assert _launches(harness) == before + 1 + 4


def test_a_phase_without_a_search_rules_out_no_trainer_of_another(harness: RerunHarness) -> None:
    """A phase repeats one configuration, and an independent search is killed while it trains its last value. A third phase inherits from both. The edit adds a repeat, a value and a bound that leaves out one of the recorded repeats, so the first phase has no winner. That says nothing about the search, whose trainer the run waits for. Once the bound is dropped, only what the edit added is trained."""

    def chain(seeds: list[JsonValue], decays: list[JsonValue]) -> list[Phase]:
        repeated = _PHASE.model_copy(
            update={
                "n_trials": len(seeds),
                "sampler": Sampler(type="grid"),
                "search_space": {},
                "fixed_overrides": {"optimizer.lr": 3e-4},
                "repeats": Repeats(key="seed", values=seeds),
            }
        )
        decay = CategoricalParam(type="categorical", choices=decays)
        search = _rates(3e-4, name="q").model_copy(
            update={"n_trials": len(decays), "search_space": {"optimizer.weight_decay": decay}}
        )
        dropout = CategoricalParam(type="categorical", choices=[0.1])
        child = search.model_copy(
            update={
                "name": "r",
                "inherits": ["p", "q"],
                "n_trials": 1,
                "search_space": {"model.dropout": dropout},
            }
        )
        return [repeated, search, child]

    experiment = harness.experiment("killed", chain([1, 2], [0.0, 0.01, 0.1])[0])
    killed = experiment.model_copy(update={"phases": chain([1, 2], [0.0, 0.01, 0.1])})
    harness.interrupt(harness.config(killed), 2, signal.SIGKILL)
    low, high = sorted(trial.value for trial in phase_trials(killed, "p") if trial.value)
    metric = killed.metric.model_copy(update={"max": (low + high) / 2})
    grown = killed.model_copy(update={"phases": chain([1, 2, 3], [0.0, 0.01, 0.1, 0.2])})
    bounded = grown.model_copy(update={"metric": metric})
    assert read_trial_tables(bounded).unsettled_trials == LeftTrials(running=1, wanted=1)

    run = harness.spawn(harness.config(bounded))
    while _WAITING not in harness.log.read_text():
        assert run.poll() is None, harness.log.read_text()
        time.sleep(0.05)
    harness.release()
    assert run.wait(timeout=60) != 0
    harness.complete(harness.config(grown))

    held = addressed_phase_study(grown, "q").trials
    assert sorted(row.params["optimizer.weight_decay"] for row in held) == [0.0, 0.01, 0.1, 0.2]
    assert _launches(harness) == 3 + 4 + 1


def test_a_better_kept_result_settles_the_parent_before_recovery(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A narrower search trains a better value than an accepted partial result has, and the child's run is killed on it. Back under the first search the parent stands on that better result, so the child's lower target is not held against the study of the partial one, and the run waits for the trainer."""

    def chain(*choices: float, target: int) -> Experiment:
        space = {"optimizer.lr": CategoricalParam(type="categorical", choices=list(choices))}
        parent = _PHASE.model_copy(
            update={
                "sampler": Sampler(type="grid"),
                "n_trials": len(choices),
                "search_space": space,
                "timeout_seconds_per_phase": 60.0,
                "allow_incomplete_on_timeout": True,
            }
        )
        child = _PHASE.model_copy(
            update={
                "name": "q",
                "inherits": ["p"],
                "n_trials": target,
                "search_space": {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)},
            }
        )
        return harness.experiment("killed", parent).model_copy(update={"phases": [parent, child]})

    rates = (1e-5, 3e-4, 1e-4, 1e-3)
    reached = harness.gate / "reached-2"
    (harness.gate / "hold-2").touch()
    with monkeypatch.context() as during:
        cut = cut_trial_at_phase_deadline(during, trial_id=2, started=reached)
        partial = run_experiment(chain(*rates, target=2))["p"]
    assert killed_while_training(cut) and partial.completion["incomplete"] is True
    assert partial.params["optimizer.lr"] != 3e-4
    reached.unlink()
    harness.interrupt(harness.config(chain(3e-4, target=2)), 2, signal.SIGKILL)

    edited = chain(*rates, target=1)
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(running=1, wanted=1)
    before = _launches(harness)
    _finish_during_the_wait(harness, harness.config(edited), waiting=1)
    assert _launches(harness) == before


def test_a_result_no_run_has_read_joins_an_accepted_partial_result(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value is added to a search that stands on an accepted partial result, and the run is killed while it trains on. The trainer finishes. Back under the first search, ``status`` names no refusal, and the run reads that result instead of taking it for a winner beforehand."""
    rates = (3e-4, 1e-4, 1e-5, 1e-3)

    def partial(*choices: float) -> Experiment:
        accepts = {"timeout_seconds_per_phase": 60.0, "allow_incomplete_on_timeout": True}
        return harness.experiment("killed", _rates(*choices).model_copy(update=accepts))

    first, wider = partial(*rates), partial(*rates, 1e-2)
    reached = harness.gate / "reached-1"
    (harness.gate / "hold-1").touch()
    with monkeypatch.context() as during:
        cut = cut_trial_at_phase_deadline(during, trial_id=1, started=reached)
        run_experiment(first)
    assert killed_while_training(cut)
    harness.interrupt(harness.config(wider), 2, signal.SIGKILL)
    harness.release()
    left = addressed_phase_study(wider, "p").get_trials(deepcopy=False)[-1]
    attempt = _trial_attempt_dir(left, _experiment_dir(wider))
    assert attempt is not None
    while "exited" not in (attempt / ATTEMPT_LIFECYCLE_FILE).read_text():
        time.sleep(0.05)

    assert _only_notices(first)
    harness.complete(harness.config(first))
    assert _launches(harness) == 3


def test_a_changed_reading_keeps_the_trainer_that_retries_a_crash(harness: RerunHarness) -> None:
    """Every value crashed twice, and a raise retries them. A run killed during the first of those retries has not spent the raise, so the trainer it left is wanted under another metric too."""
    space = {"optimizer.lr": CategoricalParam(type="categorical", choices=[1e-4, 1e-3])}
    phase = _PHASE.model_copy(update={"search_space": space, "n_trials": 4})
    experiment = harness.experiment("killed", phase).model_copy(
        update={"trial_command": f"python {harness.trainer} {{overrides}} --no-such-option"}
    )
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(experiment)
    raised = experiment.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 6})]})
    harness.interrupt(harness.config(raised), 4, signal.SIGKILL)

    extractor = experiment.metric.extractor.model_copy(update={"objective_name": "eval_acc"})
    edited = raised.model_copy(
        update={"metric": experiment.metric.model_copy(update={"extractor": extractor})}
    )
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(running=1, wanted=1)


@pytest.mark.parametrize("edited", [False, True], ids=["same", "gate-added"])
def test_a_killed_run_leaves_its_second_retry_to_the_next_one(
    harness: RerunHarness, edited: bool
) -> None:
    """Both values crashed twice, and a raise pays for a retry of each. The run is killed during the first, whose trainer finishes. The next run launches the other, also when it adds a gate."""
    crashes = [harness.gate / f"crash-{launch}" for launch in range(4)]
    for crash in crashes:
        crash.touch()
    phase = _rates(1e-4, 1e-3).model_copy(update={"n_trials": 4})
    experiment = harness.experiment("killed", phase)
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(experiment)
    raised = experiment.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 6})]})
    harness.interrupt(harness.config(raised), 4, signal.SIGKILL)
    harness.release()
    _await_end(raised, 4)

    gate = RequiredFileGate(type="required_file", path="stdout.log")
    gated = phase.model_copy(update={"n_trials": 6, "gates": [gate] if edited else []})
    run_experiment(experiment.model_copy(update={"phases": [gated]}))

    assert _launches(harness) == 6


def test_a_dry_run_does_not_count_on_the_trainer_that_a_run_waits_for(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """An inserted phase plans one checkpoint rerun if the survivor leaves no result. When the trainer finishes, both phases use its result."""
    phase = _rates(3e-4, 1e-4)
    experiment = harness.experiment("killed", phase)
    harness.interrupt(harness.config(experiment), 1, signal.SIGKILL)
    rate = phase_trials(experiment)[1].params["optimizer.lr"]
    added = _rates(rate, name="a")
    caplog.set_level(logging.INFO)

    edited = experiment.model_copy(update={"phases": [added, phase]})
    run_experiment(edited, dry_run=True)

    assert plan_total(caplog) == "would launch 1 trial (1 rerun) across 1 phase and take 1 from a"
    _finish_during_the_wait(harness, harness.config(edited), waiting=1)
    assert _launches(harness) == 2


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
def test_a_dry_run_says_that_a_renamed_phase_waits_for_the_trainer_it_left(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture, ended: bool
) -> None:
    """The renamed phase goes on from its trials under the former name, so the next run waits for the trainer, or reads the one that ended by itself, and trains nothing."""
    killed = harness.experiment("killed", _PHASE)
    harness.interrupt(harness.config(killed), 1, signal.SIGKILL)
    if ended:
        harness.release()
        _await_end(killed, 1)
    caplog.set_level(logging.INFO)

    renamed = harness.experiment("killed", _PHASE.model_copy(update={"name": "q"}))
    run_experiment(renamed, dry_run=True)

    (warning,) = [line for line in plan_warnings(caplog) if "RUNNING" in line]
    assert warning.startswith("phase p: 1 trial is recorded RUNNING")
    assert _STOPS not in warning
    if ended:
        run_experiment(renamed)
    else:
        _finish_during_the_wait(harness, harness.config(renamed), waiting=1)
    assert _launches(harness) == 2


def test_status_does_not_refuse_another_shell_that_only_waits(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raise under a corrected metric is killed during its one launch, and the metric is changed back. The trainer that is left fills the raise under the old metric too, so ``status`` from another shell names no refusal, since the run makes none."""
    first = _run_under_tracked_mode(harness, monkeypatch, _PHASE)
    extractor = first.metric.extractor.model_copy(update={"objective_name": "eval_acc"})
    raised = first.model_copy(update={"phases": [_PHASE.model_copy(update={"n_trials": 3})]})
    corrected = raised.model_copy(
        update={"metric": first.metric.model_copy(update={"extractor": extractor})}
    )
    harness.interrupt(harness.config(corrected), 2, signal.SIGKILL)

    monkeypatch.setenv("MODE", "b")

    assert _only_notices(raised)
    _finish_during_the_wait(harness, harness.config(raised), waiting=1)
    assert _launches(harness) == 3


def test_a_dry_run_counts_which_results_of_a_dropped_phase_can_be_used(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """No phase searches what the dropped one did. One of its two trainers has ended and the next run reads it. The other it stops, which the plan says."""
    _kill_beside_two_trainers(harness, harness.experiment("killed", _PAIR), ended=True)
    space = {"model.dropout": FloatParam(type="float", low=0.0, high=0.5)}
    other = _PHASE.model_copy(update={"name": "q", "n_trials": 1, "search_space": space})
    edited = harness.experiment("killed", other)
    caplog.set_level(logging.INFO)

    run_experiment(edited, dry_run=True)

    (warning,) = [line for line in plan_warnings(caplog) if "RUNNING" in line]
    assert "can use only 1 of their results" in warning
    harness.complete(harness.config(edited))
    assert _launches(harness) == 4


@pytest.mark.parametrize("finished", [1, 2])
def test_a_trainer_past_a_lowered_target_is_stopped(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture, finished: int
) -> None:
    """The run does not wait for a trial the lowered target has no slot for, also a target below the finished trials, and publishes the winner it has. The dry run and ``status`` say so."""
    started = _PHASE.model_copy(update={"n_trials": finished + 1})
    config = harness.config(harness.experiment("killed", started))
    harness.interrupt(config, finished, signal.SIGKILL)
    lowered = harness.experiment("killed", _PHASE.model_copy(update={"n_trials": 1}))
    caplog.set_level(logging.INFO)
    run_experiment(lowered, dry_run=True)
    assert any(_STOPS in line for line in plan_lines(caplog))
    assert _STOPS in stale_running_notice(read_trial_tables(lowered).unsettled_trials)

    assert run_experiment(lowered)["p"].completion["finished_trials"] == finished

    assert _trial_run_state(phase_trials(lowered)[finished]) == "INTERRUPTED"
    assert _launches(harness) == finished + 1


def test_surplus_trainer_must_match_the_borrowers_environment(
    harness: RerunHarness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An incompatible live result cannot fill a borrower's remaining slot."""
    rates = (1e-4, 3e-4, 1e-3)
    coarse, fine = _rates(*rates, n_trials=2), _rates(*rates, name="fine", n_trials=1)
    base = harness.experiment("killed", coarse).model_copy(
        update={"execution": ExecutionContext(inherit_env=["MODE"])}
    )
    monkeypatch.setenv("MODE", "a")
    run_experiment(base)
    monkeypatch.setenv("MODE", "b")
    run_experiment(base.model_copy(update={"phases": [coarse, fine]}))
    monkeypatch.setenv("MODE", "a")
    raised = base.model_copy(update={"phases": [_rates(*rates), fine]})
    harness.interrupt(harness.config(raised), 2, signal.SIGKILL)

    monkeypatch.setenv("MODE", "b")
    edited = base.model_copy(update={"phases": [coarse, _rates(*rates, name="fine")]})
    assert read_trial_tables(edited).unsettled_trials == LeftTrials(1, 0)
    with caplog.at_level(logging.INFO):
        run_experiment(edited, dry_run=True)
    assert any(_STOPS in line for line in plan_lines(caplog))
    harness.release()


def test_survivor_past_lowered_target_finishes_for_another_phase(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """A smaller coarse search leaves a trainer that the fine search still needs."""
    rates = (1e-4, 3e-4, 1e-3)
    coarse = _rates(*rates)
    fine = _rates(*rates, name="fine").model_copy(update={"timeout_seconds_per_trial": 0.01})
    original = harness.experiment("killed", coarse).model_copy(update={"phases": [coarse, fine]})
    harness.interrupt(harness.config(original), 2, signal.SIGKILL)
    last = phase_trials(original)[2]
    lowered = original.model_copy(update={"phases": [_rates(*rates, n_trials=2), fine]})

    assert read_trial_tables(lowered).unsettled_trials == LeftTrials(1, 1)
    with caplog.at_level(logging.INFO):
        run_experiment(lowered, dry_run=True)
    assert all(_STOPS not in line for line in plan_lines(caplog))
    _finish_during_the_wait(harness, harness.config(lowered), waiting=1)
    assert _launches(harness) == 3
    assert last.user_attrs[ATTEMPT_ID_ATTR] in {
        trial.user_attrs[ATTEMPT_ID_ATTR] for trial in phase_trials(lowered, "fine")
    }


@pytest.mark.parametrize("target", [2, 3], ids=["beyond-target", "within-target"])
@pytest.mark.parametrize(
    ("sampler", "second", "last"),
    [(Sampler(type="grid", seed=0), 0.1, 0.0), (Sampler(type="random", seed=0), 0.0, 0.1)],
    ids=["grid", "random"],
)
def test_partial_search_waits_for_a_removed_phase_only_at_its_draw(
    harness: RerunHarness, target: int, sampler: Sampler, second: float, last: float
) -> None:
    """A surviving trainer at the third point only fills a slot when the resumed search reaches it."""
    continuing = Phase(
        name="q",
        n_trials=1,
        allow_partial_grid=sampler.type == "grid",
        gpu_policy="none",
        sampler=sampler,
        fixed_overrides={"optimizer.lr": 1e-3},
        search_space={
            "model.dropout": CategoricalParam(type="categorical", choices=[0.0, 0.1, 0.2])
        },
    )
    first = harness.experiment("killed", continuing)
    harness.complete(harness.config(first))
    assert phase_trials(first, "q")[0].params == {"model.dropout": 0.2}
    removed = _rates(1e-3).model_copy(update={"fixed_overrides": {"model.dropout": last}})
    interrupted = first.model_copy(update={"phases": [continuing, removed]})
    harness.interrupt(harness.config(interrupted), 0, signal.SIGKILL)

    phase = continuing.model_copy(update={"n_trials": target})
    resumed = first.model_copy(update={"phases": [phase]})
    assert read_trial_tables(resumed).unsettled_trials.wanted == int(target == 3)
    config = harness.config(resumed)
    if target == 3:
        _finish_during_the_wait(harness, config, waiting=1)
    else:
        harness.complete(config)
    assert (_WAITING in harness.log.read_text()) == (target == 3)
    choices = {row.params["model.dropout"] for row in phase_trials(resumed, "q")}
    assert choices == ({0.2, second, last} if target == 3 else {0.2, second})
    assert _launches(harness) == 3


@pytest.mark.parametrize("ended", [False, True], ids=["both-live", "one-ended"])
def test_a_lowered_target_takes_only_the_results_it_has_room_for(
    harness: RerunHarness, ended: bool
) -> None:
    """With room for one of two trainers the other is stopped before the wait, so the run ends in a winner instead of exceeding its target."""
    _kill_beside_two_trainers(harness, harness.experiment("killed", _PAIR), ended=ended)
    lowered = harness.experiment("killed", _PAIR.model_copy(update={"n_trials": 2}))
    assert read_trial_tables(lowered).unsettled_trials == LeftTrials(running=2, wanted=1)
    config = harness.config(lowered)

    if ended:
        harness.complete(config)
    else:
        _finish_during_the_wait(harness, config, waiting=1)

    states = [_trial_run_state(trial) for trial in phase_trials(lowered)]
    assert sorted(states) == ["COMPLETE", "COMPLETE", "INTERRUPTED"]
    assert _launches(harness) == 3
