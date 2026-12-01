"""Phase/run wallclock timeouts: deadline attribution, partial-winner-versus-abort precedence, and the extraction/launch deadline boundary."""

from __future__ import annotations

import signal
import time
import types
from dataclasses import replace
from pathlib import Path

import optuna
import pytest
from pydantic import ValidationError

from phasesweep import load_experiment, run_experiment
from phasesweep.cli import _operational_error_text
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.artifacts import _load_winner
from phasesweep.engine.errors import WinnerIntegrityError, phase_timeout
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.paths import _last_successful_generation_path
from phasesweep.engine.read import read_status
from phasesweep.engine.resume import _published_for_resume
from phasesweep.engine.selection import NoFeasibleTrialError
from phasesweep.engine.state import PHASE_DECISION_ATTR, TRIAL_OUTCOME_ATTR
from phasesweep.engine.study_policy import _load_phase_policy_state
from phasesweep.engine.trial import ExecutedTrial, extract_trial_result
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.evaluation import TrialContext
from phasesweep.evidence.models import ObjectiveExtractor
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import ProcessResult
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    addressed_phase_study,
    bounded_metric,
    make_experiment,
    make_trial_context,
    phase_study,
    phase_trials,
    study_name,
    write_constant_trainer,
    write_flaky_trainer,
    write_trainer,
    write_trial_zero_trainer,
)
from tests.experiments import phase_payload, write_experiment


def _sleeping_score_experiment(
    tmp_path: Path,
    *,
    experiment: str,
    n_trials: int = 3,
    timeout_seconds_per_phase: float | None = None,
    timeout_seconds_per_run: float | None = None,
    allow_incomplete_on_timeout: bool = False,
    sleep_seconds: float = 0.5,
) -> Experiment:
    trainer = write_trainer(
        tmp_path,
        f"""
        import argparse, json, time
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        time.sleep({sleep_seconds})
        with open(args.out, "w") as f:
            json.dump({{"x": 1.0}}, f)
        print("x=1.0")
        """,
    )
    return make_experiment(
        experiment=experiment,
        workdir=tmp_path / "runs",
        trainer=trainer,
        n_trials=n_trials,
        timeout_seconds_per_phase=timeout_seconds_per_phase,
        allow_incomplete_on_timeout=allow_incomplete_on_timeout,
        sampler=Sampler(type="random", seed=0),
    ).model_copy(update={"timeout_seconds_per_run": timeout_seconds_per_run})


def _offset_clock(monkeypatch: pytest.MonkeyPatch, *modules: types.ModuleType) -> dict[str, float]:
    """Give ``modules`` one clock that runs ``offset["seconds"]`` ahead of the real one.

    Raising the offset passes a deadline those modules check without waiting for it. Every
    other module, the supervisor that kills a trainer included, keeps the real clock.

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores each module's ``time``.
    :param types.ModuleType modules: Modules whose ``time.monotonic`` reads the shifted clock.
    :return dict[str, float]: The offset, under ``"seconds"``, for the test to raise.
    """
    offset = {"seconds": 0.0}
    real_monotonic = time.monotonic
    clock = types.SimpleNamespace(
        monotonic=lambda: real_monotonic() + offset["seconds"],
        sleep=lambda _seconds: None,
    )
    for module in modules:
        monkeypatch.setattr(module, "time", clock)
    return offset


# How long the trial a phase deadline cuts trains before the supervisor kills it: room for the
# trainer to start on a loaded host, and short beside the phase budgets the trials before it get.
_CUT_AFTER_SECONDS = 1.0
_PHASE_DEADLINE_KILL = "phase/run wallclock deadline exceeded"


def _cut_by_phase_deadline(
    monkeypatch: pytest.MonkeyPatch, *, trial_id: int
) -> list[ProcessResult]:
    """Let the phase deadline fall while trial ``trial_id`` trains, without waiting out the budget.

    That one launch gets a deadline ``_CUT_AFTER_SECONDS`` after it starts in place of the
    phase's, so the real supervisor kills the real trainer at a phase/run deadline cap, as the
    phase deadline would. When the launch returns, the phase clock jumps past the phase deadline,
    so the engine's own checks agree the budget is spent. Trials before it keep the whole phase
    budget. A later run in the test gets a whole budget on the shifted clock, which the
    supervisor, on the real one, sees as hours away, so its trainers end by themselves.

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores the phase module.
    :param int trial_id: Optuna number of the trial the deadline cuts, once.
    :return list[ProcessResult]: Filled with the cut trial's supervised result, for the test to
        check that the kill came while the trainer ran.
    """
    import phasesweep.engine.phase as phase_mod

    offset = _offset_clock(monkeypatch, phase_mod)
    real_launch_trial = phase_mod.launch_trial
    cut: list[ProcessResult] = []

    def launch(**kwargs: object) -> ExecutedTrial:
        if kwargs["trial_id"] != trial_id or cut:
            return real_launch_trial(**kwargs)
        phase_deadline = kwargs["wallclock_deadline"]
        assert isinstance(phase_deadline, float)
        kwargs["wallclock_deadline"] = min(phase_deadline, time.monotonic() + _CUT_AFTER_SECONDS)
        executed = real_launch_trial(**kwargs)
        cut.append(executed.process)
        offset["seconds"] = 10_000.0
        return executed

    monkeypatch.setattr(phase_mod, "launch_trial", launch)
    return cut


def _killed_while_training(cut: list[ProcessResult]) -> bool:
    """Whether the one cut trial's trainer ran and the phase/run deadline cap killed it.

    :param list[ProcessResult] cut: What :func:`_cut_by_phase_deadline` recorded.
    :return bool: True for exactly one capped kill after the trainer started.
    """
    return [(p.timed_out, p.timeout_capped_by_wallclock, p.failure_reason) for p in cut] == [
        (True, True, _PHASE_DEADLINE_KILL)
    ]


def _evidence_read_outlasts_the_deadline(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Make the first evidence read outlast the phase deadline, without waiting it out.

    Before the read starts, the clock of the phase loop, the trial's extraction and the
    evidence reader jumps past every deadline, as a read that slow would leave it; the real
    reader's own deadline check then refuses it. The trainer before it ran on the real clock,
    and a later run in the test gets a whole budget on the shifted one.

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores the patched modules.
    :return list[float | None]: Filled with the deadline the slowed read was given.
    """
    import phasesweep.engine.phase as phase_mod
    import phasesweep.engine.trial as trial_mod
    import phasesweep.evidence.evaluation as evaluation_mod

    offset = _offset_clock(monkeypatch, phase_mod, trial_mod, evaluation_mod)
    real_extractor = trial_mod.run_extractor
    read_under: list[float | None] = []

    def slow_once(
        ctx: TrialContext,
        cfg: ObjectiveExtractor,
        *,
        deadline: float | None = None,
        provenance: JsonObject | None = None,
    ) -> float:
        if not read_under:
            read_under.append(deadline)
            offset["seconds"] = 10_000.0
        return real_extractor(ctx, cfg, deadline=deadline, provenance=provenance)

    monkeypatch.setattr(trial_mod, "run_extractor", slow_once)
    return read_under


def _executed_trial(tmp_path: Path, process: ProcessResult) -> ExecutedTrial:
    """Attach the standard trial context to a process result for extraction checks."""
    return ExecutedTrial(
        ctx=replace(
            make_trial_context(tmp_path),
            overrides_sha256="0" * 64,
            return_code=process.return_code,
            duration_seconds=process.duration_seconds,
        ),
        process=process,
    )


@pytest.mark.parametrize(
    ("fields", "key"),
    [
        ({"phases": [phase_payload(timeout_seconds_per_phase=0)]}, "timeout_seconds_per_phase"),
        ({"phases": [phase_payload(timeout_seconds_per_trial=0)]}, "timeout_seconds_per_trial"),
        ({"timeout_seconds_per_run": 0}, "timeout_seconds_per_run"),
    ],
    ids=["phase", "trial", "run"],
)
def test_zero_wallclock_budget_is_refused_at_config_validation(
    tmp_path: Path, fields: dict[str, object], key: str
) -> None:
    """A zero wallclock budget could never launch a trial, so validation refuses it and names the key."""
    with pytest.raises(ValidationError, match=rf"(?s){key}.*greater than 0"):
        load_experiment(write_experiment(tmp_path / "zero.yaml", **fields))


def test_runtime_rejects_unexplained_trial_budget_shortfall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sampler that stops early cannot publish a falsely complete winner."""
    exp = _sleeping_score_experiment(tmp_path, experiment="budget_shortfall", n_trials=1)
    monkeypatch.setattr(optuna.Study, "optimize", lambda self, objective, **kwargs: None)

    with pytest.raises(RuntimeError, match="stopped after 0/1 finished trials") as exc_info:
        run_experiment(exp)
    assert not isinstance(exc_info.value, PhaseSweepError)


@pytest.mark.integration
@pytest.mark.parametrize("guard", ["phase", "run"], ids=["phase-guard", "run-guard"])
def test_wallclock_timeout_refuses_incomplete_winner(tmp_path: Path, guard: str) -> None:
    """A phase or run wallclock timeout must not bless the best partial trial by default."""
    exp = _sleeping_score_experiment(
        tmp_path,
        experiment=f"{guard}_timeout",
        **{f"timeout_seconds_per_{guard}": 0.2},
    )

    with pytest.raises(
        TimeoutError,
        match=r"timed out via phase guard after 0/\d+ finished trials"
        if guard == "phase"
        else "run guard",
    ):
        run_experiment(exp)


@pytest.mark.parametrize(
    ("scope", "key"), [("run", "timeout_seconds_per_run"), (None, "timeout_seconds_per_phase")]
)
def test_the_timeout_step_names_the_key_and_not_where_it_was_set(
    tmp_path: Path, scope: str | None, key: str
) -> None:
    """The step stays true for a budget that came from ``--set``: it names the key, not the config."""
    exp = _sleeping_score_experiment(tmp_path, experiment="timeout_step")

    refused = phase_timeout("deadline", scope=scope, experiment=exp)

    assert (refused.remediation or "").startswith(f"Raise {key} and rerun; ")


@pytest.mark.integration
def test_phase_timeout_preempts_active_trial(tmp_path: Path) -> None:
    """A phase wallclock timeout is a hard subprocess deadline, not only an Optuna scheduler timeout."""
    # The trainer would sleep 30s per trial; timing margins are deliberately
    # enormous on both sides so a loaded CI host cannot flip the verdict: a
    # preempted run finishes in well under 10s, a non-preempted one needs 30+.
    exp = _sleeping_score_experiment(
        tmp_path,
        experiment="phase_timeout_hard",
        timeout_seconds_per_phase=0.05,
        sleep_seconds=30.0,
    )

    started = time.monotonic()
    with pytest.raises(
        TimeoutError,
        match=r"timed out via phase guard after \d+/\d+ finished trials",
    ):
        run_experiment(exp)
    elapsed = time.monotonic() - started

    assert elapsed < 10.0
    # Causal marker: had the trial run to completion, it would have written
    # its result file.
    phase_dir = tmp_path / "runs" / "phase_timeout_hard" / "p"
    assert list(phase_dir.glob("trial_00000__*/r.json")) == []


@pytest.mark.integration
def test_incomplete_timeout_winner_is_accepted_only_under_current_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An opted-in timeout publishes an incomplete winner; resume without the opt-in refuses it."""
    trainer = write_trial_zero_trainer(tmp_path, otherwise="time.sleep(30.0)")

    def experiment(*, allow_incomplete_on_timeout: bool) -> Experiment:
        return make_experiment(
            experiment="phase_timeout_allowed",
            workdir=tmp_path / "runs",
            trainer=trainer,
            n_trials=10,
            timeout_seconds_per_phase=6.0,
            allow_incomplete_on_timeout=allow_incomplete_on_timeout,
            sampler=Sampler(type="random", seed=0),
        )

    exp = experiment(allow_incomplete_on_timeout=True)
    cut = _cut_by_phase_deadline(monkeypatch, trial_id=1)

    winners = run_experiment(exp)

    assert _killed_while_training(cut)
    completion = winners["p"].completion
    assert completion["requested_trials"] == 10
    assert 1 <= completion["measured_trials"] < completion["requested_trials"]
    assert completion["measured_trials"] <= completion["finished_trials"]
    assert completion["finished_trials"] <= completion["requested_trials"]
    assert completion["incomplete"] is True
    assert completion["reason"] == "timeout"
    assert completion["timeout_scope"] == "phase"

    current = experiment(allow_incomplete_on_timeout=False)
    with pytest.raises(
        WinnerIntegrityError, match="records an incomplete result for skipped phase"
    ) as refused:
        _load_winner(
            current,
            current.phases[0],
            {},
            publication=_published_for_resume(current),
        )
    assert refused.value.remediation == (
        "Run from `p` (`--from-phase p`) to run it again in full, or set "
        "allow_incomplete_on_timeout: true to use the incomplete result."
    )


@pytest.mark.integration
def test_dropping_the_opt_in_continues_a_grid_partial_result_at_its_retry_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full grid cannot raise ``n_trials``, so a run at the same target without the opt-in
    reruns the interrupted cell in its own directory, keeps the finished one, and finishes.

    The accepted partial decision no longer governs once that run launches, so the opt-in
    restored later replays the complete winner instead of the stale boundary.
    """
    calls = tmp_path / "calls.log"
    release = tmp_path / "release"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, os, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        opener = os.environ["PHASESWEEP_TRIAL_ID"]
        with open({str(calls)!r}, "a") as log:
            log.write(opener + " " + os.environ["PHASESWEEP_TRIAL_DIR"] + "\\n")
        if opener != "0" and not Path({str(release)!r}).exists():
            time.sleep(30.0)
        Path(args.out).write_text(json.dumps({{"x": 1.0}}))
        print("x=1.0")
        """,
    )
    exp = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=1)},
        timeout_seconds_per_phase=4.0,
        allow_incomplete_on_timeout=True,
    )
    cut = _cut_by_phase_deadline(monkeypatch, trial_id=1)
    assert run_experiment(exp)["p"].completion["incomplete"] is True
    assert _killed_while_training(cut)
    assert phase_trials(exp)[1].user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "interrupted"
    release.touch()
    strict = exp.model_copy(
        update={"phases": [exp.phases[0].model_copy(update={"allow_incomplete_on_timeout": False})]}
    )

    completion = run_experiment(strict)["p"].completion

    assert (completion["incomplete"], completion["finished_trials"]) == (False, 2)
    first, interrupted, resumed = calls.read_text().splitlines()
    assert first.startswith("0 ") and interrupted.startswith("1 ")
    assert resumed == interrupted
    assert phase_study(exp).user_attrs[PHASE_DECISION_ATTR] is None
    assert run_experiment(exp)["p"].completion["incomplete"] is False
    assert len(calls.read_text().splitlines()) == 3


@pytest.mark.parametrize("allow_incomplete_on_timeout", [False, True])
@pytest.mark.integration
def test_timeout_that_interrupts_the_last_trial_leaves_the_phase_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allow_incomplete_on_timeout: bool,
) -> None:
    """A trial the phase deadline cancels is interrupted, not finished, so the phase is short of its target."""
    trainer = write_trial_zero_trainer(tmp_path, otherwise="time.sleep(30.0)")
    exp = make_experiment(
        experiment="phase_timeout_all_terminal",
        workdir=tmp_path / "runs",
        trainer=trainer,
        n_trials=2,
        timeout_seconds_per_phase=8.0,
        allow_incomplete_on_timeout=allow_incomplete_on_timeout,
        sampler=Sampler(type="random", seed=0),
    )
    cut = _cut_by_phase_deadline(monkeypatch, trial_id=1)

    if not allow_incomplete_on_timeout:
        with pytest.raises(TimeoutError, match=r"after 1/2 finished trials \(1 completed\)\."):
            run_experiment(exp)
        assert _killed_while_training(cut)
        return
    completion = run_experiment(exp)["p"].completion
    assert _killed_while_training(cut)
    assert completion["requested_trials"] == 2
    assert completion["measured_trials"] == 1
    assert completion["finished_trials"] == 1
    assert completion["incomplete"] is True


@pytest.mark.integration
def test_timeout_message_counts_an_out_of_bounds_trial_as_finished_not_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finished trial read x=1.0 above metric.max, so `status` lists it INFEASIBLE, not completed."""
    trainer = write_trial_zero_trainer(tmp_path, otherwise="time.sleep(30.0)")
    exp = make_experiment(
        experiment="phase_timeout_infeasible",
        workdir=tmp_path / "runs",
        trainer=trainer,
        metric=bounded_metric(max=0.5),
        n_trials=2,
        timeout_seconds_per_phase=8.0,
        sampler=Sampler(type="random", seed=0),
    )
    cut = _cut_by_phase_deadline(monkeypatch, trial_id=1)

    with pytest.raises(TimeoutError, match=r"after 1/2 finished trials \(0 completed\)\."):
        run_experiment(exp)
    assert _killed_while_training(cut)


@pytest.mark.integration
def test_timeout_winner_is_not_masked_by_consecutive_failure_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = write_trial_zero_trainer(tmp_path, otherwise="time.sleep(30.0)")
    exp = make_experiment(
        experiment="phase_timeout_allowed_abort_counter",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'timeout-counter.journal'}",
        trainer=trainer,
        n_trials=3,
        max_consecutive_failures=1,
        timeout_seconds_per_phase=8.0,
        allow_incomplete_on_timeout=True,
        sampler=Sampler(type="random", seed=7),
    )
    cut = _cut_by_phase_deadline(monkeypatch, trial_id=1)

    winners = run_experiment(exp)

    assert _killed_while_training(cut)
    assert winners["p"].trial_number == 0
    completion = winners["p"].completion
    assert completion["requested_trials"] == 3
    assert 1 <= completion["measured_trials"] < completion["requested_trials"]
    assert (
        completion["measured_trials"]
        <= completion["finished_trials"]
        < completion["requested_trials"]
    )
    assert completion["incomplete"] is True
    assert completion["reason"] == "timeout"
    assert completion["timeout_scope"] == "phase"
    study = addressed_phase_study(exp)
    deadline_trials = [
        trial
        for trial in study.trials
        if trial.user_attrs.get(TRIAL_OUTCOME_ATTR, {}).get("outcome") == "interrupted"
    ]
    assert len(deadline_trials) == 1
    assert _load_phase_policy_state(study, exp).abort is None
    assert _load_phase_policy_state(study, exp).consecutive_failures == 0


@pytest.mark.parametrize("clock_elapses", [True, False])
@pytest.mark.integration
def test_scheduler_deadline_decides_partial_winner_versus_failure_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock_elapses: bool
) -> None:
    """Only an elapsed clock lets a failure-aborted phase publish a partial winner.

    The failing trial exits on its own before its wallclock-capped subprocess
    timeout fires, so no per-trial cause sets ``deadline_exhausted``, and the
    same trial trips ``max_consecutive_failures``. When the phase clock also
    elapses while that trial is in flight, only the scheduler-level check can
    observe the deadline, and timeout precedence must still publish the earlier
    successful trial. With budget left, nothing is relabelled: the streak abort
    stands and the phase fails.
    """
    import phasesweep.engine.phase as phase_mod

    trainer = write_trial_zero_trainer(tmp_path, otherwise="sys.exit(1)")
    exp = make_experiment(
        experiment="phase_scheduler_deadline_with_abort",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'decision.journal'}",
        trainer=trainer,
        phases=[
            Phase(
                name="p",
                n_trials=3,
                max_consecutive_failures=1,
                timeout_seconds_per_phase=600.0,
                allow_incomplete_on_timeout=True,
                gpu_policy="none",
                allow_no_gpu_isolation=True,
                sampler=Sampler(type="tpe", seed=7, n_startup_trials=10),
                search_space={"x": IntParam(type="int", low=1, high=3)},
            ),
            Phase(
                name="child",
                inherits=["p"],
                n_trials=1,
                gpu_policy="none",
                allow_no_gpu_isolation=True,
                sampler=Sampler(type="random", seed=7),
                search_space={},
            ),
        ],
    )

    # Only the phase module's clock is virtualised: the real clock still bounds
    # Optuna's own timeout, GPU leases, and extraction, so no other code path
    # can attribute a deadline here.
    offset = _offset_clock(monkeypatch, phase_mod)
    real_launch_trial = phase_mod.launch_trial
    launched_trials: list[int] = []

    def launch_and_burn_the_budget(**kwargs: object) -> object:
        launched_trials.append(int(kwargs["trial_id"]))
        executed = real_launch_trial(**kwargs)
        if clock_elapses and kwargs["trial_id"] == 1:
            offset["seconds"] = 10_000.0
        return executed

    monkeypatch.setattr(phase_mod, "launch_trial", launch_and_burn_the_budget)

    if not clock_elapses:
        with pytest.raises(NoFeasibleTrialError, match="1 consecutive failed/infeasible trials"):
            run_experiment(exp)
        return

    real_select = phase_mod._select_phase_winner
    crashed = {"once": False}

    def crash_first_selection(*args: object, **kwargs: object):
        if not crashed["once"]:
            crashed["once"] = True
            raise RuntimeError("simulated crash after partial-timeout decision")
        return real_select(*args, **kwargs)

    monkeypatch.setattr(phase_mod, "_select_phase_winner", crash_first_selection)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_experiment(exp)

    study = addressed_phase_study(exp)
    assert study.user_attrs[PHASE_DECISION_ATTR]["decision"] == "accepted_partial_timeout"
    trial_count = len(study.trials)

    winners = run_experiment(exp)

    study = addressed_phase_study(exp)
    assert len(study.trials) == trial_count

    assert winners["p"].trial_number == 0
    completion = winners["p"].completion
    assert completion["requested_trials"] == 3
    assert completion["finished_trials"] == 2
    assert completion["measured_trials"] == 1
    assert completion["incomplete"] is True
    assert completion["reason"] == "timeout"
    assert completion["timeout_scope"] == "phase"

    # The child study now binds the parent's published winner. A third
    # identical run must still replay both studies without treating the
    # parent's accepted partial target as a top-up, and without launching a
    # trial.
    launch_count = len(launched_trials)
    replayed = run_experiment(exp)
    assert replayed["p"].trial_number == winners["p"].trial_number
    assert replayed["child"].trial_number == winners["child"].trial_number
    assert len(launched_trials) == launch_count


@pytest.mark.integration
def test_group_completed_after_partial_timeout_publishes_from_completing_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A group split across generations names the generation that ran its last member.

    The first run stops on its phase deadline after trial 4, so it publishes the
    only complete group, [0, 1, 2], while [3, 4, 5] still lacks trial 5. The
    enlarged rerun runs trial 5 in a new generation, and that group wins. Its
    winner cites trial 5 while retaining every member's execution identity.
    """
    import phasesweep.engine.phase as phase_mod

    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        trial = int(os.environ["PHASESWEEP_TRIAL_ID"])
        print(f"x={1.0 if trial < 3 else 0.5 if trial < 6 else 2.0}")
        """,
    )
    phase = Phase(
        name="p",
        n_trials=6,
        timeout_seconds_per_phase=600.0,
        allow_incomplete_on_timeout=True,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=9)},
        repeats=Repeats(key="seed", values=[0, 1, 2]),
    )
    exp = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    offset = _offset_clock(monkeypatch, phase_mod)
    real_after_trial = phase_mod._after_trial

    def deadline_between_trials_four_and_five(
        run: phase_mod._PhaseExecution, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> None:
        real_after_trial(run, study, trial)
        if trial.number == 4 and not offset["seconds"]:
            # The deadline passes before Optuna creates trial 5, which is where
            # its own timeout check stops the loop.
            offset["seconds"] = 10_000.0
            study.stop()

    monkeypatch.setattr(phase_mod, "_after_trial", deadline_between_trials_four_and_five)

    first = run_experiment(exp)["p"]
    assert first.completion["incomplete"] is True
    assert first.completion["finished_trials"] == 5
    assert first.trial_number == 2
    assert first.confound["ranked_groups"] == [[0, 1, 2]]

    enlarged = exp.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 9})]})
    second = run_experiment(enlarged)["p"]

    assert second.trial_number == 5
    assert second.metric == 0.5
    assert second.completion["incomplete"] is False
    assert second.confound["ranked_groups"] == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert second.repeats is not None
    members = second.repeats["members"]
    assert [member["trial_number"] for member in members] == [3, 4, 5]
    assert members[0]["generation_id"] == members[1]["generation_id"] == first.generation_id
    assert members[2]["generation_id"] == second.generation_id != first.generation_id
    assert read_status(enlarged)["publication_integrity"] == "ok"
    assert run_experiment(enlarged)["p"].repeats == second.repeats


@pytest.mark.integration
def test_refused_partial_timeout_consumes_simultaneous_failure_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raising the timeout must remain a valid retry after timeout wins a race."""
    import phasesweep.engine.phase as phase_mod

    trainer = write_trial_zero_trainer(tmp_path, otherwise="sys.exit(1)")
    exp = make_experiment(
        experiment="refused_partial_timeout_abort",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'refused.journal'}",
        trainer=trainer,
        n_trials=3,
        max_consecutive_failures=1,
        timeout_seconds_per_phase=600.0,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        sampler=Sampler(type="random", seed=7),
    )

    offset = _offset_clock(monkeypatch, phase_mod)
    real_launch_trial = phase_mod.launch_trial

    def launch_and_expire(**kwargs: object) -> object:
        executed = real_launch_trial(**kwargs)
        if kwargs["trial_id"] == 1:
            offset["seconds"] = 10_000.0
        return executed

    monkeypatch.setattr(phase_mod, "launch_trial", launch_and_expire)
    with pytest.raises(TimeoutError, match="timed out via phase guard after 2/3 finished trials"):
        run_experiment(exp)

    study = addressed_phase_study(exp)
    assert _load_phase_policy_state(study, exp).abort is None
    assert _load_phase_policy_state(study, exp).consecutive_failures == 0

    # With a fresh, larger budget the remaining attempt runs; no failure abort
    # is recorded to block it at phase startup.
    offset["seconds"] = 0.0
    # Overwrites the failing trainer at the same path the experiment already names.
    write_constant_trainer(tmp_path)
    monkeypatch.setattr(phase_mod, "launch_trial", real_launch_trial)
    winners = run_experiment(exp)
    assert winners["p"].metric == pytest.approx(0.5)


@pytest.mark.integration
def test_shutdown_during_objective_does_not_persist_fatal_phase_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An orchestrator signal is cancellation, not an objective implementation bug."""
    import phasesweep.engine.phase as phase_mod

    trainer = write_constant_trainer(tmp_path)
    exp = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'shutdown.journal'}",
        trainer=trainer,
        n_trials=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=1,
        sampler={"type": "random", "seed": 7},
    )
    real_launch_trial = phase_mod.launch_trial
    interrupted = {"once": False}

    def interrupt_first_launch(**kwargs: object) -> object:
        if not interrupted["once"]:
            interrupted["once"] = True
            report = ShutdownCleanupReport(
                signum=signal.SIGTERM,
                cleanup_confirmed=True,
                child_pgids=(),
            )
            raise PhaseSweepShutdown(signal.SIGTERM, report)
        return real_launch_trial(**kwargs)

    monkeypatch.setattr(phase_mod, "launch_trial", interrupt_first_launch)
    with pytest.raises(PhaseSweepShutdown) as exc_info:
        run_experiment(exp)

    assert exc_info.value.published_result_committed is False

    study = addressed_phase_study(exp)
    assert _load_phase_policy_state(study, exp).abort is None
    assert study.trials[0].user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "interrupted"

    winners = run_experiment(exp)
    assert winners["p"].metric == pytest.approx(0.5)
    study = addressed_phase_study(exp)
    assert _load_phase_policy_state(study, exp).abort is None


@pytest.mark.parametrize("lease_timeout", [True, False])
def test_gpu_lease_timeout_type_decides_partial_winner_versus_fatal_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lease_timeout: bool
) -> None:
    """Only ``GpuLeaseTimeoutError`` may relabel a lease wait as wallclock exhaustion.

    Phase attribution narrows on the dedicated subclass. A plain
    ``TimeoutError`` escaping the lock layer is an infrastructure failure: it
    must surface as a fatal abort, never let ``allow_incomplete_on_timeout``
    publish a partial winner off broken infrastructure.
    """
    import contextlib

    import phasesweep.engine.phase as phase_mod
    from phasesweep.runtime.gpu import GpuAssignment, GpuLeaseTimeoutError

    trainer = write_constant_trainer(tmp_path, value=1.0)
    exp = make_experiment(
        experiment="gpu_lease_timeout_attribution",
        workdir=tmp_path / "runs",
        trainer=trainer,
        n_trials=3,
        max_consecutive_failures=1,
        timeout_seconds_per_phase=600.0,
        allow_incomplete_on_timeout=True,
        sampler=Sampler(type="random", seed=0),
    )

    exc_type = GpuLeaseTimeoutError if lease_timeout else TimeoutError

    class _FailingSecondLeasePool:
        def __init__(self) -> None:
            self.calls = 0

        def cancel_waiters(self) -> None:
            pass

        @contextlib.contextmanager
        def acquire(self, *, deadline: float | None = None):
            self.calls += 1
            if self.calls > 1:
                raise exc_type("GPU lease wait exhausted")
            yield GpuAssignment(visible_devices=None, lease_fds=())

    monkeypatch.setattr(
        phase_mod.GpuPool, "create", classmethod(lambda cls, **kwargs: _FailingSecondLeasePool())
    )

    if not lease_timeout:
        with pytest.raises(TimeoutError, match="GPU lease wait exhausted"):
            run_experiment(exp)
        return

    winners = run_experiment(exp)

    assert winners["p"].trial_number == 0
    completion = winners["p"].completion
    assert completion["incomplete"] is True
    assert completion["reason"] == "timeout"


def test_extraction_past_deadline_fails_the_trial(tmp_path: Path) -> None:
    """A successful trainer whose evidence lands past the deadline cannot count.

    ``timeout_seconds_per_phase``/``timeout_seconds_per_run`` bound the whole
    trial, extraction included, so a run cannot exceed both configured limits
    and still publish a complete winner.
    """
    experiment = make_experiment(workdir=tmp_path)
    (tmp_path / "r.json").write_text('{"x": 1.0}')
    executed = _executed_trial(
        tmp_path,
        ProcessResult(
            return_code=0,
            timed_out=False,
            pid=123,
            duration_seconds=0.1,
        ),
    )

    result = extract_trial_result(
        experiment=experiment,
        executed=executed,
        deadline=time.monotonic() - 1.0,
    )

    assert result.metric is None
    assert result.failure_reason is not None
    assert "wallclock deadline exceeded" in result.failure_reason
    assert result.deadline_exhausted is True


@pytest.mark.parametrize(("read_seconds", "position"), [(1.0, 400), (60.0, None)])
def test_slow_wandb_position_read_never_costs_an_accepted_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_seconds: float, position: int | None
) -> None:
    """A W&B objective captured in time is accepted however long its history read runs.

    The summary lands at 100 against a deadline of 150. The advisory history
    read runs only after acceptance, so one that outlives the deadline records
    no position instead of spending the budget acceptance needed.
    """
    from types import SimpleNamespace

    public = pytest.importorskip("wandb.apis.public")
    from phasesweep.evidence import wandb as wandb_evidence
    from phasesweep.evidence.models import WandbExtractor

    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    class Run:
        state = "finished"
        summary_metrics = {"eval/loss": 0.2, "_step": 1}
        history_keys = {
            "lastStep": 1,
            "keys": {key: {"typeCounts": [{"count": 2}]} for key in ("eval/loss", "eval/step")},
        }

        def load(self, force: bool = False) -> None:
            pass

        def history(self, keys: list[str], samples: int, pandas: bool) -> list[dict]:
            clock[0] += read_seconds
            return [{"_step": 1, "eval/loss": 0.2, "eval/step": 400}]

    monkeypatch.setattr(public, "Api", lambda **_: SimpleNamespace(run=lambda path: Run()))

    def in_process_worker(request, _worker_path, _backend, *, deadline, **_):
        # The supervised worker, run in-process; the parent stops it at its deadline.
        request = dict(request)
        if request.pop("task") == "summary":
            response = {
                "status": "summary",
                "capture": wandb_evidence._poll_wandb_summary(**request),
            }
        else:
            response = {
                "status": "position",
                "value": wandb_evidence._locate_wandb_position(**request),
            }
        return SimpleNamespace(timed_out=clock[0] >= deadline), response, None

    monkeypatch.setattr(wandb_evidence, "run_worker", in_process_worker)
    objective = WandbExtractor(
        type="wandb", entity="e", project="p", metric_key="eval/loss", evaluation_axis="eval/step"
    )
    experiment = make_experiment(workdir=tmp_path, metric=Metric(extractor=objective))
    executed = _executed_trial(
        tmp_path, ProcessResult(return_code=0, timed_out=False, pid=123, duration_seconds=0.1)
    )

    result = extract_trial_result(experiment=experiment, executed=executed, deadline=150.0)

    assert (result.metric, result.failure_reason, result.deadline_exhausted) == (0.2, None, False)
    assert result.objective_provenance is not None
    assert result.objective_provenance["source"]["evaluation"] == {
        "progress": {"axis": "eval/step", "value": position}
    }


@pytest.mark.parametrize(
    ("capped_by_deadline", "timed_out", "deadline_elapsed", "expected"),
    [
        pytest.param(True, True, False, True, id="killed-at-the-deadline-cap"),
        pytest.param(False, True, False, False, id="killed-at-its-own-timeout"),
        pytest.param(True, False, False, False, id="capped-but-not-killed"),
        # An elapsed clock is not causal when the trainer already failed.
        pytest.param(False, False, True, False, id="failed-before-the-deadline-elapsed"),
    ],
)
def test_trainer_timeout_attribution_follows_wallclock_cap(
    tmp_path: Path,
    capped_by_deadline: bool,
    timed_out: bool,
    deadline_elapsed: bool,
    expected: bool,
) -> None:
    """A killed trainer is deadline-attributed only when its cap was the deadline."""
    experiment = make_experiment(workdir=tmp_path)
    failure = "timed out after 1.0s" if timed_out else "trainer failed"
    executed = _executed_trial(
        tmp_path,
        ProcessResult(
            return_code=1,
            timed_out=timed_out,
            pid=123,
            duration_seconds=0.1,
            failure_reason=failure,
            timeout_capped_by_wallclock=capped_by_deadline,
        ),
    )

    result = extract_trial_result(
        experiment=experiment,
        executed=executed,
        deadline=time.monotonic() - 1.0 if deadline_elapsed else None,
    )

    assert result.failure_reason == failure
    assert result.deadline_exhausted is expected


def test_elapsed_phase_clock_does_not_relabel_completed_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal ordinary failure stays NoFeasible after the phase clock advances."""
    import phasesweep.engine.phase as phase_mod

    real_now = time.monotonic()
    # Deadline creation and both prelaunch checks stay in budget. The next
    # observation occurs after the ordinary trainer failure is terminal.
    calls = iter([real_now, real_now, real_now, real_now + 1_000.0])
    monkeypatch.setattr(
        phase_mod,
        "time",
        types.SimpleNamespace(
            monotonic=lambda: next(calls, real_now + 1_000.0),
            sleep=lambda _seconds: None,
        ),
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trial_command="false {overrides}",
        n_trials=1,
        max_consecutive_failures=10,
        timeout_seconds_per_phase=100.0,
    )

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)


def test_unrelated_launch_timeout_is_not_relabelled_as_phase_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only GPU-lease timeout is deadline policy; launch timeouts stay fatal."""
    storage = f"journal:///{tmp_path / 'timeout-cause.journal'}"
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=storage,
        n_trials=1,
        gpu_policy="none",
        timeout_seconds_per_phase=100.0,
    )

    def unrelated_timeout(**_kwargs: object) -> None:
        raise TimeoutError("injected non-deadline launch timeout")

    monkeypatch.setattr("phasesweep.engine.phase.launch_trial", unrelated_timeout)

    with pytest.raises(TimeoutError, match="injected non-deadline launch timeout"):
        run_experiment(experiment)

    study = optuna.load_study(study_name=study_name(experiment), storage=_resolve_storage(storage))
    abort = _load_phase_policy_state(study, experiment).abort
    assert abort is not None
    assert abort["policy"] == "unexpected_objective_exception"


@pytest.mark.integration
def test_slow_extraction_cannot_publish_complete_past_phase_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quick trainer with slow extraction times out and publishes nothing.

    The trainer finishes inside the phase budget but its evidence read outlasts it. The
    run must report a timeout rather than publish a complete winner, and must
    return within 20s of starting.
    """
    trainer = write_trainer(tmp_path, "print('x=1.0')")
    exp = make_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        n_trials=1,
        timeout_seconds_per_phase=60.0,
    )
    read_under = _evidence_read_outlasts_the_deadline(monkeypatch)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        run_experiment(exp)
    elapsed = time.monotonic() - started

    assert elapsed < 20.0
    assert len(read_under) == 1 and read_under[0] is not None
    assert not _last_successful_generation_path(exp).exists()


@pytest.mark.integration
def test_a_deadline_during_a_finished_trainers_evidence_read_keeps_its_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase deadline that cuts the evidence read of a trainer that exited 0 stops the run as a timeout with the trial pending, and the trainer never runs again."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=0)

    def phase(timeout: float) -> Phase:
        return Phase(
            name="p",
            n_trials=1,
            timeout_seconds_per_phase=timeout,
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=0, high=10)},
        )

    read_under = _evidence_read_outlasts_the_deadline(monkeypatch)
    short = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(3.0)])
    with pytest.raises(TimeoutError, match="while reading the evidence of trial 0, which finished"):
        run_experiment(short)
    assert len(read_under) == 1 and read_under[0] is not None
    assert len(calls.read_text().splitlines()) == 1

    roomy = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(60.0)])
    winners = run_experiment(roomy)
    assert winners["p"].trial_number == 0
    assert [t.state.name for t in phase_trials(roomy)] == ["COMPLETE"]
    assert len(calls.read_text().splitlines()) == 1


@pytest.mark.parametrize("persistent", [False, True], ids=["memory", "persistent"])
@pytest.mark.parametrize("scope", ["phase", "run"])
def test_timeout_remedy_matches_storage_and_budget(
    tmp_path: Path, scope: str, persistent: bool
) -> None:
    """A deadline names its budget and promises resume only when results persist."""
    from phasesweep.engine.errors import phase_timeout
    from phasesweep.mcp.runner import _terminal_failure_payload

    experiment = make_experiment(persistent=tmp_path if persistent else None)
    assert experiment.persistent is persistent
    error = phase_timeout("budget exhausted", scope=scope, experiment=experiment)
    remedy = error.remediation
    assert remedy is not None
    key = "timeout_seconds_per_run" if scope == "run" else "timeout_seconds_per_phase"
    assert f"Raise {key}" in remedy
    assert ("completed trials are kept" in remedy) is persistent
    assert ("storage: null keeps no completed trials" in remedy) is not persistent
    failure = _terminal_failure_payload(
        error, run_id="r0", stage="execution", cleanup_confirmed=True
    )
    assert failure["code"] == "timeout"
    assert failure["remediation"].startswith(f"Ask the operator: {remedy} ")


@pytest.mark.integration
def test_a_per_trial_timeout_abort_advises_the_raised_timeout_that_continues_the_study(
    tmp_path: Path,
) -> None:
    """The supervisor's recorded timeout leads the abort advice, and following it continues the study with its trials kept."""
    release = tmp_path / "release"
    trainer = write_trainer(
        tmp_path,
        f"""
        import argparse, json, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        if not Path({str(release)!r}).exists():
            time.sleep(30.0)
        with open(args.out, "w") as f:
            json.dump({{"x": 1.0}}, f)
        print("x=1.0")
        """,
    )

    def phase(n_trials: int, timeout: float) -> Phase:
        return Phase(
            name="p",
            n_trials=n_trials,
            max_consecutive_failures=2,
            timeout_seconds_per_trial=timeout,
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=0, high=10)},
        )

    short = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(2, 0.5)])
    with pytest.raises(NoFeasibleTrialError) as aborted:
        run_experiment(short)
    message = _operational_error_text(aborted.value)
    assert (
        "Raise phases[p].timeout_seconds_per_trial for the timed-out trials and fix any other "
        "cause, then raise phases[p].n_trials"
    ) in message
    assert "new `name`" not in message

    # The trainer now fits the raised timeout.
    release.touch()
    raised = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(4, 5.0)])
    run_experiment(raised)
    assert [trial.state.name for trial in phase_trials(raised, "p")] == [
        "FAIL",
        "FAIL",
        "COMPLETE",
        "COMPLETE",
    ]
