"""Phase/run wallclock timeouts: deadline attribution, partial-winner-versus-abort precedence, and the extraction/launch deadline boundary."""

from __future__ import annotations

import importlib
import time
from dataclasses import replace
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    WinnerIntegrityError,
)
from phasesweep.engine.paths import _last_successful_generation_path
from phasesweep.engine.publication import usable_publication
from phasesweep.engine.resume import _load_winner
from phasesweep.engine.state import (
    FAILURE_REASON_ATTR,
    PHASE_DECISION_ATTR,
    TRIAL_OUTCOME_ATTR,
    Winner,
)
from phasesweep.engine.trial import ExecutedTrial, extract_trial_result
from phasesweep.evidence.evaluation import TrialContext
from phasesweep.evidence.models import ObjectiveExtractor, compile_wandb_query
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import ProcessResult
from tests.conftest import (
    ClockFactory,
    addressed_phase_study,
    announce_start,
    count_launches,
    cut_trial_at_phase_deadline,
    invoke_cli,
    killed_while_training,
    make_experiment,
    make_trial_context,
    parent_child_experiment,
    phase_study,
    phase_trials,
    read_status,
    write_experiment_config,
    write_flaky_trainer,
    write_launching_trainer,
    write_trainer,
    write_trial_zero_trainer,
    write_xy_trainer,
)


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


def _evidence_read_outlasts_the_deadline(
    monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
) -> list[float | None]:
    """Make the first evidence read outlast the phase deadline, without waiting it out.

    Before the read starts, the clock of the phase loop, the trial's extraction and the
    evidence reader jumps past every deadline, as a read that slow would leave it; the real
    reader's own deadline check then refuses it. The trainer before it ran on the real clock,
    and a later run in the test gets a whole budget on the shifted one.

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores the patched evidence reader.
    :param ClockFactory manual_clock: Factory for clock shared by phase, trial and evidence reader.
    :return list[float | None]: Filled with the deadline the slowed read was given.
    """
    import phasesweep.engine.phase as phase_mod
    import phasesweep.engine.trial as trial_mod
    import phasesweep.evidence.evaluation as evaluation_mod

    clock = manual_clock(phase_mod, trial_mod, evaluation_mod, base="real", sleep="noop")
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
            clock.now = 10_000.0
        return real_extractor(ctx, cfg, deadline=deadline, provenance=provenance)

    monkeypatch.setattr(trial_mod, "run_extractor", slow_once)
    return read_under


def _executed_trial(tmp_path: Path, process: ProcessResult) -> ExecutedTrial:
    """Attach the standard trial context to a process result for extraction checks."""
    return ExecutedTrial(
        ctx=replace(
            make_trial_context(tmp_path),
            overrides_sha256="0" * 64,
        ),
        process=process,
    )


@pytest.mark.integration
@pytest.mark.parametrize("guard", ["phase", "run"], ids=["phase-guard", "run-guard"])
def test_wallclock_timeout_refuses_incomplete_winner(tmp_path: Path, guard: str) -> None:
    """A phase or run wallclock timeout must not bless the best partial trial by default."""
    exp = _sleeping_score_experiment(
        tmp_path,
        experiment=f"{guard}_timeout",
        **{f"timeout_seconds_per_{guard}": 0.2},
    )

    with pytest.raises(PhaseTimeoutError) as stopped:
        run_experiment(exp)
    assert str(stopped.value) == (
        f"Phase 'p' reached timeout_seconds_per_{guard}=0.2 before it finished a trial in this run."
    )
    assert stopped.value.remediation == f"Raise `timeout_seconds_per_{guard}`."


@pytest.mark.integration
def test_a_budget_in_which_no_trial_finished_is_raised_rather_than_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deadline cuts trial 1 after trial 0 finished, so a rerun continues the phase and an agent may launch it. The rerun is cut in the same trial and finishes none, as every later one would, so the CLI and MCP then name the budget to raise."""
    started = tmp_path / "started"
    trainer = write_trial_zero_trainer(
        tmp_path, otherwise=f"{announce_start(started)}; time.sleep(30.0)"
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=3,
        timeout_seconds_per_phase=600.0,
        sampler=Sampler(type="random", seed=0),
    )

    def cut_run(trial_id: int) -> PhaseTimeoutError:
        cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=trial_id, started=started)
        with pytest.raises(PhaseTimeoutError) as stopped:
            run_experiment(experiment)
        assert killed_while_training(cut)
        started.unlink()
        return stopped.value

    def over_mcp(error: PhaseTimeoutError) -> tuple[object, object]:
        failure = terminal_failure_payload(
            error, run_id="r0", stage="execution", cleanup_confirmed=True
        )
        return failure["remediation"], failure["retryable"]

    reached = "Phase 'p' reached timeout_seconds_per_phase=600"
    first = cut_run(1)
    continues = f"{reached} after 1 of 3 trials. A rerun continues it with a fresh budget."
    assert (str(first), first.remediation) == (continues, None)
    assert over_mcp(first) == (continues, True)

    second = cut_run(2)
    unfinished = f"{reached} before it finished a trial in this run."
    assert (str(second), second.remediation) == (unfinished, "Raise `timeout_seconds_per_phase`.")
    assert over_mcp(second) == (
        f"{unfinished} Ask the user to raise `timeout_seconds_per_phase`.",
        False,
    )


@pytest.mark.parametrize(
    ("scope", "ending"),
    [
        ("run", "after 1 of 2 trials. A rerun continues it with a fresh budget."),
        ("phase", "before it finished a trial in this run."),
    ],
)
@pytest.mark.integration
def test_what_an_earlier_phase_trained_counts_on_the_runs_budget_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, ending: str
) -> None:
    """The parent trains in this run, then the child takes its result and is cut in its one own trial. A rerun has the parent's share of the run's budget left for that trial, but no more of the child's own budget."""
    trainer, _launches = write_xy_trainer(tmp_path, hold_y=1.0)
    child: JsonObject = {
        "n_trials": 2,
        "search_space": {"y": {"type": "categorical", "choices": [0, 1]}},
    }
    if scope == "phase":
        child["timeout_seconds_per_phase"] = 600.0
    experiment = parent_child_experiment(tmp_path, trainer, child=child)
    if scope == "run":
        experiment = experiment.model_copy(update={"timeout_seconds_per_run": 600.0})
    cut = cut_trial_at_phase_deadline(monkeypatch, started=tmp_path / "started")

    with pytest.raises(PhaseTimeoutError) as stopped:
        run_experiment(experiment)

    assert killed_while_training(cut)
    assert str(stopped.value) == f"Phase 'c' reached timeout_seconds_per_{scope}=600 {ending}"


@pytest.mark.integration
def test_a_run_budget_spent_between_phases_counts_only_what_this_run_trained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
) -> None:
    """The run's budget ends with the parent. The run that trained the parent is continued by a rerun, and one that only replayed it got nowhere."""
    run_module = importlib.import_module("phasesweep.engine.run")
    trainer, launches = write_xy_trainer(tmp_path)
    experiment = parent_child_experiment(tmp_path, trainer).model_copy(
        update={"timeout_seconds_per_run": 600.0}
    )
    clock = manual_clock(run_module, base="real", sleep="noop")
    run_phase = run_module._run_phase

    def outlast_the_budget(*args: object, **kwargs: object) -> Winner:
        winner = run_phase(*args, **kwargs)
        clock.now += 10_000.0
        return winner

    monkeypatch.setattr(run_module, "_run_phase", outlast_the_budget)
    for ending in (
        "before it started. A rerun continues it with a fresh budget.",
        "before it finished a trial in this run.",
    ):
        with pytest.raises(PhaseTimeoutError) as stopped:
            run_experiment(experiment)
        assert str(stopped.value) == f"Phase 'c' reached timeout_seconds_per_run=600 {ending}"
    assert count_launches(launches) == 3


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
    with pytest.raises(TimeoutError, match=r"reached timeout_seconds_per_phase=0\.05 before it "):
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
    started = tmp_path / "started"
    trainer = write_trial_zero_trainer(
        tmp_path, otherwise=f"{announce_start(started)}; time.sleep(30.0)"
    )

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
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)

    winners = run_experiment(exp)

    assert killed_while_training(cut)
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
        WinnerIntegrityError, match="Skipped phase 'p' has an incomplete result"
    ) as refused:
        _load_winner(
            current,
            current.phases[0],
            {},
            publication=usable_publication(current),
            studies=None,
        )
    assert refused.value.remediation == (
        "Run with `--from-phase p`; with `storage: null` it trains again."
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
    started = tmp_path / "started"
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
            {announce_start(started)}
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
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    assert run_experiment(exp)["p"].completion["incomplete"] is True
    assert killed_while_training(cut)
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
    started = tmp_path / "started"
    trainer = write_trial_zero_trainer(
        tmp_path, otherwise=f"{announce_start(started)}; time.sleep(30.0)"
    )
    exp = make_experiment(
        experiment="phase_timeout_all_terminal",
        workdir=tmp_path / "runs",
        trainer=trainer,
        n_trials=2,
        timeout_seconds_per_phase=8.0,
        allow_incomplete_on_timeout=allow_incomplete_on_timeout,
        sampler=Sampler(type="random", seed=0),
    )
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)

    if not allow_incomplete_on_timeout:
        with pytest.raises(
            TimeoutError,
            match=r"after 1 of 2 trials\. storage: null keeps no completed trials between runs\.$",
        ):
            run_experiment(exp)
        assert killed_while_training(cut)
        return
    completion = run_experiment(exp)["p"].completion
    assert killed_while_training(cut)
    assert completion["requested_trials"] == 2
    assert completion["measured_trials"] == 1
    assert completion["finished_trials"] == 1
    assert completion["incomplete"] is True


@pytest.mark.integration
def test_a_deadline_before_any_result_accepts_nothing_and_the_rerun_finishes_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The opt-in accepts an incomplete phase that has a winner. A deadline that cuts the first trial leaves none, so the run stops as a timeout, and a run whose trials fit the budget then trains the whole phase."""
    trainer, launches = write_xy_trainer(tmp_path, hold_x=4.0)
    limits: JsonObject = {"timeout_seconds_per_phase": 8.0, "allow_incomplete_on_timeout": True}
    experiment = parent_child_experiment(tmp_path, trainer, parent=limits, parent_only=True)
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=0, started=tmp_path / "started")

    with pytest.raises(PhaseTimeoutError) as stopped:
        run_experiment(experiment)
    assert str(stopped.value) == (
        "Phase 'p' reached timeout_seconds_per_phase=8 before it finished a trial in this run."
    )
    assert killed_while_training(cut)

    completion = run_experiment(experiment)["p"].completion
    assert (completion["finished_trials"], completion["incomplete"]) == (3, False)
    assert count_launches(launches) == 1 + 3


@pytest.mark.parametrize("change", ["bound", "gate"])
@pytest.mark.integration
def test_a_partial_result_no_trial_can_win_any_more_lets_the_phase_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A partial result was accepted with one of two cells measured. Once a new bound, or a new gate that has the trial read again, rejects that trial, the same target trains the other cell instead of failing on the accepted result every time. Undoing the change keeps both cells."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 2:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 5 if launch == 1 else 1}}))
        """,
    )

    def experiment(*, changed: bool) -> Experiment:
        parent: JsonObject = {
            "n_trials": 2,
            "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
            "timeout_seconds_per_phase": 90.0 if changed else 60.0,
            "allow_incomplete_on_timeout": True,
        }
        if changed and change == "gate":
            parent["gates"] = [
                {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 3}
            ]
        built = parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)
        if not changed or change == "gate":
            return built
        return built.model_copy(update={"metric": built.metric.model_copy(update={"max": 3})})

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    assert run_experiment(experiment(changed=False))["p"].completion["incomplete"] is True
    assert killed_while_training(cut)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(changed=True))
    preview = invoke_cli(["run", str(config), "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert ("launch 1 trial" if change == "bound" else "would launch 0 to ") in preview.output

    winner = run_experiment(experiment(changed=True))["p"]

    assert (winner.metric, winner.completion["incomplete"]) == (1.0, False)
    undone = run_experiment(experiment(changed=False))["p"]
    assert (undone.metric, undone.completion["incomplete"]) == (1.0, False)
    assert count_launches(launches) == 3


@pytest.mark.parametrize("change", ["gate", "bound"])
def test_the_dry_run_leaves_open_what_a_partial_result_launches_once_nothing_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A partial result was accepted with six of eight trials measured. A new gate then fails one member of each repeat group, or a new metric key scores it out of bounds. Neither reaches the failure limit, and nothing is left to win, so the run trains the other two trials and the dry run says it may."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 7:
            {announce_start(started)}
            time.sleep(60)
        loss = 5 if launch < 7 and "--seed=1" in _ else 1
        out.write_text(json.dumps({{"loss": loss, "loss2": loss}}))
        """,
    )

    def experiment(*, changed: bool) -> Experiment:
        parent: JsonObject = {
            "n_trials": 8,
            "search_space": {"x": {"type": "categorical", "choices": [1, 2, 3, 4]}},
            "repeats": {"key": "seed", "values": [1, 2]},
            "timeout_seconds_per_phase": 90.0 if changed else 60.0,
            "allow_incomplete_on_timeout": True,
        }
        if changed and change == "gate":
            parent["gates"] = [
                {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 3}
            ]
        key = "loss2" if changed and change == "bound" else "loss"
        built = parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True, key=key)
        ceiling = 3 if key == "loss2" else None
        return built.model_copy(update={"metric": built.metric.model_copy(update={"max": ceiling})})

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=6, started=started)
    assert run_experiment(experiment(changed=False))["p"].completion["incomplete"] is True
    assert killed_while_training(cut)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(changed=True))

    preview = invoke_cli(["run", str(config), "--dry-run"])

    assert preview.exit_code == 0, preview.output
    shown = " ".join(preview.output.split())
    assert "would launch 0 to 2 trials, depending on the re-read results" in shown
    winner = run_experiment(experiment(changed=True))["p"]
    assert (winner.metric, winner.completion["incomplete"]) == (1, False)
    assert count_launches(launches) == 7 + 2


def test_a_gate_that_fails_a_cut_phase_records_its_abort_on_the_failed_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new gate fails the one measured trial, which reaches the failure limit, and the trial the deadline cut comes after it. The run stops at the limit, launches nothing and leaves a study that a raised limit continues."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 2:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 5 if launch == 1 else 1}}))
        """,
    )
    gate: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 3}

    def experiment(limit: int, *gates: JsonObject) -> Experiment:
        parent: JsonObject = {
            "n_trials": 2,
            "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
            "timeout_seconds_per_phase": 60.0,
            "allow_incomplete_on_timeout": True,
            "max_consecutive_failures": limit,
            "gates": list(gates),
        }
        return parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    run_experiment(experiment(1))
    assert killed_while_training(cut)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(1, gate))
    preview = invoke_cli(["run", str(config), "--dry-run"])
    assert (
        "nothing to run if the re-read leaves a usable winner, accepted a partial result at 1 of 2 "
        "trials"
    ) in " ".join(preview.output.split())
    assert "would launch 0 trials" in preview.output
    for dry_run in (False, True, False):
        with pytest.raises(PhaseAbortRefusedError, match="max_consecutive_failures=1"):
            run_experiment(experiment(1, gate), dry_run=dry_run)
    assert count_launches(launches) == 2

    assert run_experiment(experiment(2, gate))["p"].metric == 1.0
    assert count_launches(launches) == 3


@pytest.mark.parametrize("clock_elapses", [True, False])
@pytest.mark.integration
def test_scheduler_deadline_decides_partial_winner_versus_failure_abort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manual_clock: ClockFactory,
    clock_elapses: bool,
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
    clock = manual_clock(phase_mod, base="real", sleep="noop")
    real_launch_trial = phase_mod.launch_trial
    launched_trials: list[int] = []

    def launch_and_burn_the_budget(**kwargs: object) -> object:
        launched_trials.append(int(kwargs["trial_id"]))
        executed = real_launch_trial(**kwargs)
        if clock_elapses and kwargs["trial_id"] == 1:
            clock.now = 10_000.0
        return executed

    monkeypatch.setattr(phase_mod, "launch_trial", launch_and_burn_the_budget)

    if not clock_elapses:
        with pytest.raises(NoFeasibleTrialError, match="1 trial failed or was outside the bounds"):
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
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

    clock = manual_clock(phase_mod, base="real", sleep="noop")
    real_after_trial = phase_mod._after_trial

    def deadline_between_trials_four_and_five(
        run: phase_mod._PhaseExecution, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> None:
        real_after_trial(run, study, trial)
        if trial.number == 4 and not clock.now:
            # The deadline passes before Optuna creates trial 5, which is where
            # its own timeout check stops the loop.
            clock.now = 10_000.0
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


@pytest.mark.parametrize(("read_seconds", "position"), [(1.0, 400), (60.0, None)])
def test_slow_wandb_position_read_never_costs_an_accepted_trial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manual_clock: ClockFactory,
    read_seconds: float,
    position: int | None,
) -> None:
    """A W&B objective captured in time is accepted however long its history read runs.

    The summary lands at 100 against a deadline of 150. The advisory history
    read runs only after acceptance, so one that outlives the deadline records
    no position instead of spending the budget acceptance needed.
    """
    from types import SimpleNamespace

    public = pytest.importorskip("wandb.apis.public")
    from phasesweep.engine import trial as trial_ops
    from phasesweep.evidence import evaluation
    from phasesweep.evidence import wandb as wandb_evidence
    from phasesweep.evidence.models import WandbExtractor

    clock = manual_clock(trial_ops, evaluation, wandb_evidence, now=100.0)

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
            clock.now += read_seconds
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
        return SimpleNamespace(return_code=0, timed_out=clock.now >= deadline), response, None

    monkeypatch.setattr(wandb_evidence, "run_worker", in_process_worker)
    objective = WandbExtractor(
        type="wandb", entity="e", project="p", metric_key="eval/loss", evaluation_axis="eval/step"
    )
    experiment = make_experiment(workdir=tmp_path, metric=Metric(extractor=objective))
    executed = _executed_trial(
        tmp_path, ProcessResult(return_code=0, timed_out=False, pid=123, duration_seconds=0.1)
    )
    executed = replace(
        executed, ctx=replace(executed.ctx, wandb_query=compile_wandb_query(experiment, []))
    )

    result = extract_trial_result(experiment=experiment, executed=executed, deadline=150.0)

    assert (result.metric, result.failure_reason, result.deadline_exhausted) == (0.2, None, False)
    assert result.objective_provenance is not None
    assert result.objective_provenance["source"]["evaluation"] == {
        "progress": {"axis": "eval/step", "value": position}
    }


@pytest.mark.integration
def test_slow_extraction_cannot_publish_complete_past_phase_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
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
    read_under = _evidence_read_outlasts_the_deadline(monkeypatch, manual_clock)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        run_experiment(exp)
    elapsed = time.monotonic() - started

    assert elapsed < 20.0
    assert len(read_under) == 1 and read_under[0] is not None
    assert not _last_successful_generation_path(exp).exists()


@pytest.mark.integration
def test_a_deadline_during_a_finished_trainers_evidence_read_keeps_its_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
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

    read_under = _evidence_read_outlasts_the_deadline(monkeypatch, manual_clock)
    short = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(3.0)])
    with pytest.raises(TimeoutError, match="while reading the result of trial 0, which finished"):
        run_experiment(short)
    assert len(read_under) == 1 and read_under[0] is not None
    assert len(calls.read_text().splitlines()) == 1

    roomy = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(60.0)])
    winners = run_experiment(roomy)
    assert winners["p"].trial_number == 0
    assert [t.state.name for t in phase_trials(roomy)] == ["COMPLETE"]
    assert len(calls.read_text().splitlines()) == 1


@pytest.mark.integration
def test_a_raised_per_trial_timeout_continues_a_study_its_timeouts_stopped(tmp_path: Path) -> None:
    """Each trial records the timeout that ended it, and a raised timeout with the named target continues the study with its trials kept."""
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
    with pytest.raises(NoFeasibleTrialError) as refused:
        run_experiment(short)
    assert str(refused.value).endswith(
        " Every failed trial was stopped by timeout_seconds_per_trial. "
        "It runs again once phases[p].n_trials is at least 3."
    )
    reasons = {trial.user_attrs[FAILURE_REASON_ATTR] for trial in phase_trials(short)}
    assert reasons == {"timeout after 0.5s"}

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
