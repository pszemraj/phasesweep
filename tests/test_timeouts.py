"""Phase/run wallclock timeouts: deadline attribution, partial-winner-versus-abort precedence, and the extraction/launch deadline boundary."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import FloatParam, IntParam, Repeats, Sampler, SearchParam
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    WinnerIntegrityError,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FAILURE_REASON_ATTR,
    PHASE_DECISION_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_attempt_dir,
)
from phasesweep.engine.trial import ExecutedTrial, extract_trial_result
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.evaluation import TrialContext
from phasesweep.evidence.models import ObjectiveExtractor, compile_wandb_query
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import ProcessResult, read_attempt_lifecycle
from tests.conftest import (
    ClockFactory,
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

    def retryable(error: PhaseTimeoutError) -> object:
        return terminal_failure_payload(
            error, run_id="r0", stage="execution", cleanup_confirmed=True
        )["retryable"]

    first = cut_run(1)
    assert "after 1 of 3 trials. A rerun continues it" in str(first)
    assert (first.remediation, retryable(first)) == (None, True)

    second = cut_run(2)
    assert "before it finished a trial in this run" in str(second)
    assert second.remediation == "Raise `timeout_seconds_per_phase`."
    assert retryable(second) is False


@pytest.mark.parametrize(
    ("scope", "progress"),
    [("run", "after 1 of 2 trials"), ("phase", "before it finished a trial in this run")],
)
@pytest.mark.integration
def test_what_an_earlier_phase_trained_counts_on_the_runs_budget_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, progress: str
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
    assert f"'c' reached timeout_seconds_per_{scope}=600 {progress}" in str(stopped.value)


@pytest.mark.integration
def test_incomplete_timeout_winner_is_accepted_only_under_current_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An opted-in timeout passes its incomplete winner to the next phase; a ``--from-phase`` run without the opt-in refuses to build on it."""
    started = tmp_path / "started"
    trainer = write_trial_zero_trainer(
        tmp_path, otherwise=f"{announce_start(started)}; time.sleep(30.0)"
    )

    def experiment(*, opted_in: bool) -> Experiment:
        parent = Phase(
            name="p",
            n_trials=10,
            timeout_seconds_per_phase=600.0,
            allow_incomplete_on_timeout=opted_in,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=0, high=10)},
        )
        child = Phase(
            name="c",
            inherits=["p"],
            n_trials=1,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={"y": IntParam(type="int", low=0, high=10)},
        )
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[parent, child])

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    completion = run_experiment(experiment(opted_in=True))["p"].completion

    assert killed_while_training(cut)
    assert (completion["finished_trials"], completion["requested_trials"]) == (1, 10)
    assert (completion["incomplete"], completion["timeout_scope"]) == (True, "phase")
    with pytest.raises(WinnerIntegrityError, match="'p' has an incomplete result"):
        run_experiment(experiment(opted_in=False), from_phase="c")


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


@pytest.mark.integration
def test_a_deadline_before_any_result_accepts_nothing_and_the_rerun_finishes_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The opt-in accepts an incomplete phase that has a winner. A deadline that cuts the first trial leaves none, so the run stops as a timeout, and a run whose trials fit the budget then trains the whole phase."""
    trainer, launches = write_xy_trainer(tmp_path, hold_x=4.0)
    limits: JsonObject = {"timeout_seconds_per_phase": 8.0, "allow_incomplete_on_timeout": True}
    experiment = parent_child_experiment(tmp_path, trainer, parent=limits, parent_only=True)
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=0, started=tmp_path / "started")

    with pytest.raises(PhaseTimeoutError):
        run_experiment(experiment)
    assert killed_while_training(cut)

    completion = run_experiment(experiment)["p"].completion
    assert (completion["finished_trials"], completion["incomplete"]) == (3, False)
    assert count_launches(launches) == 1 + 3


@pytest.mark.integration
def test_a_partial_result_past_the_retries_that_used_n_trials_up_is_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two values crash twice under ``n_trials: 4``, and a deadline cuts the last of two added ones. The accepted result counts 5 of the 6 trials that try every value, and the next run and its dry run replay it without a launch."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch <= 4:
            raise SystemExit(1)
        if launch == 6:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 1}}))
        """,
    )

    def experiment(values: list[int]) -> Experiment:
        parent: JsonObject = {
            "n_trials": 4,
            "search_space": {"x": {"type": "categorical", "choices": values}},
            "max_consecutive_failures": 9,
            "timeout_seconds_per_phase": 60.0,
            "allow_incomplete_on_timeout": True,
        }
        return parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment([1, 2]))
    grown = experiment([1, 2, 3, 4])
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=5, started=started)
    accepted = run_experiment(grown)["p"]
    assert killed_while_training(cut)

    preview = invoke_cli(
        ["run", str(write_experiment_config(tmp_path / "exp.yaml", grown)), "--dry-run"]
    )
    assert "accepted a partial result at 5 of 6 trials" in preview.output
    for winner in (accepted, run_experiment(grown)["p"]):
        assert winner.completion["incomplete"] is True
        assert (winner.completion["finished_trials"], winner.completion["requested_trials"]) == (
            5,
            6,
        )
    assert count_launches(launches) == 6


@pytest.mark.integration
def test_a_partial_result_no_trial_can_win_any_more_lets_the_phase_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once a new bound rejects the one measured cell of an accepted partial result, the same target trains the other cell instead of failing on the accepted result every time, and undoing the bound keeps both."""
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
        built = parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)
        ceiling = 3 if changed else None
        return built.model_copy(update={"metric": built.metric.model_copy(update={"max": ceiling})})

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    assert run_experiment(experiment(changed=False))["p"].completion["incomplete"] is True
    assert killed_while_training(cut)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(changed=True))
    preview = invoke_cli(["run", str(config), "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert "launch 1 trial" in preview.output

    winner = run_experiment(experiment(changed=True))["p"]

    assert (winner.metric, winner.completion["incomplete"]) == (1.0, False)
    undone = run_experiment(experiment(changed=False))["p"]
    assert (undone.metric, undone.completion["incomplete"]) == (1.0, False)
    assert count_launches(launches) == 3


@pytest.mark.integration
def test_kept_results_replace_an_accepted_partial_one_that_a_new_bound_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A narrower search trains the values that an accepted partial result lacks. Back under the first search, with a bound that rejects the partial result, the run takes all of them and launches nothing, as the dry run says."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 2:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 9 if launch == 1 else launch}}))
        """,
    )

    def experiment(choices: list[int], ceiling: int | None = None) -> Experiment:
        parent: JsonObject = {
            "n_trials": len(choices),
            "search_space": {"x": {"type": "categorical", "choices": list(choices)}},
            "timeout_seconds_per_phase": 60.0,
            "allow_incomplete_on_timeout": True,
        }
        built = parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)
        return built.model_copy(update={"metric": built.metric.model_copy(update={"max": ceiling})})

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    partial = run_experiment(experiment([1, 2, 3, 4]))["p"]
    assert (partial.metric, partial.completion["incomplete"]) == (9.0, True)
    assert killed_while_training(cut)
    best = run_experiment(experiment([x for x in (1, 2, 3, 4) if x != partial.params["x"]]))["p"]
    assert count_launches(launches) == 2 + 3
    config = write_experiment_config(tmp_path / "exp.yaml", experiment([1, 2, 3, 4], ceiling=8))

    assert "nothing to run" in invoke_cli(["run", str(config), "--dry-run"]).output

    winner = run_experiment(experiment([1, 2, 3, 4], ceiling=8))["p"]
    assert (winner.attempt_id, winner.completion["incomplete"]) == (best.attempt_id, False)
    assert count_launches(launches) == 2 + 3


def test_the_dry_run_leaves_open_what_a_partial_result_launches_once_nothing_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a new gate fails one member of each measured repeat group of an accepted partial result, nothing is left to win, so the run trains the other two trials and the dry run says it may."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 7:
            {announce_start(started)}
            time.sleep(60)
        loss = 5 if launch < 7 and "--seed=1" in _ else 1
        out.write_text(json.dumps({{"loss": loss}}))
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
        if changed:
            parent["gates"] = [
                {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": 3}
            ]
        return parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)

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
    assert "would launch 0 trials" in invoke_cli(["run", str(config), "--dry-run"]).output
    for dry_run in (False, True, False):
        with pytest.raises(PhaseAbortRefusedError, match="max_consecutive_failures=1"):
            run_experiment(experiment(1, gate), dry_run=dry_run)
    assert count_launches(launches) == 2

    assert run_experiment(experiment(2, gate))["p"].metric == 1.0
    assert count_launches(launches) == 3


@pytest.mark.integration
def test_group_completed_after_partial_timeout_publishes_from_completing_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
) -> None:
    """A repeat group a deadline split wins once a rerun trains its last member, and names the generation that ran each member."""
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


def test_slow_wandb_position_read_never_costs_an_accepted_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
) -> None:
    """A W&B objective captured in time is accepted without a position when its history read outlives the deadline."""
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
            clock.now += 60.0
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
        "progress": {"axis": "eval/step", "value": None}
    }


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
@pytest.mark.parametrize(
    ("x", "advice"),
    [
        (
            FloatParam(type="float", low=0.0, high=10.0),
            "It runs again once phases[p].n_trials is at least 3.",
        ),
        (
            IntParam(type="int", low=0, high=1),
            "phases[p].n_trials=4 runs the 2 missing results.",
        ),
    ],
    ids=["endless", "finite"],
)
def test_a_raised_per_trial_timeout_continues_a_study_its_timeouts_stopped(
    tmp_path: Path, x: SearchParam, advice: str
) -> None:
    """Each trial records the timeout that ended it, and the text says to raise the timeout before the target it names. Both raised, the study continues with its trials kept."""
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
            search_space={"x": x},
        )

    short = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase(2, 0.5)])
    timeout = "timeout_seconds_per_trial stopped every failed trial; raise it too."
    named = re.escape(f"{timeout} {advice}") + "$"
    with pytest.raises(NoFeasibleTrialError, match=named):
        run_experiment(short)
    reasons = {trial.user_attrs[FAILURE_REASON_ATTR] for trial in phase_trials(short)}
    assert reasons == {"timeout after 0.5s"}
    for trial in phase_trials(short):
        attempt_dir = _trial_attempt_dir(trial, _experiment_dir(short))
        assert attempt_dir is not None
        lifecycle = read_attempt_lifecycle(
            attempt_dir, expected_attempt_id=trial.user_attrs[ATTEMPT_ID_ATTR]
        )
        # Recovery has only this record when the runner dies too, and reruns a cancelled attempt.
        assert lifecycle is not None and lifecycle.ended_by == "timed_out"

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


@pytest.mark.integration
def test_a_deadline_beside_the_last_trainer_leaves_the_failure_limits_stop_standing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two crashes stop a phase while another trainer runs on, until the phase deadline cuts it. The phase says why it stopped, and the same command does not try two more crashes."""
    started, launches = tmp_path / "started", tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, sys, time
        from pathlib import Path

        with Path({str(launches)!r}).open("a") as log:
            log.write("run\\n")
        if os.environ["PHASESWEEP_TRIAL_ID"] != "0":
            sys.exit(1)
        ledger = Path({str(tmp_path / "studies.journal")!r})
        while ledger.read_text().count({TRIAL_OUTCOME_ATTR!r}) < 2:
            time.sleep(0.05)
        {announce_start(started)}
        time.sleep(60)
        """,
    )
    phase = Phase(
        name="p",
        n_trials=8,
        n_jobs=2,
        allow_no_gpu_isolation=True,
        max_consecutive_failures=2,
        timeout_seconds_per_phase=600,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=8)},
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=0, started=started)

    for _ in range(2):
        with pytest.raises(PhaseSweepError, match="2 consecutive trials failed"):
            run_experiment(experiment)
        assert count_launches(launches) == 3
    assert killed_while_training(cut)


@pytest.mark.integration
def test_the_failure_limits_stop_stands_once_a_partial_result_is_no_longer_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two crashes stop a phase that has a result, and the phase deadline cuts its last trainer, so the partial result is accepted. Without ``allow_incomplete_on_timeout`` the phase then refuses with the stop and launches nothing."""
    started, launches = tmp_path / "started", tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, sys, time
        from pathlib import Path

        with Path({str(launches)!r}).open("a") as log:
            log.write("run\\n")
        trial = os.environ["PHASESWEEP_TRIAL_ID"]
        if trial in "23":
            sys.exit(1)
        if trial == "1":
            ledger = Path({str(tmp_path / "studies.journal")!r})
            while ledger.read_text().count({TRIAL_OUTCOME_ATTR!r}) < 3:
                time.sleep(0.05)
            {announce_start(started)}
            time.sleep(60)
        print("x=0.5")
        """,
    )

    def experiment(partial: bool) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=8,
            n_jobs=2,
            allow_no_gpu_isolation=True,
            max_consecutive_failures=2,
            timeout_seconds_per_phase=600,
            allow_incomplete_on_timeout=partial,
            sampler=Sampler(type="grid", seed=0),
            search_space={"x": IntParam(type="int", low=1, high=8)},
        )
        return make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    assert run_experiment(experiment(True))["p"].completion["incomplete"] is True
    assert killed_while_training(cut) and count_launches(launches) == 4

    with pytest.raises(PhaseAbortRefusedError, match="2 consecutive trials failed"):
        run_experiment(experiment(False))
    assert run_experiment(experiment(True))["p"].completion["incomplete"] is True
    assert count_launches(launches) == 4
