"""Reruns against a phase's recorded failure policy: a durable abort, a raised n_trials that recovers from it, and a changed max_consecutive_failures."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.config.search import Repeats
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    TrialTargetRefusedError,
)
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.optuna import _trial_target
from phasesweep.engine.paths import _last_successful_generation_path
from phasesweep.engine.state import (
    PHASE_RECOVERY_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
)
from phasesweep.engine.study_policy import (
    _ALLOCATION_CONTEXT_ATTR,
    _load_phase_policy_state,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.runtime.gpu import GpuPool
from tests.conftest import (
    make_experiment,
    phase_study,
    study_name,
    trial_outcome,
    write_flag_gated_trainer,
    write_trainer,
    write_trial_zero_trainer,
)


@pytest.mark.parametrize("readback_available", [True, False])
def test_parallel_outcome_write_with_lost_acknowledgment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, readback_available: bool
) -> None:
    """A peer writes after the durable abort only when the outcome can be read back."""
    from phasesweep.engine import phase as phase_module

    experiment = make_experiment(
        persistent=tmp_path,
        n_trials=3,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=1,
    )
    phase = experiment.phases[0]
    storage_url = experiment.resolved_storage
    assert storage_url is not None
    storage = _resolve_storage(storage_url)
    study = optuna.create_study(storage=storage)
    first, peer = study.ask(), study.ask()
    run = phase_module._PhaseExecution(
        experiment=experiment,
        phase=phase,
        study=study,
        inherited_winners={},
        generation_id="generation",
        environment_identity=_environment_identity(experiment, phase.name),
        gpu_pool=GpuPool.for_phase(phase),
        optimize_deadline=None,
        timeout_source=None,
    )
    committed = threading.Event()
    peer_ready = threading.Event()
    real_write = first.set_user_attr
    real_read = storage.get_trial

    def write_without_acknowledgment(key: str, value: object) -> None:
        real_write(key, value)
        committed.set()
        assert peer_ready.wait(timeout=10)
        raise OSError("outcome write lost its acknowledgment")

    def read_trial(trial_id: int) -> optuna.trial.FrozenTrial:
        if trial_id == first._trial_id and not readback_available:
            raise OSError("outcome readback unavailable")
        return real_read(trial_id)

    def record_peer_outcome() -> None:
        assert committed.wait(timeout=10)
        peer_ready.set()
        phase_module._record_outcome(run, peer, "success", metric=0.5)

    monkeypatch.setattr(first, "set_user_attr", write_without_acknowledgment)
    monkeypatch.setattr(storage, "get_trial", read_trial)
    with ThreadPoolExecutor(max_workers=2) as workers:
        later = workers.submit(record_peer_outcome)
        earlier = workers.submit(phase_module._record_outcome, run, first, "failure")
        for worker in (earlier, later):
            if readback_available:
                worker.result(timeout=10)
            else:
                with pytest.raises(phase_module._TrialLeftRunning, match="readback unavailable"):
                    worker.result(timeout=10)

    replay = optuna.load_study(study_name=study.study_name, storage=_resolve_storage(storage_url))
    state = _load_phase_policy_state(replay, experiment)
    assert state.abort is not None
    assert state.abort["completion_sequence"] == 1
    assert state.streak == (first.number,)
    attrs = replay.trials[peer.number].user_attrs
    if readback_available:
        assert attrs[TRIAL_OUTCOME_ATTR] == trial_outcome(2, "success", metric=0.5)
        assert state.consecutive_failures == 0
    else:
        assert TRIAL_OUTCOME_ATTR not in attrs
        assert state.consecutive_failures == 1


@pytest.mark.integration
def test_aborted_phase_is_not_published_by_identical_noop_retry(tmp_path: Path) -> None:
    """A durable abort survives restart: the identical no-op re-run stays failed.

    First invocation: one success, then failures reach the threshold with a
    trial still untried. A second identical invocation must neither launch it
    nor publish the lone COMPLETE trial, which would convert a recorded failure
    into a success with no new work.
    """
    marker = tmp_path / "succeeded_once"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import pathlib, sys
        marker = pathlib.Path({str(marker)!r})
        if marker.exists():
            sys.exit(1)
        marker.touch()
        print("x=0.25")
        """,
    )
    db = tmp_path / "abort.journal"
    exp = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{db}",
        trainer=trainer,
        n_trials=4,
        max_consecutive_failures=2,
        sampler={"type": "random", "seed": 7},
    )

    with pytest.raises(NoFeasibleTrialError, match="stopped after 3 of 4 trials"):
        run_experiment(exp)

    study = optuna.load_study(
        study_name=study_name(exp), storage=_resolve_storage(f"journal:///{db}")
    )
    record = _load_phase_policy_state(study, make_experiment()).abort
    assert record is not None
    assert record["policy"] == "max_consecutive_failures"
    assert record["consecutive_failures"] == 2

    # Identical retry: one trial is untried, and only a raise retires the durable abort, so the
    # phase stays failed.
    with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run after 3 of 4"):
        run_experiment(exp)
    assert not _last_successful_generation_path(exp).exists()


@pytest.mark.integration
@pytest.mark.parametrize("interrupt_selection", [False, True], ids=["normal", "selection-crash"])
def test_topup_after_abort_runs_new_work_and_clears_durable_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_selection: bool
) -> None:
    """A raised target retires the durable abort before selection and survives replay."""
    flag = tmp_path / "resume_enabled"
    trainer = write_flag_gated_trainer(tmp_path, flag)
    db = tmp_path / "abort.journal"

    def _exp(n_trials: int):
        return make_experiment(
            workdir=tmp_path / "runs",
            storage=f"journal:///{db}",
            trainer=trainer,
            n_trials=n_trials,
            max_consecutive_failures=2,
            sampler={"type": "random", "seed": 7},
        )

    with pytest.raises(NoFeasibleTrialError, match="stopped after 2 of 3 trials"):
        run_experiment(_exp(3))

    flag.touch()
    if interrupt_selection:
        import phasesweep.engine.phase as phase_module

        def crash_in_selection(*args: object, **kwargs: object) -> None:
            study = optuna.load_study(
                study_name=study_name(_exp(3)), storage=_resolve_storage(f"journal:///{db}")
            )
            assert _load_phase_policy_state(study, make_experiment()).abort is None
            raise RuntimeError("simulated crash during winner selection")

        with monkeypatch.context() as patch:
            patch.setattr(phase_module, "_select_phase_winner", crash_in_selection)
            with pytest.raises(
                RuntimeError, match="simulated crash during winner selection"
            ) as caught:
                run_experiment(_exp(6))
            assert type(caught.value) is RuntimeError
        study = optuna.load_study(
            study_name=study_name(_exp(6)), storage=_resolve_storage(f"journal:///{db}")
        )
        assert _load_phase_policy_state(study, make_experiment()).abort is None

    winners = run_experiment(_exp(6))

    assert winners["p"].metric == pytest.approx(0.5)
    study = optuna.load_study(
        study_name=study_name(_exp(6)), storage=_resolve_storage(f"journal:///{db}")
    )
    assert _load_phase_policy_state(study, make_experiment()).abort is None


@pytest.mark.integration
def test_changing_the_failure_limit_never_reinterprets_recorded_outcomes(tmp_path: Path) -> None:
    """``max_consecutive_failures`` governs new work, not outcomes already recorded.

    The limit is a run control outside the phase fingerprint. Lowering it must
    neither abort a completed phase nor leave state behind that restoring the
    limit cannot undo.
    """
    trainer = write_trial_zero_trainer(tmp_path, otherwise="raise SystemExit(1)")
    original = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        max_consecutive_failures=2,
        gpu_policy="none",
    )
    lowered = original.model_copy(
        update={"phases": [original.phases[0].model_copy(update={"max_consecutive_failures": 1})]}
    )

    first = run_experiment(original)
    assert run_experiment(lowered)["p"].attempt_id == first["p"].attempt_id
    study = phase_study(original)
    assert _load_phase_policy_state(study, make_experiment()).consecutive_failures == 1
    assert _load_phase_policy_state(study, make_experiment()).abort is None
    assert run_experiment(original)["p"].attempt_id == first["p"].attempt_id


def _with_limit(experiment: Experiment, limit: int) -> Experiment:
    """Return ``experiment`` with phase ``p``'s ``max_consecutive_failures`` set to ``limit``."""
    phase = experiment.phases[0].model_copy(update={"max_consecutive_failures": limit})
    return experiment.model_copy(update={"phases": [phase]})


@pytest.mark.integration
def test_raised_failure_limit_retires_a_streak_abort_while_trials_remain(tmp_path: Path) -> None:
    """A limit above the recorded streak recovers the abort and runs the trials the target left. The text names the limit it met and the target that launches trials again."""
    flag = tmp_path / "resume_enabled"
    initial = make_experiment(
        persistent=tmp_path,
        trainer=write_flag_gated_trainer(tmp_path, flag),
        n_trials=4,
        max_consecutive_failures=2,
        gpu_policy="none",
        sampler={"type": "random", "seed": 7},
    )
    with pytest.raises(NoFeasibleTrialError) as aborted:
        run_experiment(initial)
    assert [trial.state.name for trial in phase_study(initial).trials] == ["FAIL", "FAIL"]
    assert str(aborted.value) == (
        "Phase 'p' stopped after 2 of 4 trials: 2 consecutive trials failed or were outside the "
        "bounds (max_consecutive_failures=2). It runs again once phases[p].n_trials is at least 5."
    )

    # A limit that is not above the recorded streak leaves the abort in place, preview and run.
    flag.touch()
    for limit in (1, 2):
        for dry_run in (True, False):
            with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run"):
                run_experiment(_with_limit(initial, limit), dry_run=dry_run)
    assert len(phase_study(initial).trials) == 2

    raised = _with_limit(initial, 3)
    run_experiment(raised, dry_run=True)
    assert len(phase_study(initial).trials) == 2
    assert run_experiment(raised)["p"].metric == pytest.approx(0.5)
    study = phase_study(initial)
    assert [trial.state.name for trial in study.trials] == ["FAIL", "FAIL", "COMPLETE", "COMPLETE"]
    state = _load_phase_policy_state(study, make_experiment())
    assert (state.abort, state.consecutive_failures) == (None, 0)
    # The recovery keeps the accepted target and spends it: nothing else was raised.
    assert study.user_attrs[PHASE_RECOVERY_ATTR]["trial_target"] == 4
    assert study.user_attrs[TRIAL_TARGET_ATTR] == 4


@pytest.mark.integration
def test_a_target_below_a_standing_abort_names_the_abort(tmp_path: Path) -> None:
    """Only a target above the one an abort stopped at retires it, so a lower one is refused for the abort, not for the finished trials."""
    aborted = make_experiment(
        persistent=tmp_path,
        trainer=write_flag_gated_trainer(tmp_path, tmp_path / "never"),
        n_trials=4,
        max_consecutive_failures=2,
        gpu_policy="none",
        sampler={"type": "random", "seed": 7},
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(aborted)
    lowered = aborted.model_copy(
        update={"phases": [aborted.phases[0].model_copy(update={"n_trials": 3})]}
    )
    with pytest.raises(TrialTargetRefusedError) as refused:
        run_experiment(lowered)
    # The target it stopped at is refused as well, so the lowest one that continues is named.
    assert "stopped at n_trials=4; the config requests n_trials=3." in str(refused.value)
    assert str(refused.value).endswith("phases[p].n_trials is at least 5.")
    assert refused.value.remediation is None
    assert len(phase_study(aborted).trials) == 2


def _abort_fatally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **phase: object
) -> tuple[Experiment, Path]:
    """Run a phase, three trials by default, whose first trial hits an unexpected objective error.

    :param object phase: Phase fields that replace the three-trial seeded random default.
    :return tuple[Experiment, Path]: The aborted experiment, and the log that gains a line
        for every trainer launch, which the abort stopped before the first.
    """
    import phasesweep.engine.phase as phase_module

    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        from pathlib import Path
        with Path({str(calls)!r}).open("a") as log:
            log.write("run\\n")
        print("x=0.5")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        max_consecutive_failures=2,
        gpu_policy="none",
        **{"n_trials": 3, "sampler": {"type": "random", "seed": 7}, **phase},
    )

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated objective defect")

    with monkeypatch.context() as patch:
        patch.setattr(phase_module, "prepare_trainer_input", explode)
        with pytest.raises(RuntimeError, match="simulated objective defect"):
            run_experiment(experiment)
    abort = _load_phase_policy_state(phase_study(experiment), experiment).abort
    assert abort is not None
    assert abort["policy"] == "unexpected_objective_exception"
    return experiment, calls


@pytest.mark.integration
def test_raised_failure_limit_does_not_retire_a_fatal_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fatal abort records no streak, so only a raised target recovers it."""
    initial, calls = _abort_fatally(tmp_path, monkeypatch)

    # The limit now exceeds the one failure counted, with two trials left to run, and still
    # retires nothing: the preview and the run both refuse, and nothing launched.
    roomy = _with_limit(initial, 5)
    for dry_run in (True, False):
        with pytest.raises(PhaseAbortRefusedError) as refused:
            run_experiment(roomy, dry_run=dry_run)
        assert str(refused.value) == (
            "Phase 'p' stopped in an earlier run after 1 of 3 trials: RuntimeError: simulated "
            "objective defect. It runs again once phases[p].n_trials is at least 4."
        )
    assert not calls.exists()
    assert len(phase_study(initial).trials) == 1

    raised_target = roomy.phases[0].model_copy(update={"n_trials": 4})
    recovered = roomy.model_copy(update={"phases": [raised_target]})
    assert run_experiment(recovered)["p"].metric == pytest.approx(0.5)
    assert len(calls.read_text().splitlines()) == 3


@pytest.mark.integration
def test_a_fatal_abort_with_members_left_names_the_target_above_the_one_it_stopped_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeded random with repeats stopped by an error with members left: the refusal names the smallest target above the one it stopped at, that target runs the trials the completion rule gives it, and the agent reads the same text with the log in place of the error."""
    initial, calls = _abort_fatally(
        tmp_path, monkeypatch, n_trials=5, repeats=Repeats(key="seed", values=[1, 2, 3])
    )
    trials = phase_study(initial).get_trials(deepcopy=False)
    raised_phase = initial.phases[0].model_copy(update={"n_trials": 6})
    # The fatal trial is the one finished; its group's retry lapses once 6 draws a second group.
    left, runs = (_trial_target(phase, trials) - 1 for phase in (initial.phases[0], raised_phase))
    assert (left, runs) == (3, 5)

    with pytest.raises(PhaseAbortRefusedError) as refused:
        run_experiment(initial)
    stopped = "Phase 'p' stopped in an earlier run after 1 of 5 trials:"
    step = "It runs again once phases[p].n_trials is at least 6."
    assert str(refused.value) == f"{stopped} RuntimeError: simulated objective defect. {step}"
    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert failure["remediation"] == (
        f"{stopped} trial 0 stopped on an error. {step} "
        "`logs/r0.log` under the catalog's `state_dir` says why."
    )
    assert not calls.exists()

    run_experiment(initial.model_copy(update={"phases": [raised_phase]}))
    assert len(calls.read_text().splitlines()) == runs


@pytest.mark.parametrize(
    ("failing_attr", "old_target_refusal"),
    [
        (PHASE_RECOVERY_ATTR, PhaseAbortRefusedError),
        (TRIAL_TARGET_ATTR, TrialTargetRefusedError),
        (_ALLOCATION_CONTEXT_ATTR, TrialTargetRefusedError),
    ],
)
@pytest.mark.integration
def test_interrupted_recovery_keeps_the_raised_target_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_attr: str,
    old_target_refusal: type[Exception],
) -> None:
    """A failed write while accepting a recovery target neither spends nor transfers it.

    Raising ``n_trials`` authorizes recovering from a streak that meets a
    lowered limit. Whichever write of that transition fails, the old target
    still cannot run the recovery, and an identical retry runs it without
    demanding a further raise.
    """
    import phasesweep.engine.phase as phase_module

    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
            raise SystemExit(1)
        print("x=0.5")
        """,
    )
    initial = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        max_consecutive_failures=2,
        gpu_policy="none",
    )

    def with_target(n_trials: int) -> Experiment:
        phase = initial.phases[0].model_copy(
            update={"n_trials": n_trials, "max_consecutive_failures": 1}
        )
        return initial.model_copy(update={"phases": [phase]})

    real_after_trial = phase_module._after_trial

    def stop_after_first_outcome(
        run: phase_module._PhaseExecution,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
    ) -> None:
        real_after_trial(run, study, trial)
        raise RuntimeError("simulated orchestrator stop")

    with monkeypatch.context() as ctx:
        ctx.setattr(phase_module, "_after_trial", stop_after_first_outcome)
        with pytest.raises(RuntimeError, match="simulated orchestrator stop"):
            run_experiment(initial)

    real_set_user_attr = optuna.Study.set_user_attr

    def fail_write(study: optuna.Study, key: str, value: object) -> None:
        if key == failing_attr:
            raise RuntimeError("simulated storage failure")
        real_set_user_attr(study, key, value)

    with monkeypatch.context() as ctx:
        ctx.setattr(optuna.Study, "set_user_attr", fail_write)
        with pytest.raises(RuntimeError, match="simulated storage failure"):
            run_experiment(with_target(3))

    def trial_states() -> list[str]:
        study = phase_study(initial)
        return [trial.state.name for trial in study.trials]

    assert trial_states() == ["FAIL"]
    with pytest.raises(old_target_refusal):
        run_experiment(with_target(2))
    assert trial_states() == ["FAIL"]

    assert run_experiment(with_target(3))["p"].metric == pytest.approx(0.5)
    assert trial_states() == ["FAIL", "COMPLETE", "COMPLETE"]
