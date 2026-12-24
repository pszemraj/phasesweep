"""What a run records when an outcome write, a cleanup or a whole phase goes wrong, and what the next run does with it."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest
from optuna.samplers._base import _CONSTRAINTS_KEY

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.paths import _attempts_dir, _last_successful_generation_path
from phasesweep.engine.read import read_result
from phasesweep.engine.state import (
    CLEANUP_CONFIRMED_ATTR,
    CLEANUP_RECOVERED_TRIALS_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
)
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.runtime.process import ProcessResult, write_attempt_lifecycle
from tests.conftest import (
    count_launches,
    make_experiment,
    patch_rejected_trial_user_attr,
    phase_study,
    phase_trials,
    read_status,
    write_trainer,
)


@pytest.mark.integration
def test_a_failed_in_memory_rerun_keeps_the_published_winner_and_its_files(tmp_path: Path) -> None:
    """Without storage, a rerun trains in a directory of its own, and one without a result leaves the earlier winner published."""
    success = write_trainer(
        tmp_path / "success.py",
        """
        import pathlib, sys
        pathlib.Path(sys.argv[1]).write_text('{"x": 0.123}')
        print("x=0.123")
        """,
    )
    no_result = write_trainer(tmp_path / "no_result.py", "pass")
    first = make_experiment(
        workdir=tmp_path / "runs",
        trial_command=f"python {success} {{trial_dir}}/r.json {{overrides}}",
        n_trials=1,
    )
    winner = run_experiment(first)["p"]
    phase_dir = tmp_path / "runs" / "t" / "p"
    (first_dir,) = phase_dir.glob("trial_*")

    second = first.model_copy(
        update={"trial_command": f"python {no_result} {{trial_dir}}/r.json {{overrides}}"}
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(second)

    _, (published,) = read_result(second)
    assert published is not None and published.source == winner.source
    status = read_status(second)
    assert status["published_generation_id"] == winner.generation_id
    assert status["current_generation_id"] != winner.generation_id
    (second_dir,) = set(phase_dir.glob("trial_*")) - {first_dir}
    assert (first_dir / "r.json").is_file() and not (second_dir / "r.json").exists()


@pytest.mark.parametrize("trial_zero_fails", [False, True], ids=["success", "trainer-failure"])
@pytest.mark.integration
def test_persistent_outcome_write_failure_leaves_trial_running_until_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trial_zero_fails: bool
) -> None:
    """A trial whose outcome cannot be written stays RUNNING, and the next run records what its trainer did, with the verdict TPE samples from, instead of training it again."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, sys
        with open({str(launches)!r}, "a") as log:
            log.write(os.environ["PHASESWEEP_TRIAL_ID"] + "\\n")
        if {trial_zero_fails} and os.environ["PHASESWEEP_TRIAL_ID"] == "0":
            sys.exit(1)
        print("x=0.5")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        max_consecutive_failures=5,
        sampler={"type": "tpe", "seed": 7},
    )
    with monkeypatch.context() as interrupted:
        patch_rejected_trial_user_attr(interrupted, TRIAL_OUTCOME_ATTR, "outcome write failed")
        with pytest.raises(StudyStorageUnavailableError, match="The next run recovers it"):
            run_experiment(experiment)
    (stale,) = phase_trials(experiment)
    assert stale.state is optuna.trial.TrialState.RUNNING
    assert not _last_successful_generation_path(experiment).exists()

    assert run_experiment(experiment)["p"].metric == 0.5

    recovered, fresh = phase_trials(experiment)
    assert launches.read_text().splitlines() == ["0", "1"]
    assert fresh.state is optuna.trial.TrialState.COMPLETE
    if trial_zero_fails:
        assert recovered.state is optuna.trial.TrialState.FAIL
        assert recovered.user_attrs[TRIAL_OUTCOME_ATTR]["cause"] == "non-zero exit code 1"
    else:
        assert (recovered.state, recovered.value) == (optuna.trial.TrialState.COMPLETE, 0.5)
        assert tuple(recovered.system_attrs[_CONSTRAINTS_KEY]) == (0.0,)


@pytest.mark.integration
def test_unsafe_cleanup_blocks_topup_until_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a trainer may still run, no target launches a trial and the refusal names none; once its processes are confirmed gone, a raised target continues."""
    import phasesweep.engine.trial as trial_module

    def with_target(n_trials: int) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trial_command="true {overrides}",
            n_trials=n_trials,
            sampler={"type": "random", "seed": 7},
        )

    run_supervised = trial_module.run_supervised
    launched: list[str] = []
    confirmed_gone = False

    def uncertain_on_second(*args: object, **kwargs: object) -> ProcessResult:
        result = run_supervised(*args, **kwargs)
        launched.append(str(kwargs["attempt_id"]))
        if len(launched) == 2:
            result.cleanup_confirmed = False
            # The records of a guardian that has not reported the exit.
            write_attempt_lifecycle(
                Path(str(kwargs["attempt_dir"])), attempt_id=launched[-1], state="allocated"
            )
        return result

    monkeypatch.setattr(trial_module, "run_supervised", uncertain_on_second)
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process",
        lambda _identity, **_kwargs: confirmed_gone,
    )
    with pytest.raises(ProcessCleanupUncertainError, match="could not be confirmed gone"):
        run_experiment(with_target(2))
    assert phase_trials(with_target(2))[1].user_attrs[CLEANUP_CONFIRMED_ATTR] is False

    for target in (2, 3):
        with pytest.raises(PhaseAbortRefusedError) as previewed:
            run_experiment(with_target(target), dry_run=True)
        assert "n_trials" not in str(previewed.value)
    with pytest.raises(ProcessCleanupUncertainError):
        run_experiment(with_target(3))
    assert len(launched) == 2
    assert list(_attempts_dir(with_target(3)).glob("*.json"))

    confirmed_gone = True
    with pytest.raises(PhaseAbortRefusedError, match=r"n_trials=4 runs the 2 missing results\.$"):
        run_experiment(with_target(2))
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(with_target(3))
    assert len(launched) == 3
    assert phase_study(with_target(3)).user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [1]
    assert not list(_attempts_dir(with_target(3)).glob("*.json"))


@pytest.mark.integration
def test_parallel_failure_threshold_uses_completion_order(tmp_path: Path) -> None:
    """Two failures that finish before a slower success abort the phase with the second outcome, and the later success neither clears the abort nor is published by a rerun."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, sys, time
        from pathlib import Path
        root = Path({str(tmp_path)!r})
        trial = os.environ["PHASESWEEP_TRIAL_ID"]
        with (root / "launches").open("a") as log:
            log.write(trial + "\\n")
        if trial != "2":
            (root / f"failed-{{trial}}").touch()
            sys.exit(1)
        while len(list(root.glob("failed-*"))) < 2:
            time.sleep(0.05)
        time.sleep(3)
        print("x=0.5")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=5,
        n_jobs=3,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=2,
        sampler={"type": "random", "seed": 7},
    )

    with pytest.raises(NoFeasibleTrialError, match="stopped after"):
        run_experiment(experiment)

    outcomes = sorted(
        (trial.user_attrs[TRIAL_OUTCOME_ATTR] for trial in phase_trials(experiment)),
        key=lambda outcome: outcome["sequence"],
    )
    assert [outcome["outcome"] for outcome in outcomes[:2]] == ["failure", "failure"]
    assert outcomes[-1]["outcome"] == "success"
    assert outcomes[1][TRIAL_OUTCOME_ABORT_KEY]["completion_sequence"] == 2

    before = count_launches(launches)
    with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run"):
        run_experiment(experiment)
    assert count_launches(launches) == before
    assert not _last_successful_generation_path(experiment).exists()
