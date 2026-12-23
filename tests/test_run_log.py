"""``run.log`` carries one progress line per finished trial, the process-free progress stream."""

from __future__ import annotations

import csv
import logging
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Metric
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine import progress
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.paths import _experiment_dir, _phase_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.evidence.models import WandbExtractor
from tests.conftest import (
    add_synthetic_trial,
    bounded_metric,
    console_script,
    invoke_cli_boundary,
    make_experiment,
    patch_rejected_trial_user_attr,
    phase_study,
    phase_trials,
    run_log_text,
    trial_outcome,
    write_experiment_config,
    write_trainer,
)


def _trial_lines(experiment_log: Path, phase: str) -> list[str]:
    """Return every ``run.log`` line the phase logged for a finished trial, in order."""
    finished = re.compile(rf" {re.escape(phase)}  trial \d+  (?!RUNNING)[A-Z]+  ")
    return [line for line in experiment_log.read_text().splitlines() if finished.search(line)]


def _field(line: str, pattern: str) -> str:
    """Return the first group of ``pattern`` in ``line``, failing when it is absent."""
    match = re.search(pattern, line)
    assert match is not None, f"{pattern!r} not in {line!r}"
    return match[1]


def _x_trainer(tmp_path: Path) -> Path:
    """Write a trainer that logs ``x=<10.5 * --x>`` and exits nonzero for ``--x 2``."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys

        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        if args.x == 2:
            print("trainer exploded\\nsecond line", file=sys.stderr)
            sys.exit(3)
        print(f"x={args.x * 10.5}")
        """,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("key", "persistent"),
    [
        (TRIAL_OUTCOME_ATTR, True),
        (DURATION_ATTR, True),
        (RETURN_CODE_ATTR, True),
        pytest.param(FAILURE_REASON_ATTR, True, id="crashed-trainer-diagnostic"),
        pytest.param(RETURN_CODE_ATTR, False, id="in-memory"),
        pytest.param(None, True, id="ordinary-trainer-failure"),
    ],
)
def test_trial_write_error_reports_cause_and_storage_specific_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str | None,
    persistent: bool,
) -> None:
    """Report the write failure and preserve recoverable failures without retraining."""
    crashed = key == FAILURE_REASON_ATTR
    trainer = write_trainer(
        tmp_path / "trainer.py",
        "import sys\nsys.exit(1)\n"
        if key is None
        else f"""
        import os
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
            if {crashed!r}:
                raise SystemExit(3)
            print("missing")
        else:
            print("x=0.5")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path if persistent else None,
        workdir=tmp_path / "runs",
        trainer=trainer,
        **(
            {"n_trials": 1, "gpu_policy": "none"}
            if key is None
            else {"sampler": Sampler(type="random", seed=7)}
        ),
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    command = ["run", str(config)]
    if key is None:
        assert invoke_cli_boundary(command, monkeypatch) == 1
        text = run_log_text(experiment)
        assert "Run started" in text
        assert "Run finished" not in text
        return

    with monkeypatch.context() as writes:
        real_set_user_attr = patch_rejected_trial_user_attr(
            writes, key, "injected trial write fault"
        )
        if not persistent:
            # A write to in-memory storage cannot keep failing, so the fault happens once and
            # the reconciliation after the run settles the trial in the study the run holds,
            # which trials.csv then shows.
            rejecting = optuna.Trial.set_user_attr

            def reject_once(trial: optuna.Trial, name: str, value: object) -> None:
                if name == key:
                    writes.setattr(optuna.Trial, "set_user_attr", real_set_user_attr)
                rejecting(trial, name, value)

            writes.setattr(optuna.Trial, "set_user_attr", reject_once)
        assert invoke_cli_boundary(command, writes) == 1

    for diagnostic in (
        capsys.readouterr().err,
        run_log_text(experiment),
    ):
        assert "RuntimeError: injected trial write fault" in diagnostic
        if persistent:
            assert "the next run recovers it" in diagnostic
        else:
            assert "The trial result was lost" in diagnostic
            # The trial's start line names RUNNING, and the reconciliation that settles it names
            # the state it left; nothing else may claim it is still running.
            assert all(
                "RUNNING" not in line
                for line in diagnostic.splitlines()
                if "trial 0  RUNNING" not in line
                and "Confirmed process cleanup for RUNNING trial 0" not in line
            )
    if not persistent:
        with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
            assert [row["state"] for row in csv.DictReader(handle)] == ["FAIL"]

    if persistent:
        (original,) = phase_trials(experiment)
        if not crashed:
            assert original.state == optuna.trial.TrialState.RUNNING
        assert invoke_cli_boundary(command, monkeypatch) == 0
        failed, winner = phase_trials(experiment)
        assert failed.state == optuna.trial.TrialState.FAIL
        assert failed.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "failure"
        expected_cause = "non-zero exit code 3" if crashed else "No matches"
        assert expected_cause in failed.user_attrs[TRIAL_OUTCOME_ATTR]["cause"]
        assert winner.state == optuna.trial.TrialState.COMPLETE
        assert winner.value == pytest.approx(0.5)


@pytest.mark.integration
@pytest.mark.parametrize("source", ["metric", "constraint"])
@pytest.mark.parametrize(("bound", "value"), [("max", 52.5), ("min", 10.5)])
def test_run_log_records_one_line_per_finished_trial(
    tmp_path: Path, source: str, bound: str, value: float
) -> None:
    """Log each trial's start and finish, with its measured reason if infeasible."""
    metric = bounded_metric(**({bound: 50} if source == "metric" else {}))
    constraints = (
        [Constraint(name="memory", extractor=metric.extractor, **{bound: 50})]
        if source == "constraint"
        else []
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        metric=metric,
        constraints=constraints,
        name="p",
        n_trials=4,
        sampler=Sampler(type="grid"),
        search_space={
            "x": CategoricalParam(type="categorical", choices=[1, 2, 5, 4 if bound == "max" else 6])
        },
    )

    run_experiment(experiment)

    log = _experiment_dir(experiment) / "run.log"
    lines = _trial_lines(log, "p")
    trials = [
        match[1]
        for line in log.read_text().splitlines()
        if (match := re.search(r" p  (trial \d+  .*)$", line))
    ]
    expected = []
    for line in lines:
        trial, state = _field(line, r" (trial \d+  [A-Z]+)  ").split("  ")
        expected.extend([[trial, "RUNNING"], [trial, state]])
    assert [trial.split("  ")[:2] for trial in trials] == expected
    study = phase_study(experiment)
    assert trials[0] == f"trial 0  RUNNING  x={study.trials[0].params['x']}"
    assert [_field(line, r"trial (\d+)") for line in lines] == ["0", "1", "2", "3"]
    assert [_field(line, r"  (\d+)/4(?:  |$)") for line in lines] == ["1", "2", "3", "4"]
    by_state = {_field(line, r"  (COMPLETE|FAIL|INFEASIBLE)  "): line for line in lines}
    assert sorted(by_state) == ["COMPLETE", "FAIL", "INFEASIBLE"]

    failed = by_state["FAIL"]
    assert re.search(r"  FAIL  \d+\.\ds  ", failed), "a failed trial reports no objective"
    assert failed.endswith("  reason: non-zero exit code 3; stderr: second line")
    infeasible = by_state["INFEASIBLE"]
    assert f"  INFEASIBLE  objective {value}  " in infeasible
    (rejected,) = [trial for trial in study.trials if trial.value == value]
    assert rejected.state == optuna.trial.TrialState.COMPLETE
    assert "cause" not in rejected.user_attrs[TRIAL_OUTCOME_ATTR]
    cause = infeasible.split("  reason: ", 1)[1]
    assert cause.startswith("outside the metric bounds or constraints: ")
    assert (metric.name if source == "metric" else "memory") in cause
    assert str(value) in cause
    assert bound in cause
    assert "50" in cause
    feasible = [line for line in lines if "  COMPLETE  " in line]
    assert len(feasible) == 2
    assert all(re.search(r"  COMPLETE  objective \d", line) for line in feasible)
    assert all("reason:" not in line for line in feasible)
    assert all("outcome=" not in line for line in lines)
    assert all(re.search(r"  \d+\.\ds  ", line) for line in lines)
    assert all("repeat " not in line for line in lines)


def _stderr_cause_trainer(tmp_path: Path) -> Path:
    """Write a trainer that succeeds for ``--x 4`` and otherwise fails with a stderr line per value."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys

        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        if args.x == 4:
            print("x=4.0")
            sys.exit(0)
        print("loading model", file=sys.stderr)
        if args.x == 1:
            print(
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
                file=sys.stderr,
            )
        else:
            print("ModuleNotFoundError: No module named 'm" + str(args.x) + "'", file=sys.stderr)
        sys.exit(1)
        """,
    )


@pytest.mark.integration
def test_failed_trials_carry_their_stderr_cause_and_the_hint_only_for_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One cause string reaches the outcome record, trials.csv and the trial's progress line; the hint is for imports."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_stderr_cause_trainer(tmp_path),
        metric=bounded_metric(),
        n_trials=4,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
    )

    run_experiment(experiment)

    study = phase_study(experiment)
    x_by_trial = {trial.number: trial.params["x"] for trial in study.trials}
    causes = {
        1: "non-zero exit code 1; stderr: torch.OutOfMemoryError: CUDA out of memory. "
        "Tried to allocate 2.00 GiB",
        2: "non-zero exit code 1; stderr: ModuleNotFoundError: No module named 'm2'",
        3: "non-zero exit code 1; stderr: ModuleNotFoundError: No module named 'm3'",
    }
    log_path = _experiment_dir(experiment) / "run.log"
    lines = {int(_field(line, r"trial (\d+)")): line for line in _trial_lines(log_path, "p")}
    with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
        rows = {int(row["number"]): row for row in csv.DictReader(handle)}
    for trial in study.trials:
        x = x_by_trial[trial.number]
        if x == 4:
            assert FAILURE_REASON_ATTR not in trial.user_attrs
            assert "reason:" not in lines[trial.number]
            continue
        assert trial.user_attrs[FAILURE_REASON_ATTR] == causes[x]
        assert trial.user_attrs[TRIAL_OUTCOME_ATTR]["cause"] == causes[x]
        assert rows[trial.number][f"user_attr:{FAILURE_REASON_ATTR}"] == causes[x]
        assert lines[trial.number].endswith(f"  reason: {causes[x]}")

    hints = [line for line in log_path.read_text().splitlines() if "execution.inherit_env" in line]
    first_import_failure = min(number for number, x in x_by_trial.items() if x in {2, 3})
    assert len(hints) == 1
    assert f"[p/trial_{first_import_failure}] the trainer exited with code 1. From the" in hints[0]
    assert "No module named 'm" in hints[0]


@pytest.mark.integration
def test_trials_csv_shows_the_running_trial_beside_every_earlier_one_as_it_starts(
    tmp_path: Path,
) -> None:
    """In a persistent study the file a trainer finds at its start lists the earlier trials as finished and its own trial as RUNNING."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        import shutil
        from pathlib import Path

        trial_dir = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        shutil.copy(
            trial_dir.parent / "trials.csv",
            trial_dir / f"seen_{os.environ['PHASESWEEP_TRIAL_ID']}.csv",
        )
        print("x=1.0")
        """,
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=3)

    run_experiment(experiment)

    for trial in phase_trials(experiment):
        seen = Path(trial.user_attrs[TRIAL_DIR_ATTR]) / f"seen_{trial.number}.csv"
        with seen.open(newline="") as handle:
            states = {int(row["number"]): row["state"] for row in csv.DictReader(handle)}
        assert states == {
            **{earlier: "COMPLETE" for earlier in range(trial.number)},
            trial.number: "RUNNING",
        }


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.integration
def test_cli_verbose_deepens_run_log_and_leaves_the_console_alone(
    tmp_path: Path, verbose: bool
) -> None:
    """Debug messages and a failure's traceback reach run.log only under ``-v``, never the console."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        n_trials=1,
        max_consecutive_failures=1,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[2])},
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(experiment.model_dump_json())

    result = subprocess.run(
        [str(console_script("phasesweep")), "run", str(config_path), *(["-v"] if verbose else [])],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=20,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "p  trial 0  FAIL  " in result.stderr
    assert "reason: non-zero exit code 3; stderr: second line" in result.stderr
    for internals in ("A new study created", "Trial 0 failed", "Traceback", "JournalFileStorage"):
        assert internals not in result.stderr
    log = run_log_text(experiment)
    assert (" D phasesweep.engine.ledger Using JournalFileStorage" in log) is verbose
    assert ("Traceback (most recent call last):" in log) is verbose


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_run_log_reports_abort_after_its_triggering_trial(tmp_path: Path, n_jobs: int) -> None:
    """The abort stays in its triggering outcome, and the log says that the phase stopped after that trial's progress line."""
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command="false {overrides}",
        n_trials=2,
        n_jobs=n_jobs,
        max_consecutive_failures=1,
        search_space={"x": IntParam(type="int", low=0, high=2)},
    )

    with pytest.raises(NoFeasibleTrialError, match="aborted"):
        run_experiment(experiment)

    study = phase_study(experiment)
    triggering = next(
        trial for trial in study.trials if "abort" in trial.user_attrs[TRIAL_OUTCOME_ATTR]
    )
    abort = triggering.user_attrs[TRIAL_OUTCOME_ATTR]["abort"]
    lines = run_log_text(experiment).splitlines()
    abort_lines = [index for index, line in enumerate(lines) if "phase=p STOPPED:" in line]
    trial_index = next(
        index for index, line in enumerate(lines) if f" p  trial {triggering.number}  " in line
    )
    assert len(abort_lines) == 1
    assert trial_index < abort_lines[0]
    assert abort["cause"] in lines[abort_lines[0]]


def test_rerun_line_names_the_failure_reason_the_trial_table_shows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stale recovery's generic cause never hides the specific failure the trial recorded."""
    experiment = make_experiment()
    study = optuna.create_study(study_name="rerun-reason")
    specific = "non-zero exit code 3: CUDA out of memory"
    add_synthetic_trial(
        study,
        state=optuna.trial.TrialState.FAIL,
        params={"x": 1},
        distributions={"x": optuna.distributions.IntDistribution(0, 10)},
        allocated=True,
        user_attrs={
            FAILURE_REASON_ATTR: specific,
            TRIAL_OUTCOME_ATTR: trial_outcome(
                1,
                "interrupted",
                cause="stale RUNNING trial recovered after its orchestrator stopped",
            ),
        },
    )
    add_synthetic_trial(study, state=optuna.trial.TrialState.WAITING, user_attrs={RERUN_OF_ATTR: 0})
    caplog.set_level(logging.INFO)

    phase = experiment.phases[0]
    identity = _environment_identity(experiment, phase.name, require_wandb_online=False)
    progress._log_reruns(experiment, phase, study, [1], identity=identity)

    (line,) = (r.getMessage() for r in caplog.records if "RERUN of trial 0" in r.getMessage())
    assert specific in line
    assert "stale RUNNING" not in line


@pytest.mark.parametrize("same_environment", [True, False])
def test_only_a_retry_in_the_trials_directory_warns_about_the_runs_it_continues(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, same_environment: bool
) -> None:
    """A W&B aggregate that a rerun would log for its own part alone is warned about when the rerun continues the crashed trial's directory, and not when it adds a listed variable and so starts in a fresh one."""
    experiment = make_experiment(
        persistent=tmp_path,
        metric=Metric(
            name="loss",
            goal="minimize",
            extractor=WandbExtractor(
                type="wandb", entity="e", project="p", metric_key="eval/loss.min"
            ),
        ),
        env={"SCALE": "0.5"},
    )
    phase = experiment.phases[0]
    identity = _environment_identity(experiment, phase.name, require_wandb_online=False)
    recorded = identity if same_environment else replace(identity, digest="0" * 64, tracked={})
    study = optuna.create_study(study_name="rerun-directory")
    add_synthetic_trial(
        study,
        state=optuna.trial.TrialState.FAIL,
        user_attrs={
            RETURN_CODE_ATTR: 1,
            TRIAL_DIR_ATTR: str(tmp_path / "runs/t/p/trial_00000__a0"),
            ATTEMPT_ID_ATTR: "a0",
            TRAINER_ENV_ATTR: dict(recorded.tracked),
            TRAINER_ENV_DIGEST_ATTR: recorded.digest,
            TRIAL_OUTCOME_ATTR: trial_outcome(1, "failed", cause="non-zero exit code 1"),
        },
    )
    add_synthetic_trial(study, state=optuna.trial.TrialState.WAITING, user_attrs={RERUN_OF_ATTR: 0})

    progress._log_reruns(experiment, phase, study, [1], identity=identity)

    assert ("in an earlier attempt's directory" in caplog.text) is same_environment
