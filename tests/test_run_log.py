"""``run.log`` and ``trials.csv`` carry one entry per finished trial, the process-free progress stream."""

from __future__ import annotations

import csv
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Metric
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine import progress
from phasesweep.engine.paths import _phase_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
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
    make_experiment,
    phase_trials,
    run_log_text,
    study_name,
    trial_outcome,
    write_trainer,
)


def _x_trainer(tmp_path: Path) -> Path:
    """Write a trainer that logs ``x=<10.5 * --x>`` and fails on a missing module for ``--x`` 2 and 3."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys

        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        if args.x in (2, 3):
            print(f"loading model\\nModuleNotFoundError: No module named 'm{args.x}'", file=sys.stderr)
            sys.exit(1)
        print(f"x={args.x * 10.5}")
        """,
    )


@pytest.mark.integration
def test_run_log_records_one_line_per_finished_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each trial logs its start, then its state and progress, with a failure's stderr cause as in ``trials.csv`` or the bound an infeasible one missed; the environment hint for a missing module prints once."""
    monkeypatch.setattr(progress, "_WARNED", set())
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        metric=bounded_metric(max=50),
        n_trials=4,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 5])},
    )

    run_experiment(experiment)

    log = run_log_text(experiment)
    states = re.findall(r" p  trial (\d+)  ([A-Z]+)  ", log)
    with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
        rows = {row["number"]: row for row in csv.DictReader(handle)}
    for trial in phase_trials(experiment):
        number, x = str(trial.number), trial.params["x"]
        state = {1: "COMPLETE", 5: "INFEASIBLE"}.get(x, "FAIL")
        assert [seen for of, seen in states if of == number] == ["RUNNING", state]
        (line,) = re.findall(rf" p  trial {number}  {state}  .*", log)
        assert f"  {trial.number + 1}/4  x={x}" in line
        if state == "FAIL":
            cause = f"non-zero exit code 1; stderr: ModuleNotFoundError: No module named 'm{x}'"
            assert line.endswith(f"  reason: {cause}")
            assert rows[number][f"user_attr:{FAILURE_REASON_ATTR}"] == cause
        elif state == "INFEASIBLE":
            assert "objective 52.5" in line and "reason: outside the metric bounds" in line
        else:
            assert "objective 10.5" in line and "reason:" not in line
    assert sum("execution.inherit_env" in line for line in log.splitlines()) == 1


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


@pytest.mark.integration
def test_cli_verbose_deepens_run_log_and_leaves_the_console_alone(tmp_path: Path) -> None:
    """Under ``-v`` a failure's traceback reaches run.log and never the console."""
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
        [str(console_script("phasesweep")), "run", str(config_path), "-v"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=20,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "p  trial 0  FAIL  " in result.stderr
    assert "Traceback" not in result.stderr
    assert "Traceback (most recent call last):" in run_log_text(experiment)


@pytest.mark.parametrize("same_environment", [True, False])
def test_only_a_retry_in_the_trials_directory_warns_about_the_runs_it_continues(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, same_environment: bool
) -> None:
    """A W&B aggregate that a rerun would log for its own part alone is warned about when the rerun continues the crashed trial's directory, not when a changed environment starts it in a fresh one."""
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
        n_trials=2,
        search_space={},
        fixed_overrides={"x": 1},
    )
    phase = experiment.phases[0]
    identity = _environment_identity(experiment, phase.name, require_wandb_online=False)
    recorded = identity if same_environment else replace(identity, digest="0" * 64, tracked={})
    study = optuna.create_study(study_name=study_name(experiment))
    add_synthetic_trial(
        study,
        state=optuna.trial.TrialState.FAIL,
        generation_id="generation-test",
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

    assert ("eval/loss.min of trial 1 covers only its rerun" in caplog.text) is same_environment
