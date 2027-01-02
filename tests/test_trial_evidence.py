"""What selection and resume still require of a finished trial's files."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, ExecutionContext, Experiment, Metric
from phasesweep.engine.errors import StudyStorageUnavailableError, TrialEvidenceMissingError
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _experiment_dir, _last_successful_generation_path, _phase_dir
from phasesweep.engine.read import inspect_status, read_result
from phasesweep.engine.state import _trial_attempt_dir
from phasesweep.evidence.models import JsonExtractor, RequiredFileGate, WandbExtractor
from tests.conftest import (
    addressed_phase_study,
    count_launches,
    make_experiment,
    phase_trials,
    write_call_indexed_trainer,
    write_flaky_trainer,
    write_trainer,
)

pytestmark = pytest.mark.integration


def test_unrelated_nonfinite_trainer_metric_keeps_the_better_trial(tmp_path: Path) -> None:
    """A finite loss wins even if the same evaluation found a correlation undefined."""
    trainer, launches = write_call_indexed_trainer(
        tmp_path,
        """
        import json, os

        metrics = (
            {"eval_loss": 0.30, "eval_pearson": float("nan")}
            if seen == 0 else {"eval_loss": 0.777, "eval_pearson": 0.50}
        )
        directory = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        (directory / "eval_results.json").write_text(json.dumps(metrics), encoding="utf-8")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(
            extractor=JsonExtractor(type="json", path="eval_results.json", key="eval_loss")
        ),
        n_trials=2,
    )

    winner = run_experiment(experiment)["p"]

    assert count_launches(launches) == 2
    assert [trial.value for trial in phase_trials(experiment)] == [0.30, 0.777]
    assert (winner.trial_number, winner.metric) == (0, 0.30)


def test_a_captured_wandb_value_replays_without_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """The trainer logs to the run named after its attempt, whatever the shell names, and the value and constraint read from it stand when W&B is unreachable later."""
    wandb_worker_sdk("""
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                return type("Run", (), {"state": "finished", "summary_metrics":
                    {"eval/loss": 0.25, "memory": 3.0, "_step": 9},
                    "history_keys": {"lastStep": 9, "keys": {
                        "eval/loss": {"typeCounts": [{"count": 2}]},
                        "_step": {"typeCounts": [{"count": 2}]} }},
                    "load": lambda self, force=False: None,
                    "history": lambda self, **kwargs: [{"eval/loss": 0.25, "_step": 9}]})()
    """)
    receipt = tmp_path / "receipt.json"
    trainer = write_trainer(
        tmp_path,
        f"""
        import json, os
        with open({str(receipt)!r}, "w") as out:
            json.dump([os.environ["WANDB_RUN_ID"], os.environ["WANDB_PROJECT"]], out)
        """,
    )
    objective = WandbExtractor(
        type="wandb",
        entity="e",
        project="p",
        base_url="https://example.test",
        metric_key="eval/loss",
        poll_seconds=0.01,
        timeout_seconds=5,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"{sys.executable} {trainer} {{overrides}}",
        metric=Metric(extractor=objective),
        constraints=[
            Constraint(
                name="memory",
                max=5,
                extractor=objective.model_copy(update={"metric_key": "memory"}),
            )
        ],
        execution=ExecutionContext(inherit_env="none"),
        n_trials=1,
    )
    monkeypatch.setenv("WANDB_RUN_ID", "ambient-old-run")
    monkeypatch.setenv("WANDB_PROJECT", "ambient-old-project")

    winner = run_experiment(experiment)["p"]

    assert (winner.metric, winner.constraints) == (0.25, {"memory": 3.0})
    assert json.loads(receipt.read_text()) == [winner.attempt_id, "p"]

    wandb_worker_sdk("raise AssertionError('remote access after publication')")
    monkeypatch.setitem(sys.modules, "wandb", None)
    assert len(read_result(experiment)[1]) == 1
    assert run_experiment(experiment)["p"].attempt_id == winner.attempt_id


def _experiment(tmp_path: Path, *, n_trials: int = 2) -> tuple[Experiment, Path]:
    """Build a one-phase study whose trials tie, so trial 0 wins, and the log of its launches."""
    trainer, launches = write_flaky_trainer(tmp_path, failures=0)
    return make_experiment(persistent=tmp_path, trainer=trainer, n_trials=n_trials), launches


def _trial_dir(experiment: Experiment, number: int) -> Path:
    """Return the directory of one trial of phase ``p``."""
    (directory,) = _phase_dir(experiment, "p").glob(f"trial_{number:05d}__*")
    return directory


@pytest.mark.parametrize("number", [0, 1], ids=["winner", "loser"])
def test_a_trial_without_its_directory_keeps_its_rank_in_every_command(
    tmp_path: Path, number: int
) -> None:
    """A winner or loser whose directory the user deleted keeps its value and rank, and a top-up launches only its one new trial."""
    experiment, launches = _experiment(tmp_path)
    run_experiment(experiment)
    shutil.rmtree(_trial_dir(experiment, number))
    topup, _ = _experiment(tmp_path, n_trials=3)

    run_experiment(topup, dry_run=True)
    assert inspect_status(topup, validate_ledger(topup)).refusals == {}
    assert run_experiment(topup)["p"].trial_number == 0

    assert count_launches(launches) == 3
    assert [trial.value for trial in phase_trials(topup)] == [1.0, 1.0, 1.0]


def test_a_trainer_that_clears_its_output_directory_keeps_each_score(tmp_path: Path) -> None:
    """The trainer can recreate its output directory without losing scores or costing new trials."""
    trainer, launches = write_call_indexed_trainer(
        tmp_path,
        """
        import json, os, shutil

        directory = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        shutil.rmtree(directory)
        directory.mkdir()
        (directory / "r.json").write_text(json.dumps({"loss": seen + 1}), encoding="utf-8")
        """,
    )
    extractor = JsonExtractor(type="json", path="r.json", key="loss")
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=Metric(extractor=extractor), n_trials=2
    )

    winner = run_experiment(experiment)["p"]

    assert not (_trial_dir(experiment, 0) / "overrides_resolved.json").exists()
    assert (winner.trial_number, winner.metric) == (0, 1.0)
    run_experiment(experiment, dry_run=True)
    assert inspect_status(experiment, validate_ledger(experiment)).refusals == {}
    assert run_experiment(experiment)["p"].attempt_id == winner.attempt_id
    assert count_launches(launches) == 2
    assert [trial.value for trial in phase_trials(experiment)] == [1.0, 2.0]


@pytest.mark.parametrize("edit", ["gate", "key"])
def test_rerunning_the_winner_command_keeps_the_original_reading(tmp_path: Path, edit: str) -> None:
    """New readings use the original files even if a hand run overwrites the winner's outputs."""
    trainer, launches = write_call_indexed_trainer(
        tmp_path,
        """
        import argparse, json

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        args, _ = parser.parse_known_args()
        values = [(0.30, 0.20), (0.777, 0.60), (0.95, 0.99)]
        loss, error = values[seen]
        args.out.write_text(json.dumps({"loss": loss, "error": error}), encoding="utf-8")
        args.out.with_name("cost.json").write_text(json.dumps({"cost": seen + 1}))
        """,
    )
    extractor = JsonExtractor(type="json", path="r.json", key="loss")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(extractor=extractor),
        constraints=[
            Constraint(
                name="cost",
                max=4,
                extractor=JsonExtractor(type="json", path="cost.json", key="cost"),
            )
        ],
        n_trials=2,
    )
    winner = run_experiment(experiment)["p"]
    recorded, other = phase_trials(experiment)
    attempt = _trial_attempt_dir(recorded, _experiment_dir(experiment))
    assert attempt is not None
    command = (attempt / "command.txt").read_text(encoding="utf-8")
    subprocess.run(shlex.split(command), cwd=tmp_path, check=True, timeout=10)
    metrics = (_trial_dir(experiment, 0) / "r.json").read_text(encoding="utf-8")
    assert json.loads(metrics) == {"loss": 0.95, "error": 0.99}

    run_experiment(experiment, dry_run=True)
    assert inspect_status(experiment, validate_ledger(experiment)).refusals == {}
    replayed = run_experiment(experiment)["p"]
    assert (replayed.attempt_id, replayed.metric) == (winner.attempt_id, 0.30)
    assert [trial.value for trial in phase_trials(experiment)] == [0.30, 0.777]

    if edit == "key":
        changed = experiment.model_copy(
            update={"metric": Metric(extractor=extractor.model_copy(update={"key": "error"}))}
        )
    else:
        gate = RequiredFileGate(type="required_file", path="r.json")
        phase = experiment.phase("p").model_copy(update={"gates": [gate]})
        changed = experiment.model_copy(update={"phases": [phase]})
    changed_winner = run_experiment(changed)["p"]
    expected = (0.20, 0.60) if edit == "key" else (0.30, 0.777)
    assert (changed_winner.attempt_id, changed_winner.metric) == (winner.attempt_id, expected[0])
    assert changed_winner.constraints == {"cost": 1}
    reread, untouched = addressed_phase_study(changed).get_trials(deepcopy=False)
    assert (reread.params, reread.value) == (recorded.params, expected[0])
    assert (untouched.params, untouched.value) == (other.params, expected[1])

    for trial in (recorded, other):
        path = _trial_dir(experiment, trial.number) / "evaluation.json"
        path.write_text(json.dumps({"loss": 2 - trial.number}))
    evaluated = experiment.model_copy(
        update={
            "metric": Metric(extractor=extractor.model_copy(update={"path": "evaluation.json"}))
        }
    )
    assert run_experiment(evaluated)["p"].trial_number == other.number
    assert run_experiment(experiment)["p"].metric == 0.30
    assert count_launches(launches) == 3


def test_recovery_retains_a_measurement_without_relaunching_after_a_copy_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed evidence write leaves finished training for the next run to record and reuse."""
    trainer, launches = write_call_indexed_trainer(
        tmp_path,
        """
        import os
        output = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "r.json"
        output.write_text('{"loss": 1, "error": 2}')
        """,
    )
    extractor = JsonExtractor(type="json", path="r.json", key="loss")
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=Metric(extractor=extractor), n_trials=1
    )

    def no_space(*args: object, **kwargs: object) -> None:
        raise OSError("no space for measured files")

    with monkeypatch.context() as patch:
        patch.setattr("phasesweep.engine.evidence.NamedTemporaryFile", no_space)
        with pytest.raises(StudyStorageUnavailableError, match="no space for measured files"):
            run_experiment(experiment)
    assert count_launches(launches) == 1
    recovered = run_experiment(experiment)["p"]
    assert recovered.metric == 1
    (_trial_dir(experiment, 0) / "r.json").write_text('{"loss": 3, "error": 4}')
    changed = experiment.model_copy(
        update={"metric": Metric(extractor=extractor.model_copy(update={"key": "error"}))}
    )
    reread = run_experiment(changed)["p"]
    assert (reread.attempt_id, reread.metric) == (recovered.attempt_id, 2)
    assert count_launches(launches) == 1


def test_a_winner_whose_log_changed_is_never_published_again(tmp_path: Path) -> None:
    """A winner whose captured log no longer holds the bytes that were scored is never published again."""
    experiment, launches = _experiment(tmp_path)
    run_experiment(experiment)
    pointer = _last_successful_generation_path(experiment).read_bytes()
    attempt_dir = _trial_attempt_dir(phase_trials(experiment)[0], _experiment_dir(experiment))
    assert attempt_dir is not None
    log = attempt_dir / "stdout.log"
    log.write_bytes(log.read_bytes().replace(b"1.0", b"0.1"))

    with pytest.raises(TrialEvidenceMissingError):
        run_experiment(experiment)
    assert count_launches(launches) == 2
    assert _last_successful_generation_path(experiment).read_bytes() == pointer
