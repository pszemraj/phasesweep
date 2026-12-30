"""What selection and resume still require of a finished trial's files."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, ExecutionContext, Experiment, Metric
from phasesweep.engine.errors import TrialEvidenceMissingError
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _experiment_dir, _last_successful_generation_path, _phase_dir
from phasesweep.engine.read import inspect_status, read_result
from phasesweep.engine.state import _trial_attempt_dir
from phasesweep.evidence.models import JsonExtractor, WandbExtractor
from tests.conftest import (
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
