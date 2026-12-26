"""A controller killed while it launches a worker, before any payload crossed, strands no trial."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import (
    RERUN_OF_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_attempt_dir,
)
from phasesweep.runtime.reaper import PROCESS_IDENTITY_FILE
from tests.conftest import (
    phase_trials,
    write_experiment_config,
)
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.mcp_helpers import make_mcp_app, stage_dead_run, write_srv_catalog
from tests.recovery_helpers import recover_run_cli
from tests.tracking_helpers import switchable_wandb, wandb_objective_experiment

_GENERATION = "stranded-generation"

# The runner SIGKILLs itself at one launch boundary: ``evidence`` before the tracker reader
# starts in the slot of a trainer that finished, or ``trainer`` before the trainer's process
# identity is written. That one takes the guardian with it, as a reboot or the OOM killer
# does: a guardian that survives sees end-of-file and records ``exited`` itself.
_RUNNER = """
import os, signal, sys
from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
from phasesweep.runtime import process

config, slot, generation_id = sys.argv[1:4]
guardians = []
original_spawn = process._spawn_blocked_supervisor

def spawn(*args, **kwargs):
    if guardians:
        os.kill(os.getpid(), signal.SIGKILL)
    spawned = original_spawn(*args, **kwargs)
    guardians.append(spawned[0])
    return spawned

def write_identity(*args, **kwargs):
    guardians[-1].kill()
    guardians[-1].wait()
    os.kill(os.getpid(), signal.SIGKILL)

process._spawn_blocked_supervisor = spawn
if slot == "trainer":
    process._write_process_identity = write_identity
run_experiment(load_experiment(config), generation_id=generation_id)
"""


def _strand_launch(
    tmp_path: Path, install_sdk: Callable[[str], None], slot: str
) -> tuple[Experiment, Path, Path]:
    """Return the experiment, config file and launch log of a run SIGKILLed at one launch boundary."""
    switchable_wandb(install_sdk, tmp_path)
    experiment, launches = wandb_objective_experiment(tmp_path, n_trials=1)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    runner = subprocess.run(
        [sys.executable, "-c", _RUNNER, str(config), slot, _GENERATION],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert runner.returncode == -9, runner.stderr
    (stranded,) = phase_trials(experiment)
    attempt_dir = _trial_attempt_dir(stranded, _experiment_dir(experiment))
    assert attempt_dir is not None
    assert not (attempt_dir / PROCESS_IDENTITY_FILE).exists()
    assert stranded.state == optuna.trial.TrialState.RUNNING
    return experiment, config, launches


@pytest.mark.integration
def test_trainer_whose_payload_never_crossed_is_interrupted_and_rerun(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """A kill at the trainer's own launch records an interruption, and the rerun completes."""
    experiment, _config, launches = _strand_launch(tmp_path, wandb_worker_sdk, "trainer")
    assert not launches.exists()

    assert run_experiment(experiment)["p"].metric == 1.0

    interrupted, rerun = phase_trials(experiment)
    assert interrupted.state == optuna.trial.TrialState.FAIL
    assert interrupted.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "interrupted"
    assert rerun.state == optuna.trial.TrialState.COMPLETE
    assert rerun.user_attrs[RERUN_OF_ATTR] == 0
    assert launches.read_text() == "launch\n"


@pytest.mark.integration
def test_recover_run_preview_names_a_withheld_payload_and_changes_nothing(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """``mcp recover-run`` previews without writing, then keeps the finished trainer's result."""
    experiment, config, launches = _strand_launch(tmp_path, wandb_worker_sdk, "evidence")
    _app, registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    stage_dead_run(store, _GENERATION, config, "srv", cleanup_uncertain=False)
    before = tree_snapshot(tmp_path / "runs")

    preview = recover_run_cli(registry.state_dir, _GENERATION)

    assert preview.exit_code == 0, preview.output
    assert "Trial 0 of phase 'p': its processes are gone." in preview.output
    assert tree_changes(before, tree_snapshot(tmp_path / "runs")) == {}

    confirmed = recover_run_cli(registry.state_dir, _GENERATION, confirm=True)

    assert confirmed.exit_code == 0, confirmed.output
    (settled,) = phase_trials(experiment)
    assert settled.value == 1.0
    assert launches.read_text() == "launch\n"
