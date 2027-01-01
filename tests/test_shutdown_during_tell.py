"""A shutdown during a trial, even while Optuna records it, stops the run as that shutdown with its trials settled, and the next run completes."""

from __future__ import annotations

import csv
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.paths import _phase_dir
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
)
from tests.conftest import (
    console_script,
    interrupt_self_after,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_trainer,
)

# Runs the CLI with Optuna's tell wrapped so that the first call sends this process SIGINT
# before or after the real tell. os.kill services a signal sent to its own process before
# it returns, so the real handler raises inside the wrapper, where Optuna's finally block
# then raises UnboundLocalError over it.
_RUN_WITH_SIGINT_IN_TELL = r"""
import os, signal, sys
import optuna.study._optimize as optimize
from phasesweep.cli import main

when, config = sys.argv[1], sys.argv[2]
real_tell = optimize._tell_with_warning
interrupted = False

def tell(**kwargs):
    global interrupted
    if interrupted:
        return real_tell(**kwargs)
    interrupted = True
    if when == "before":
        os.kill(os.getpid(), signal.SIGINT)
    told = real_tell(**kwargs)
    os.kill(os.getpid(), signal.SIGINT)
    return told

optimize._tell_with_warning = tell
sys.argv = ["phasesweep", "run", config]
main()
"""


def _counting_experiment(tmp_path: Path) -> tuple[Experiment, Path]:
    """Build a persistent two-trial experiment whose trainer records each start.

    :param Path tmp_path: Directory holding the ledger, the workdir and the start log.
    :return tuple[Experiment, Path]: The experiment and the file each trainer start appends
        its trial directory name to.
    """
    starts = tmp_path / "starts.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out")
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        with open({str(starts)!r}, "a") as handle:
            handle.write(Path(args.out).parent.name + "\\n")
        print(f"x={{args.x}}")
        """,
    )
    # A handwritten config can omit both the storage and the entire sampler.
    experiment = make_experiment(workdir=tmp_path / "runs", trainer=trainer, n_trials=2)
    settings = experiment.model_dump(exclude={"storage": True, "phases": {0: {"sampler"}}})
    return Experiment.model_validate(settings), starts


def _assert_completed_with_one_start_each(experiment: Experiment, starts: Path) -> None:
    """Require every trial COMPLETE with the objective of its one and only training.

    :param Experiment experiment: The experiment whose ledger is read.
    :param Path starts: The trainer's start log.
    """
    trials = phase_trials(experiment)
    assert [t.state.name for t in trials] == ["COMPLETE", "COMPLETE"]
    # The trainer reports its x, so the value is the one its single training produced.
    assert [t.value for t in trials] == [t.params["x"] for t in trials]
    names = starts.read_text().splitlines()
    assert sorted(name.split("__")[0] for name in names) == ["trial_00000", "trial_00001"]


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_sigint_during_an_in_memory_trial_leaves_trials_csv_with_its_settled_trial(
    tmp_path: Path,
) -> None:
    """SIGINT while an in-memory trial trains leaves no RUNNING row: reconciliation settles the study the run still holds and writes its CSV."""
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import time
        from pathlib import Path
        Path({str(started)!r}).touch()
        time.sleep(60)
        """,
    )
    experiment = make_experiment(workdir=tmp_path / "runs", trainer=trainer, n_trials=1)

    sender = threading.Thread(target=interrupt_self_after, args=(started.exists,), daemon=True)
    sender.start()
    with pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment)
    sender.join(timeout=5.0)

    with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
        assert [row["state"] for row in csv.DictReader(handle)] == ["INTERRUPTED"]


@pytest.mark.integration
@pytest.mark.parametrize("when", ["before", "after"], ids=["before-tell", "after-tell"])
def test_sigint_during_optuna_tell_exits_130_and_the_rerun_completes(
    tmp_path: Path, when: str
) -> None:
    """SIGINT while Optuna records trial 0 exits 130 with the stop line and no traceback; rerunning finishes every trial without retraining."""
    experiment, starts = _counting_experiment(tmp_path)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)

    stopped = subprocess.run(
        [sys.executable, "-c", _RUN_WITH_SIGINT_IN_TELL, when, str(config)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = stopped.stdout + stopped.stderr
    assert stopped.returncode == 128 + signal.SIGINT, output
    assert "Interrupted (SIGINT)" in output
    assert "phasesweep: stopped. Rerun the same command to resume" in output
    assert "Traceback" not in output
    assert "internal error" not in output

    resumed = subprocess.run(
        [str(console_script("phasesweep")), "run", str(config)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    run_experiment(experiment)
    assert experiment.storage == "auto"
    assert experiment.phases[0].sampler.seed == 0
    _assert_completed_with_one_start_each(experiment, starts)
