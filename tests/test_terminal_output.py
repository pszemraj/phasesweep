"""What the CLI leaves a terminal: a pasteable fix command, and runs whose stderr or terminal goes away."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import PhaseTrialsFailedError
from phasesweep.runtime.process import fd_ready
from tests.conftest import (
    console_script,
    invoke_cli_boundary,
    make_experiment,
    terminal_stream,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id


def test_a_fix_steps_command_stays_whole_and_flush_left_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The diagnosis wraps under its label, while a command the fix step sets off is pasted, so it prints whole and unindented."""
    command = (
        "phasesweep sync-tracking /srv/experiments/sweeps/learning-rate.yaml "
        "--set mlflow.timeout_seconds=30 --generation 0123abcd"
    )

    def refuse(_path: Path, **_: object) -> Experiment:
        raise PhaseTrialsFailedError(
            "MLflow results are still pending after every retry the config allows.",
            remediation=f"Send them with:\n{command}",
        )

    monkeypatch.setattr("phasesweep.cli.load_experiment", refuse)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    with terminal_stream("stderr", 60) as stderr:
        status = invoke_cli_boundary(["run", str(config_path)], monkeypatch)

    assert status == 1
    assert stderr.text.split("\n") == [
        "phasesweep: MLflow results are still pending after every",
        "            retry the config allows.",
        "fix: Send them with:",
        command,
        "",
    ]


@pytest.mark.integration
def test_a_run_started_with_stderr_closed_publishes_without_writing_to_stdout(
    tmp_path: Path,
) -> None:
    """Closing stderr at launch preserves publication and keeps stdout empty."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1, gpu_policy="none"
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    # Close the descriptor before exec so the CLI starts with sys.stderr unset.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; os.close(2); os.execv(sys.argv[1], sys.argv[1:])",
            str(console_script("phasesweep")),
            "run",
            str(config),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert published_generation_id(experiment) is not None


# Makes the pseudo-terminal its controlling terminal and standard streams, sets SIGHUP's
# disposition, then execs the command, as a shell on that terminal starts what is typed into it.
_ON_TERMINAL = (
    "import os, signal, sys\n"
    "os.login_tty(int(sys.argv[1]))\n"
    "signal.signal(signal.SIGHUP, signal.Handlers[sys.argv[2]])\n"
    "os.execv(sys.argv[3], sys.argv[3:])\n"
)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sighup", "status"),
    [("SIG_DFL", 128 + signal.SIGHUP), ("SIG_IGN", 0)],
    ids=["hangup-stops-the-run", "hangup-ignored"],
)
def test_a_terminal_closed_mid_trial_leaves_the_runs_own_exit_status(
    tmp_path: Path, sighup: str, status: int
) -> None:
    """Every write after a dropped SSH session fails, yet the run its hangup stops exits 129, and one that ignores the hangup completes and exits 0."""
    reached, release = tmp_path / "reached", tmp_path / "release"
    trainer = write_trainer(
        tmp_path / "gated_train.py",
        f"""
        import time
        from pathlib import Path
        Path({str(reached)!r}).touch()
        while not Path({str(release)!r}).exists():
            time.sleep(0.05)
        print("x=0.5")
        """,
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs", trainer=trainer, n_trials=1, gpu_policy="none"
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    master, slave = os.openpty()
    try:
        run = subprocess.Popen(
            [sys.executable, "-c", _ON_TERMINAL, str(slave), sighup]
            + [str(console_script("phasesweep")), "run", str(config)],
            pass_fds=(slave,),
        )
    finally:
        os.close(slave)
    try:
        deadline = time.monotonic() + 60
        while not reached.exists():
            assert run.poll() is None, f"run exited ({run.returncode}) before its trial started"
            assert time.monotonic() < deadline, "the trial never started"
            # Drain startup output so a full PTY cannot prevent the trainer from starting.
            if fd_ready(master, timeout=0.05):
                os.read(master, 65536)
        os.close(master)
        master = -1
        if sighup == "SIG_IGN":
            # The run outlives the hangup, so its trial finishes once released.
            release.touch()
        assert run.wait(timeout=60) == status
    finally:
        if master != -1:
            os.close(master)
        release.touch()
        if run.poll() is None:
            run.kill()
            run.wait(timeout=10)
