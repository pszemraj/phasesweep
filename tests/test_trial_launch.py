"""What a trainer receives at launch, and what happens to it when its guardian dies."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import signal
import stat
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

import phasesweep.runtime.process as process
from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import RERUN_OF_ATTR, TRIAL_DIR_ATTR, _trial_attempt_dir
from phasesweep.engine.trial import (
    ProcessResult,
    _environment_identity,
    launch_trial,
    prepare_trainer_input,
)
from phasesweep.runtime.supervisor import group_alive
from tests.conftest import make_experiment, phase_trials, write_trainer


def _trainer_that_records_its_launch(tmp_path: Path) -> Path:
    """Write a trainer that dumps its arguments and environment to ``launch.json`` and scores."""
    return write_trainer(
        tmp_path / "trainer.py",
        f"""
        import json, os, sys
        with open({str(tmp_path / "launch.json")!r}, "w") as out:
            json.dump({{"argv": sys.argv[1:], "env": dict(os.environ)}}, out)
        print("x=1.0")
        """,
    )


def test_launch_trial_cuda_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Leased indices reach the trainer under the PCI bus order their host locks are named in, over a configured order."""
    received: dict[str, str] = {}

    def record_launch(_command: str, *, env: dict[str, str], **_kwargs: object) -> ProcessResult:
        received.update(env)
        return ProcessResult(return_code=0, timed_out=False, pid=1, duration_seconds=0.0)

    monkeypatch.setattr("phasesweep.engine.trial.run_supervised", record_launch)
    experiment = make_experiment(env={"CUDA_DEVICE_ORDER": "FASTEST_FIRST"})
    trial_dir, attempt_dir = tmp_path / "trial_0", tmp_path / "attempt"
    trial_dir.mkdir()
    attempt_dir.mkdir()
    launch_trial(
        experiment=experiment,
        phase_name="p",
        trial_id=0,
        generation_id="generation",
        attempt_id="attempt",
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        timeout_seconds=None,
        gpu_id="2,3",
        gpu_lease_fds=(),
        prepared_input=prepare_trainer_input(
            experiment=experiment,
            phase_name="p",
            trial_id=0,
            attempt_id="attempt",
            trial_dir=trial_dir,
            overrides={},
        ),
        environment_identity=_environment_identity(experiment, "p"),
    )

    assert received["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert received["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


@pytest.mark.integration
def test_the_trainer_reads_one_complete_yaml_config(tmp_path: Path) -> None:
    """The file holds the base config with the trial's overrides applied; a runtime placeholder is filled in a base value and stays literal in an override."""
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"python {_trainer_that_records_its_launch(tmp_path)} --config {{config_path}}",
        override_format="yaml_file",
        trainer_config={
            "model": {"depth": 4, "width": 128},
            "output_dir": "{trial_dir}/outputs",
        },
        n_trials=1,
        search_space={},
        fixed_overrides={"model.depth": 8, "run_label": "{trial_dir}"},
    )

    run_experiment(experiment)

    launch = json.loads((tmp_path / "launch.json").read_text())
    flag, config_path = launch["argv"]
    trial_dir = launch["env"]["PHASESWEEP_TRIAL_DIR"]
    assert flag == "--config"
    assert yaml.safe_load(Path(config_path).read_text()) == {
        "model": {"depth": 8, "width": 128},
        "output_dir": f"{trial_dir}/outputs",
        "run_label": "{trial_dir}",
    }
    digest = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
    assert launch["env"]["PHASESWEEP_OVERRIDES_SHA256"] == digest


@pytest.mark.integration
def test_the_trainer_receives_only_listed_and_configured_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside the base names a trainer gets what ``env`` sets and ``inherit_env`` lists, no other variable of the shell, and ``record_env: true`` stores exactly that for the owner alone."""
    monkeypatch.setenv("PHASESWEEP_TEST_SECRET", "leak")
    monkeypatch.setenv("PHASESWEEP_TEST_LISTED", "listed")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_trainer_that_records_its_launch(tmp_path),
        n_trials=1,
        env={"CONFIGURED": "value"},
        execution=ExecutionContext(inherit_env=["PHASESWEEP_TEST_LISTED"], record_env=True),
    )

    run_experiment(experiment)

    received = json.loads((tmp_path / "launch.json").read_text())["env"]
    assert "PHASESWEEP_TEST_SECRET" not in received
    assert (received["PHASESWEEP_TEST_LISTED"], received["CONFIGURED"]) == ("listed", "value")
    assert received["PATH"] == os.environ["PATH"]
    attempt_dir = _trial_attempt_dir(phase_trials(experiment)[0], _experiment_dir(experiment))
    assert attempt_dir is not None
    record = attempt_dir / "environment.json"
    assert json.loads(record.read_text())["env"].items() <= received.items()
    assert stat.S_IMODE(record.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("stderr", "hinted", "named"),
    [
        ("ModuleNotFoundError: No module named 'x'", True, None),
        ("KeyError: 'HF_TOKEN'", True, "HF_TOKEN"),
        ("AssertionError: loss is NaN", False, None),
    ],
)
@pytest.mark.integration
def test_a_crash_over_a_missing_variable_says_what_the_trainer_received(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stderr: str,
    hinted: bool,
    named: str | None,
) -> None:
    """A last stderr line that suggests a missing variable, tool or module logs the names the trainer got, never a value, and a missing credential names ``passthrough_env``, which lets it rotate."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    monkeypatch.setenv("MY_PASS_TOKEN", "s3cret-value")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trainer(tmp_path / "trainer.py", f"raise SystemExit({stderr!r})"),
        n_trials=1,
        gpu_policy="none",
        execution=ExecutionContext(passthrough_env=["MY_PASS_TOKEN"]),
    )

    with (
        caplog.at_level(logging.WARNING, logger="phasesweep.engine.trial"),
        pytest.raises(NoFeasibleTrialError),
    ):
        run_experiment(experiment)

    hints = [
        r.getMessage() for r in caplog.records if "the trainer received only" in r.getMessage()
    ]
    assert len(hints) == int(hinted)
    for hint in hints:
        assert "MY_PASS_TOKEN" in hint and "s3cret-value" not in hint
        assert (f"List {named} in execution.passthrough_env" in hint) is (named is not None)


@pytest.mark.integration
def test_guardian_sigkill_interrupts_its_trial_which_reruns_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer whose guardian was killed is stopped, and its trial is interrupted, not failed, and reruns in its directory in the same run."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os, signal, time
        from pathlib import Path
        marker = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "guardian-killed"
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0" and not marker.exists():
            marker.touch()
            print("x=0.25", flush=True)
            os.kill(os.getppid(), signal.SIGKILL)
            time.sleep(60)
        print("x=0.5")
        """,
    )
    experiment: Experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"exec {shlex.quote(sys.executable)} {shlex.quote(str(trainer))} {{overrides}}",
        n_trials=2,
        max_consecutive_failures=2,
        gpu_policy="none",
    )
    terminate = process._terminate_process_groups
    stopped: list[int] = []

    def record_stopped(
        pgids: tuple[int, ...],
        *,
        grace_seconds: float,
        guardians: Mapping[int, subprocess.Popen[bytes]] | None = None,
        cancel_signal: int = signal.SIGTERM,
    ) -> dict[int, bool]:
        stopped.extend(pgids)
        return terminate(
            pgids, grace_seconds=grace_seconds, guardians=guardians, cancel_signal=cancel_signal
        )

    monkeypatch.setattr(process, "_terminate_process_groups", record_stopped)

    winner = run_experiment(experiment)["p"]

    first, second, rerun = phase_trials(experiment)
    assert [_trial_run_state(trial) for trial in (first, second, rerun)] == [
        "INTERRUPTED",
        "COMPLETE",
        "COMPLETE",
    ]
    assert rerun.user_attrs[RERUN_OF_ATTR] == first.number
    assert rerun.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
    assert winner.metric == 0.5
    (trainer_group,) = stopped
    assert not group_alive(trainer_group)
