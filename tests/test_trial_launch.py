"""Trial launch environment, pipe behavior, and the pre-launch barrier."""

from __future__ import annotations

import ast
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import resource
import shlex
import signal
import stat
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import IO, TypedDict

import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _attempt_dir, _experiment_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FAILURE_REASON_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    _trial_attempt_dir,
)
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    ExecutedTrial,
    TrialExecutionError,
    TrialResult,
    _environment_identity,
    extract_trial_result,
    launch_trial,
    prepare_trainer_input,
)
from phasesweep.evidence.models import Gate, JsonEnvelopeExtractor
from phasesweep.runtime import supervisor
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import ProcessResult, fd_ready, read_attempt_lifecycle
from tests.conftest import make_experiment, make_trial_context, phase_study, write_trainer

#: Every module ``runtime/supervisor.py`` may import. It runs before the trial's
#: process identity exists, so anything else it loaded could start code that
#: cleanup can never find.
SUPERVISOR_IMPORT_ALLOWLIST = frozenset(
    {
        "__future__",
        "contextlib",
        "ctypes",
        "json",
        "os",
        "pathlib",
        "signal",
        "sys",
        "tempfile",
        "time",
        "types",
    }
)


def _launch_attempt_dir(tmp_path: Path) -> Path:
    """Return the attempt directory ``_capture_launch_env`` launches into.

    :param Path tmp_path: Directory holding the launched trial directory ``trial_0``.
    :return Path: Attempt directory of ``attempt-test``, beside the trial directory.
    """
    return _attempt_dir(tmp_path, "attempt-test")


class _ExperimentFields(TypedDict, total=False):
    """Experiment and default-phase fields ``_capture_launch_env`` forwards to ``make_experiment``."""

    trial_command: str
    override_format: str
    trainer_config: JsonObject
    gates: list[Gate]


def _capture_launch_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    experiment_env: dict[str, str] | None = None,
    execution: ExecutionContext | None = None,
    metric: Metric | None = None,
    gpu_id: str | None = "2",
    gpu_lease_fds: tuple[int, ...] = (),
    experiment_kwargs: _ExperimentFields | None = None,
    overrides: JsonObject | None = None,
    environment_identity: EnvironmentIdentity | None = None,
    experiment: Experiment | None = None,
) -> dict[str, object]:
    captured: dict[str, object] = {}

    def fake_run_supervised(
        _cmd: str,
        *,
        env: dict[str, str],
        stdout: IO[str],
        stderr: IO[str],
        timeout: float | None,
        attempt_dir: Path,
        attempt_id: str,
        wallclock_deadline: float | None = None,
        cwd: str | None = None,
        held_lock_fds: tuple[int, ...] = (),
    ) -> ProcessResult:
        captured.update(env)
        captured["process_env"] = dict(env)
        captured["command"] = _cmd
        captured["run_supervised_attempt_id"] = attempt_id
        if cwd is not None:
            captured["run_supervised_cwd"] = cwd
        captured["gpu_lease_fds"] = held_lock_fds
        return ProcessResult(
            return_code=0,
            timed_out=False,
            pid=12345,
            duration_seconds=0.0,
        )

    monkeypatch.setattr("phasesweep.engine.trial.run_supervised", fake_run_supervised)
    experiment = experiment or make_experiment(
        env=experiment_env,
        execution=execution,
        metric=metric,
        **(experiment_kwargs or {}),
    )
    trial_overrides = {} if overrides is None else overrides
    (tmp_path / "trial_0").mkdir(parents=True)
    _launch_attempt_dir(tmp_path).mkdir(parents=True)
    prepared = prepare_trainer_input(
        experiment=experiment,
        phase_name="p",
        trial_id=0,
        attempt_id="attempt-test",
        trial_dir=tmp_path / "trial_0",
        overrides=trial_overrides,
    )
    launch_trial(
        experiment=experiment,
        phase_name="p",
        trial_id=0,
        generation_id="generation-test",
        attempt_id="attempt-test",
        trial_dir=tmp_path / "trial_0",
        attempt_dir=_launch_attempt_dir(tmp_path),
        timeout_seconds=None,
        gpu_id=gpu_id,
        gpu_lease_fds=gpu_lease_fds,
        prepared_input=prepared,
        environment_identity=(
            _environment_identity(experiment, "p")
            if environment_identity is None
            else environment_identity
        ),
    )
    captured["trainer_input"] = prepared.record
    return captured


@pytest.mark.parametrize(
    ("experiment_env", "gpu_id", "expected_visible", "expected_order"),
    [
        pytest.param(None, "2", "2", "PCI_BUS_ID", id="default-order"),
        pytest.param(
            {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"},
            "2,3",
            "2,3",
            "PCI_BUS_ID",
            id="forces-lock-compatible-order",
        ),
    ],
)
def test_launch_trial_cuda_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    experiment_env: dict[str, str] | None,
    gpu_id: str,
    expected_visible: str,
    expected_order: str,
) -> None:
    """Leased indices reach the trainer under the PCI bus order their host locks are named in, over a configured order."""
    env = _capture_launch_env(
        tmp_path,
        monkeypatch,
        experiment_env=experiment_env,
        gpu_id=gpu_id,
    )

    assert env["CUDA_VISIBLE_DEVICES"] == expected_visible
    assert env["CUDA_DEVICE_ORDER"] == expected_order
    assert env["PHASESWEEP_GENERATION_ID"] == "generation-test"
    assert env["PHASESWEEP_ATTEMPT_ID"] == "attempt-test"
    assert env["PHASESWEEP_OVERRIDES_SHA256"] == hashlib.sha256(b"{}\n").hexdigest()
    assert env["PHASESWEEP_RUN_NAME"].endswith("-attempt-test")
    assert env["run_supervised_attempt_id"] == "attempt-test"


def test_launch_trial_hashes_and_passes_complete_trainer_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default boundary gives the trainer one complete, identity-bound YAML."""
    trial_dir = tmp_path / "trial_0"
    captured = _capture_launch_env(
        tmp_path,
        monkeypatch,
        gpu_id=None,
        experiment_kwargs={
            "trial_command": "python train.py --config {config_path}",
            "override_format": "yaml_file",
            "trainer_config": {
                "model": {"depth": 4, "width": 128},
                "output_dir": "{trial_dir}/outputs",
            },
        },
        overrides={"model.depth": 8, "run_label": "{trial_dir}"},
    )

    config_path = trial_dir / "trainer_config.yaml"
    assert yaml.safe_load(config_path.read_text()) == {
        "model": {"depth": 8, "width": 128},
        "output_dir": f"{trial_dir}/outputs",
        # Runtime placeholders are a base-config feature. Sampled and fixed
        # string values remain literal trainer data.
        "run_label": "{trial_dir}",
    }
    assert shlex.split(captured["command"]) == [
        "python",
        "train.py",
        "--config",
        str(config_path),
    ]
    assert (
        captured["PHASESWEEP_OVERRIDES_SHA256"]
        == hashlib.sha256(config_path.read_bytes()).hexdigest()
    )
    assert captured["trainer_input"] == {
        "schema_version": 1,
        "format": "yaml_file",
        "filename": "trainer_config.yaml",
        "size_bytes": config_path.stat().st_size,
        "sha256": captured["PHASESWEEP_OVERRIDES_SHA256"],
    }
    assert json.loads((trial_dir / "overrides_resolved.json").read_text()) == {
        "model.depth": 8,
        "run_label": "{trial_dir}",
    }


@pytest.mark.parametrize(
    ("execution", "expected_ambient"),
    [
        pytest.param(
            ExecutionContext(inherit_env="all"),
            {
                "PHASESWEEP_TEST_AMBIENT_SECRET": "leak",
                "PHASESWEEP_TEST_TOKEN": "tok",
                "PYTHONPATH": "/ambient/src",
            },
            id="all",
        ),
        pytest.param(None, {}, id="default-no-block"),
        pytest.param(
            ExecutionContext(inherit_env=["PHASESWEEP_TEST_TOKEN"]),
            {"PHASESWEEP_TEST_TOKEN": "tok"},
            id="allowlist",
        ),
    ],
)
def test_launch_trial_inherit_env_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution: ExecutionContext | None,
    expected_ambient: dict[str, str],
) -> None:
    """Inheritance selects ambient values while retaining configured and base values."""
    monkeypatch.setenv("PHASESWEEP_TEST_AMBIENT_SECRET", "leak")
    monkeypatch.setenv("PHASESWEEP_TEST_TOKEN", "tok")
    monkeypatch.setenv("PYTHONPATH", "/ambient/src")
    env = _capture_launch_env(
        tmp_path, monkeypatch, execution=execution, experiment_env={"KEEP_ME": "explicit"}
    )
    assert {
        key: env[key]
        for key in ("PHASESWEEP_TEST_AMBIENT_SECRET", "PHASESWEEP_TEST_TOKEN", "PYTHONPATH")
        if key in env
    } == expected_ambient
    assert env["KEEP_ME"] == "explicit"
    assert env["PATH"] == os.environ["PATH"]


def _exit_code_result(
    tmp_path: Path,
    experiment: Experiment,
    phase: str,
    code: int,
    *,
    stderr: bytes | None = None,
    trial_id: int = 0,
) -> TrialResult:
    """Extract the result of a trainer that exited with ``code`` after writing ``stderr``.

    :param Path tmp_path: Directory standing in for the trial directory.
    :param Experiment experiment: Experiment whose contract is under test.
    :param str phase: Phase name recorded in the trial context.
    :param int code: Trainer exit code.
    :param bytes | None stderr: Content of ``stderr.log``, or ``None`` for no such file.
    :param int trial_id: Trial number recorded in the trial context.
    :return TrialResult: The extracted (failed) result.
    """
    if stderr is None:
        (tmp_path / "stderr.log").unlink(missing_ok=True)
    else:
        (tmp_path / "stderr.log").write_bytes(stderr)
    executed = ExecutedTrial(
        ctx=make_trial_context(tmp_path, phase=phase, trial_id=trial_id),
        process=ProcessResult(return_code=code, timed_out=False, pid=1, duration_seconds=0.1),
    )
    return extract_trial_result(experiment=experiment, executed=executed)


def _environment_hints(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the narrowed-environment hints the captured log holds, in order."""
    return [r.getMessage() for r in caplog.records if "execution.inherit_env" in r.getMessage()]


@pytest.mark.integration
@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_trainer_killed_under_the_real_launch_path_is_reported_as_a_signal_death(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sig: signal.Signals,
) -> None:
    """A trainer that kills itself, run through ``/bin/sh -c`` as every trial is, names its signal.

    Whether the shell execs a lone command or survives it differs between shells, so the
    reason is either the shell's ``128 + N`` report or the direct signal death, never a bare code.
    """
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, signal
        os.kill(os.getpid(), signal.{sig.name})
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, n_trials=1, gpu_policy="none"
    )

    with (
        caplog.at_level(logging.WARNING, logger="phasesweep.engine.trial"),
        pytest.raises(NoFeasibleTrialError),
    ):
        run_experiment(experiment)

    (trial,) = phase_study(experiment).trials
    reason = trial.user_attrs[FAILURE_REASON_ATTR]
    shell_report = f"non-zero exit code {128 + sig}: the shell's report of a command killed by"
    direct = f"killed by signal {sig.value} ({sig.name})"
    assert reason.startswith((f"{shell_report} {sig.name}", direct)), reason
    assert ("out-of-memory" in reason) is (sig == signal.SIGKILL)
    assert _environment_hints(caplog) == []


@pytest.mark.parametrize(
    "line",
    [
        "ModuleNotFoundError: No module named 'x'",
        "ImportError: cannot import name 'y' from 'x'",
        "/usr/bin/python: No module named x",
        "sh: 1: nvidia-smi: command not found",
        "/bin/sh: 1: python: not found",
        "FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'",
        "KeyError: 'HF_HOME'",
        "RuntimeError: the HF_HOME environment variable must be set",
        "RuntimeError: WANDB_PROJECT is not set",
    ],
)
def test_stderr_naming_a_missing_environment_input_keeps_the_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    line: str,
) -> None:
    """A last line that suggests a missing variable, tool or module logs the hint, quoting that line."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.trial"):
        result = _exit_code_result(tmp_path, make_experiment(), "p", 1, stderr=line.encode())

    assert result.failure_reason == f"non-zero exit code 1; stderr: {line}"
    (hint,) = _environment_hints(caplog)
    assert f'Last stderr line: "{line}".' in hint
    assert "the trainer exited with code 1. From the environment phasesweep runs in it" in hint
    assert "See `phasesweep explain execution.inherit_env`." in hint


@pytest.mark.parametrize(
    ("line", "advice"),
    [
        (
            "KeyError: 'HF_TOKEN'",
            "If it needs HF_TOKEN, list it in execution.passthrough_env, which hands it over "
            "without recording its value.",
        ),
        (
            "KeyError: 'HF_HOME'",
            "If it needs HF_HOME, list it in execution.inherit_env, which records its value "
            "with each trial, or in execution.passthrough_env if its value never changes results.",
        ),
        (
            "ModuleNotFoundError: No module named 'x'",
            "If it needs another ambient variable, list it in execution.inherit_env, or in "
            "execution.passthrough_env when it is a credential or its value never changes results.",
        ),
    ],
    ids=["credential-name", "other-name", "no-name"],
)
def test_missing_environment_hint_advice_follows_the_quoted_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    line: str,
    advice: str,
) -> None:
    """A credential-looking name is steered to passthrough_env, another name to either list, and no name to the general advice."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.trial"):
        _exit_code_result(tmp_path, make_experiment(), "p", 1, stderr=line.encode())

    (hint,) = _environment_hints(caplog)
    assert f" {advice} See `phasesweep explain execution.inherit_env`." in hint


def test_missing_environment_hint_lists_only_set_names_without_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The received list drops unset base names, keeps a set passthrough_env name, and never shows a value."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setenv("MY_PASS_TOKEN", "s3cret-value")
    experiment = make_experiment(execution=ExecutionContext(passthrough_env=["MY_PASS_TOKEN"]))

    with caplog.at_level(logging.WARNING, logger="phasesweep.engine.trial"):
        _exit_code_result(tmp_path, experiment, "p", 1, stderr=b"KeyError: 'OTHER'")

    (hint,) = _environment_hints(caplog)
    received = hint.split("it received only ")[1].split(", plus the config's env values.")[0]
    names = received.split(", ")
    assert names == sorted(names)
    assert "PATH" in names
    assert "MY_PASS_TOKEN" in names
    assert "TZ" not in names
    assert "s3cret-value" not in hint


@pytest.mark.parametrize("configured", [False, True], ids=["unset", "configured"])
def test_launch_trial_execution_cwd_resolved_and_forwarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    """The supervisor receives a resolved trainer directory only when one is configured."""
    trainer_cwd = tmp_path / "trainer_home"
    trainer_cwd.mkdir()
    env = _capture_launch_env(
        tmp_path,
        monkeypatch,
        execution=ExecutionContext(cwd=str(trainer_cwd)) if configured else None,
    )
    assert ("run_supervised_cwd" in env) is configured
    if configured:
        assert env["run_supervised_cwd"] == str(trainer_cwd.resolve())


def test_launch_trial_records_private_environment_json_when_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``record_env: true`` persists the exact environment, owner-only (0600)."""
    monkeypatch.setenv("PHASESWEEP_TEST_TOKEN", "ambient-secret")
    execution = ExecutionContext(inherit_env=["PHASESWEEP_TEST_TOKEN"], record_env=True)
    metric = Metric(
        name="loss",
        extractor=JsonEnvelopeExtractor(
            type="json_envelope",
            path="reports/objective.json",
            objective_name="loss",
            split="validation",
            policy="final_checkpoint",
        ),
    )
    captured = _capture_launch_env(
        tmp_path,
        monkeypatch,
        experiment_env={"CONFIGURED": "value"},
        execution=execution,
        metric=metric,
    )

    trial_dir = tmp_path / "trial_0"
    path = _launch_attempt_dir(tmp_path) / "environment.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    identity = _environment_identity(
        make_experiment(env={"CONFIGURED": "value"}, execution=execution, metric=metric), "p"
    )

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert payload["digest"] == identity.digest
    assert payload["inherit_env"] == ["PHASESWEEP_TEST_TOKEN"]
    assert payload["passthrough_env"] == ["TMPDIR"]
    assert payload["env"]["PHASESWEEP_TEST_TOKEN"] == "ambient-secret"
    assert payload["env"]["CONFIGURED"] == "value"
    assert payload["env"] == captured["process_env"]
    assert payload["env"]["PHASESWEEP_TRIAL_DIR"] == str(trial_dir)
    assert payload["env"]["PHASESWEEP_TRIAL_ID"] == "0"
    assert payload["env"]["PHASESWEEP_PHASE"] == "p"
    assert payload["env"]["PHASESWEEP_RUN_NAME"] == "t-p-0-attempt-test"
    assert payload["env"]["PHASESWEEP_GENERATION_ID"] == "generation-test"
    assert payload["env"]["PHASESWEEP_ATTEMPT_ID"] == "attempt-test"
    assert payload["env"]["PHASESWEEP_OVERRIDES_SHA256"] == hashlib.sha256(b"{}\n").hexdigest()
    assert payload["env"]["PHASESWEEP_OBJECTIVE_PATH"] == str(trial_dir / "reports/objective.json")
    assert payload["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert payload["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_launch_pipe_waits_accept_descriptors_past_select_limit() -> None:
    """A launcher holding over 1024 open files can still wait on its trial pipes.

    ``select.select`` raises ``ValueError`` for any descriptor at or above
    ``FD_SETSIZE``; the payload write, the supervisor handshake, and the MCP
    runner's ready byte all wait through ``fd_ready`` instead.
    """
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] <= 1502:
        pytest.skip("the open-file limit cannot reach past select's FD_SETSIZE")
    read_fd, write_fd = os.pipe()
    high_read = fcntl.fcntl(read_fd, fcntl.F_DUPFD_CLOEXEC, 1500)
    high_write = fcntl.fcntl(write_fd, fcntl.F_DUPFD_CLOEXEC, 1500)
    os.close(read_fd)
    os.close(write_fd)
    try:
        assert not fd_ready(high_read, timeout=0)
        assert fd_ready(high_write, timeout=0, write=True)
        os.write(high_write, b"x")
        # A 30-day trial timeout is longer than one poll() call accepts.
        assert fd_ready(high_read, timeout=30 * 86400)
        assert os.read(high_read, 1) == b"x"
        os.close(high_write)
        # A hang-up is ready, so the caller's read sees EOF itself.
        assert fd_ready(high_read, timeout=0)
        assert os.read(high_read, 1) == b""
    finally:
        os.close(high_read)
        with contextlib.suppress(OSError):
            os.close(high_write)
    with pytest.raises(OSError):
        fd_ready(high_read, timeout=0)


def test_supervisor_imports_only_its_stdlib_allowlist() -> None:
    """The pre-identity supervisor imports nothing outside its stdlib allowlist.

    It runs under ``python -I -S`` before the trial's process identity is
    written, so a new import there, or a dynamic one, could execute code that
    forks out of the process group cleanup later signals.
    """
    tree = ast.parse(Path(str(supervisor.__file__)).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "the supervisor imports nothing relative to its package"
            imported.add(str(node.module).split(".")[0])
    dynamic = [
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "__import__"
    ]

    assert "os" in imported, "the parser found none of the supervisor's imports"
    assert imported <= SUPERVISOR_IMPORT_ALLOWLIST, imported - SUPERVISOR_IMPORT_ALLOWLIST
    assert dynamic == []


def test_trial_directory_and_allocated_lifecycle_precede_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before ``launch_trial`` runs, the trial carries its directory and its lifecycle reads ``allocated``.

    Recovery reads a ``RUNNING`` trial without the directory attribute, and an
    ``allocated`` lifecycle without a process identity, as proof that nothing
    launched, so both must be durable before any process can start.
    """
    experiment = make_experiment(persistent=tmp_path, trial_command="true {overrides}", n_trials=1)
    observed: dict[str, str | None] = {}

    def inspect_before_launch(**kwargs: object) -> ExecutedTrial:
        trial_dir = Path(str(kwargs["trial_dir"]))
        study = phase_study(experiment)
        trial = next(trial for trial in study.trials if trial.number == kwargs["trial_id"])
        lifecycle = read_attempt_lifecycle(
            Path(str(kwargs["attempt_dir"])), expected_attempt_id=str(kwargs["attempt_id"])
        )
        observed["trial_dir"] = str(trial_dir)
        observed["trial_dir_attr"] = trial.user_attrs.get(TRIAL_DIR_ATTR)
        observed["lifecycle"] = None if lifecycle is None else lifecycle.state
        raise TrialExecutionError("inspected before launch; no process started")

    monkeypatch.setattr("phasesweep.engine.phase.launch_trial", inspect_before_launch)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)

    assert observed["trial_dir_attr"] == observed["trial_dir"]
    assert observed["lifecycle"] == "allocated"


@pytest.mark.integration
def test_guardian_sigkill_interrupts_its_trial_which_reruns_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A killed guardian leaves its live trainer for direct cleanup; the trial is interrupted, not failed, and reruns in its directory in the same run."""
    import phasesweep.runtime.process as process
    from phasesweep.runtime.reaper import read_stale_process_identity
    from phasesweep.runtime.supervisor import group_alive

    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json, os, signal, sys, time
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out", required=True)
        args, _ = parser.parse_known_args()
        marker = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "guardian-killed"
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0" and not marker.exists():
            marker.touch()
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            Path(args.out).write_text(json.dumps({"x": 0.25}))
            os.kill(os.getppid(), signal.SIGKILL)
            while True:
                time.sleep(1)
        Path(args.out).write_text(json.dumps({"x": 0.5}))
        print("x=0.5")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=(
            f"exec {shlex.quote(sys.executable)} {shlex.quote(str(trainer))} "
            "--out {trial_dir}/r.json {overrides}"
        ),
        n_trials=2,
        max_consecutive_failures=2,
        timeout_seconds_per_trial=5,
        gpu_policy="none",
    )
    real_terminate = process._terminate_process_groups
    cleaned: list[int] = []

    def terminate(
        pgids: tuple[int, ...],
        *,
        grace_seconds: float,
        guardians: Mapping[int, subprocess.Popen[bytes]] | None = None,
        cancel_signal: int = signal.SIGTERM,
    ) -> dict[int, bool]:
        assert guardians is None
        assert not cleaned, "only the first attempt loses its guardian"
        first = phase_study(experiment).trials[0]
        attempt_dir = _trial_attempt_dir(first, _experiment_dir(experiment))
        attempt = first.user_attrs[ATTEMPT_ID_ATTR]
        assert attempt_dir is not None and isinstance(attempt, str)
        lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt)
        assert lifecycle is not None and lifecycle.state == "terminating"
        assert (lifecycle.ended_by, lifecycle.return_code) == ("guardian_lost", None)
        cleaned.extend(pgids)
        return real_terminate(
            pgids, grace_seconds=grace_seconds, guardians=guardians, cancel_signal=cancel_signal
        )

    monkeypatch.setattr(process, "_terminate_process_groups", terminate)
    try:
        winners = run_experiment(experiment)
    finally:
        for trial in phase_study(experiment).trials:
            attempt_dir = _trial_attempt_dir(trial, _experiment_dir(experiment))
            attempt = trial.user_attrs.get(ATTEMPT_ID_ATTR)
            if attempt_dir is not None and isinstance(attempt, str):
                identity = read_stale_process_identity(attempt_dir, expected_attempt_id=attempt)
                if group_alive(identity.pgid):
                    real_terminate((identity.pgid,), grace_seconds=0.05)

    first, second, rerun = phase_study(experiment).trials
    assert [_trial_run_state(t) for t in (first, second, rerun)] == [
        "INTERRUPTED",
        "COMPLETE",
        "COMPLETE",
    ]
    assert rerun.user_attrs[RERUN_OF_ATTR] == first.number
    assert rerun.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
    assert winners["p"].metric == 0.5
    assert len(cleaned) == 1 and not group_alive(cleaned[0])
    first_attempt_dir = _trial_attempt_dir(first, _experiment_dir(experiment))
    assert first_attempt_dir is not None
    lifecycle = read_attempt_lifecycle(
        first_attempt_dir, expected_attempt_id=first.user_attrs[ATTEMPT_ID_ATTR]
    )
    assert lifecycle is not None and lifecycle.state == "exited" and lifecycle.cleanup_confirmed
    assert (lifecycle.ended_by, lifecycle.return_code) == ("guardian_lost", None)
    reason = first.user_attrs[FAILURE_REASON_ATTR]
    assert reason.startswith("the trainer's supervising process ")
    assert reason.endswith(" ended with exit code -9 while the trainer was running")
    assert "root process exited with code -9" not in caplog.text
