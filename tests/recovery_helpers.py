"""Durable state that stale-trial recovery acts on, the operator command that acts on it, and the runner process a test stops to leave it."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import optuna
from click.testing import CliRunner

from phasesweep.cli import main as cli_boundary
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.attempts import _register_active_attempt
from phasesweep.engine.fingerprints import _stamp_identity
from phasesweep.engine.paths import _attempt_dir, _experiment_dir, _trial_dir_for
from phasesweep.engine.state import (
    ARTIFACT_ROOT_ATTR,
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    GENERATION_ID_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_TARGET_ATTR,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION
from phasesweep.mcp.recovery import _RecoveryNeeds
from phasesweep.runtime.process import _write_process_identity, write_attempt_lifecycle
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    StaleProcessIdentity,
    kill_stale_group,
    read_boot_id,
    read_pid_namespace,
)
from tests.conftest import (
    FAKE_TRAIN_METRIC,
    console_script,
    copy_fake_train,
    fresh_identity,
    make_experiment,
    new_phase_study,
    reaped_pid,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)

#: How long a run may take to reach a held trial, or to finish, before the test fails.
_WAIT_SECONDS = 120.0


def write_trial_identity(
    attempt_dir: Path,
    *,
    attempt_id: str,
    pid: int,
    starttime: int | None,
    pgid: int | None = None,
    boot_id: str | None = None,
    pid_namespace: str | None = None,
) -> None:
    """Leave the process identity file for a trainer whose guardian is already gone.

    ``pgid`` defaults to ``pid``, ``boot_id`` to this boot, and ``pid_namespace`` to this process's.
    """
    _write_process_identity(
        attempt_dir / PROCESS_IDENTITY_FILE,
        StaleProcessIdentity(
            schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
            attempt_id=attempt_id,
            pid=pid,
            pgid=pid if pgid is None else pgid,
            proc_starttime=starttime,
            boot_id=read_boot_id() if boot_id is None else boot_id,
            pid_namespace=read_pid_namespace() if pid_namespace is None else pid_namespace,
            guardian_pid=reaped_pid(),
            guardian_starttime=1,
        ),
    )


class StaleTrial(NamedTuple):
    """A RUNNING trial an orchestrator abandoned: its study, directories and number.

    ``attempt_dir`` holds the attempt's lifecycle record and process identity.
    """

    study: optuna.Study
    trial_dir: Path
    number: int
    attempt_dir: Path


def stamp_artifact_root(study: optuna.Study, experiment: Experiment) -> None:
    """Bind a hand-built study to the artifact root a prior run would have claimed."""
    # A study an earlier invocation left behind always carries this binding.
    # Without it, preflight refuses the run as unmarked state, which
    # preempts the current-format recovery behavior under test.
    study.set_user_attr(ARTIFACT_ROOT_ATTR, str(_experiment_dir(experiment)))


def make_stale_trial_dirs(
    experiment: Experiment, phase_name: str, trial_number: int, attempt_id: str
) -> tuple[Path, Path]:
    """Create the trainer output directory and the separate attempt records for a recovery fixture."""
    trial_dir = _trial_dir_for(experiment, phase_name, trial_number, attempt_id=attempt_id)
    attempt_dir = _attempt_dir(trial_dir.parent, attempt_id)
    trial_dir.mkdir(parents=True)
    attempt_dir.mkdir(parents=True)
    return trial_dir, attempt_dir


def fabricate_stale_trial(
    experiment: Experiment,
    phase_name: str,
    *,
    attempt_id: str,
    persist_attempt_id: bool = True,
    persist_generation_id: bool = True,
    study: optuna.Study | None = None,
) -> StaleTrial:
    """Leave one attribute-complete RUNNING trial as a crashed engine run leaves it, in ``study`` or else in a new phase study."""
    if study is None:
        study = new_phase_study(experiment, phase_name)
        phase = next(phase for phase in experiment.phases if phase.name == phase_name)
        study.set_user_attr(TRIAL_TARGET_ATTR, phase.n_trials)
        stamp_artifact_root(study, experiment)
    trial = study.ask()
    identity = _environment_identity(experiment, phase_name)
    trial.set_user_attr(TRAINER_ENV_DIGEST_ATTR, identity.digest)
    trial.set_user_attr(TRAINER_ENV_ATTR, dict(identity.tracked))
    trial_dir, attempt_dir = make_stale_trial_dirs(experiment, phase_name, trial.number, attempt_id)
    if persist_generation_id:
        trial.set_user_attr(GENERATION_ID_ATTR, "old-generation")
    if persist_attempt_id:
        trial.set_user_attr(ATTEMPT_ID_ATTR, attempt_id)
    trial.set_user_attr(TRIAL_DIR_ATTR, str(trial_dir))
    return StaleTrial(study, trial_dir, trial.number, attempt_dir)


def stale_trial_rerun_config(tmp_path: Path, *, name: str = "t") -> tuple[Experiment, Path]:
    """Leave a two-trial phase whose first trial a crashed run left RUNNING, and its config.

    The next run records that trial interrupted and reruns it as trial 1; trial 2 runs
    untouched. The constant trainer ties them, so the rerun, the earlier of the two, wins.

    :param Path tmp_path: Directory receiving the ledger, trainer and config.
    :param str name: The experiment's name, defaults to ``t``.
    :return tuple[Experiment, Path]: The experiment and its config file.
    """
    experiment = make_experiment(
        experiment=name,
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
    )
    stale = fabricate_stale_trial(experiment, "p", attempt_id="killed-attempt")
    _stamp_identity(stale.study, fresh_identity(experiment, experiment.phases[0], {}))
    write_attempt_lifecycle(
        stale.attempt_dir,
        attempt_id="killed-attempt",
        state="exited",
        ended_by="cancelled",
        cleanup_confirmed=True,
    )
    return experiment, write_experiment_config(tmp_path / "experiment.yaml", experiment)


def fabricate_registered_attempt(
    experiment: Experiment,
    phase_name: str,
    *,
    attempt_id: str,
    persist_trial_attempt_id: bool = True,
    persist_trial_generation_id: bool = True,
) -> StaleTrial:
    """Leave the stale trial :func:`fabricate_stale_trial` does, plus its attempt-registry entry."""
    stale = fabricate_stale_trial(
        experiment,
        phase_name,
        attempt_id=attempt_id,
        persist_attempt_id=persist_trial_attempt_id,
        persist_generation_id=persist_trial_generation_id,
    )
    _register_active_attempt(
        experiment,
        attempt_id=attempt_id,
        phase_name=phase_name,
        study_name=stale.study.study_name,
        trial_number=stale.number,
        trial_dir=stale.trial_dir,
        attempt_dir=stale.attempt_dir,
        generation_id="old-generation",
    )
    return stale


def write_launched_stale_trial(
    config: Path,
    *,
    cleanup_confirmed: bool | None = None,
    generation_id: str = "stale-generation",
    persist_trial_attrs: bool = True,
    boot_id: str | None = None,
    pid: int | None = None,
    terminal: bool = False,
) -> int:
    """Leave a launched trainer's trial in the first phase with a stale process identity.

    :param Path config: Config owning the study.
    :param bool | None cleanup_confirmed: Cleanup attribute for a RUNNING trial, if present.
    :param str generation_id: Generation recorded on the trial.
    :param bool persist_trial_attrs: Whether the runner recorded the trial attributes.
    :param str | None boot_id: Boot from the process identity, defaulting to this boot.
    :param int | None pid: Trainer PID, defaulting to a reaped process.
    :param bool terminal: Record a failed trial whose cleanup was never confirmed.
    :return int: Number of the recorded trial.
    """
    exp = load_experiment(config)
    assert isinstance(exp, Experiment)
    phase = exp.phases[0]
    study = new_phase_study(exp, phase.name)
    stamp_artifact_root(study, exp)
    trial = study.ask()
    attempt_id = f"stale-attempt-{trial.number}"
    trial_dir, attempt_dir = make_stale_trial_dirs(exp, phase.name, trial.number, attempt_id)
    write_trial_identity(
        attempt_dir,
        attempt_id=attempt_id,
        pid=pid or reaped_pid(),
        starttime=111 if terminal else 222,
        boot_id=boot_id,
    )
    if persist_trial_attrs:
        trial.set_user_attr(TRIAL_DIR_ATTR, str(trial_dir))
        trial.set_user_attr(GENERATION_ID_ATTR, generation_id)
        trial.set_user_attr(ATTEMPT_ID_ATTR, attempt_id)
        if terminal or cleanup_confirmed is not None:
            trial.set_user_attr(CLEANUP_CONFIRMED_ATTR, False if terminal else cleanup_confirmed)
    if terminal:
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    return trial.number


def load_only_recovery_needs(*, ownership_storage_unavailable: bool = False) -> _RecoveryNeeds:
    """Return recovery decisions that load the phase studies and nothing else."""
    return _RecoveryNeeds(
        terminal_status=None,
        complete_snapshot=False,
        stored_snapshot=None,
        prepared_publication_generation=None,
        cleanup_needed=False,
        terminal_cleanup_uncertain=False,
        ownership_storage_unavailable=ownership_storage_unavailable,
        snapshot_recovery_required=False,
        snapshot_unavailable=False,
        snapshot_finalize_needed=False,
    )


class CliOutcome(NamedTuple):
    """An in-process command's exit status and output, interleaved and as stderr alone."""

    exit_code: int
    output: str
    stderr: str


def recover_run_cli(
    state_dir: Path | str, run_id: str, *, confirm: bool = False, catalog: Path | None = None
) -> CliOutcome:
    """Run ``phasesweep mcp recover-run`` in-process through the console-script entry point."""
    argv = ["mcp", "recover-run", "--state-dir", str(state_dir), "--run-id", run_id]
    argv += [] if catalog is None else ["--catalog", str(catalog)]
    previous = sys.argv
    sys.argv = ["phasesweep", *argv, *(["--confirm"] if confirm else [])]
    code: object = 0
    try:
        with CliRunner().isolation() as (_stdout, stderr, output):
            try:
                cli_boundary()
            except SystemExit as exc:
                code = exc.code
            texts = output.getvalue().decode(), stderr.getvalue().decode()
    finally:
        sys.argv = previous
    return CliOutcome(code if isinstance(code, int) else 0 if code is None else 1, *texts)


_RUNNER = (
    "import sys\n"
    "from phasesweep import run_experiment\n"
    "from phasesweep.config.io import load_experiment\n"
    "run_experiment(load_experiment(sys.argv[1]))\n"
)


@contextlib.contextmanager
def runner_once(
    config: Path, marker: Path, *, timeout: float = 30
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``config`` in a runner process of its own, and hand it over once ``marker`` exists.

    The runner's output goes to ``runner.log`` beside ``config``. On exit a runner still
    running is SIGKILLed, so the run it leaves is the one a killed runner leaves.

    :param Path config: Experiment config to run.
    :param Path marker: File the trainer creates when the runner is to be stopped.
    :param float timeout: Seconds to wait for ``marker``, defaults to 30.
    :return Iterator[subprocess.Popen[bytes]]: The runner, while ``marker`` exists.
    """
    with (config.parent / "runner.log").open("w") as output:
        runner = subprocess.Popen(
            [sys.executable, "-c", _RUNNER, str(config)], stdout=output, stderr=output
        )
        try:
            deadline = time.monotonic() + timeout
            while not marker.exists():
                assert runner.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            yield runner
        finally:
            if runner.poll() is None:
                runner.kill()
            runner.wait(timeout=5)


class PhasesweepRuns:
    """``phasesweep run`` processes a test starts, each a session of its own, and their cleanup."""

    def __init__(self, root: Path) -> None:
        """Collect the runs' console output in ``root/runs.log``.

        :param Path root: The test's scratch directory.
        """
        self.root = root
        self.spawned: list[subprocess.Popen[bytes]] = []
        self.log = root / "runs.log"

    def spawn(
        self, config: Path, *options: str, cwd: Path | None = None
    ) -> subprocess.Popen[bytes]:
        """Start ``phasesweep run`` on ``config`` as its own session.

        :param Path config: Config to run.
        :param str options: Further ``run`` arguments, such as ``--set`` assignments.
        :param Path | None cwd: Directory the run starts in, defaults to the test's own.
        :return subprocess.Popen[bytes]: The run.
        """
        with self.log.open("a") as handle:
            proc = subprocess.Popen(
                [str(console_script("phasesweep")), "run", str(config), *options],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                # A wide terminal keeps the closing ``log:`` path on one line.
                env={**os.environ, "COLUMNS": "500"},
            )
        self.spawned.append(proc)
        return proc

    def interrupt_when(
        self,
        config: Path,
        ready: Callable[[], bool],
        sig: signal.Signals,
        *options: str,
        waiting_for: str,
        cwd: Path | None = None,
    ) -> None:
        """Run ``config`` until ``ready()`` holds, then stop the run with ``sig``.

        SIGINT, SIGHUP and SIGTERM go to the run's process group, as a terminal's Ctrl-C and
        hangup do; SIGKILL goes to the orchestrator alone, so its trainer survives it. The call
        returns once the run has exited, which for the first three is after its cleanup.

        :param Path config: Config to run.
        :param Callable[[], bool] ready: Polled until the run is where it is to be stopped.
        :param signal.Signals sig: ``SIGINT``, ``SIGHUP``, ``SIGTERM`` or ``SIGKILL``.
        :param str options: Further ``run`` arguments, such as ``--set`` assignments.
        :param str waiting_for: What ``ready`` waits for, for the failure message.
        :param Path | None cwd: Directory the run starts in, defaults to the test's own.
        """
        proc = self.spawn(config, *options, cwd=cwd)
        deadline = time.monotonic() + _WAIT_SECONDS
        while not ready():
            if proc.poll() is not None:
                raise AssertionError(
                    f"run exited ({proc.returncode}) before {waiting_for}:\n{self.log.read_text()}"
                )
            if time.monotonic() > deadline:
                raise AssertionError(f"never reached {waiting_for}:\n{self.log.read_text()}")
            time.sleep(0.05)
        if sig == signal.SIGKILL:
            os.kill(proc.pid, signal.SIGKILL)
        else:
            os.killpg(proc.pid, sig)
        assert proc.wait(timeout=_WAIT_SECONDS) != 0, self.log.read_text()

    def complete(self, config: Path, *options: str) -> None:
        """Run ``config`` to completion and require success.

        :param Path config: Config to run.
        :param str options: Further ``run`` arguments, such as ``--set`` assignments.
        """
        proc = self.spawn(config, *options)
        assert proc.wait(timeout=_WAIT_SECONDS) == 0, self.log.read_text()

    def kill_survivors(self) -> None:
        """Kill every spawned run still alive and every trainer group its trials recorded."""
        for proc in self.spawned:
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        for path in self.root.rglob(PROCESS_IDENTITY_FILE):
            identity = json.loads(path.read_text())
            kill_stale_group(
                identity["pid"],
                identity["proc_starttime"],
                pgid=identity["pgid"],
                grace_seconds=1.0,
            )


class RerunHarness(PhasesweepRuns):
    """One test's workdirs, gated trainer and spawned runs."""

    def __init__(self, root: Path) -> None:
        """Write the gated trainer under ``root``.

        :param Path root: The test's scratch directory.
        """
        super().__init__(root)
        self.gate = root / "gate"
        self.gate.mkdir()
        fake_train = copy_fake_train(root)
        self.trainer = write_trainer(
            root / "gated_train.py",
            f"""
            import hashlib, os, sys, time
            from pathlib import Path
            gate = Path({str(self.gate)!r})
            # A rerun sees the trial id of the trial whose directory it continues, so the
            # gate counts each phase directory's launches instead: every trial number
            # launches once, in order.
            phase_dir = str(Path(os.environ["PHASESWEEP_TRIAL_DIR"]).parent)
            launches = gate / "launches" / hashlib.sha256(phase_dir.encode()).hexdigest()
            launches.mkdir(parents=True, exist_ok=True)
            trial = 0
            while True:
                try:
                    os.close(os.open(launches / str(trial), os.O_CREAT | os.O_EXCL))
                    break
                except FileExistsError:
                    trial += 1
            if (gate / f"hold-{{trial}}").exists():
                (gate / f"reached-{{trial}}").touch()
                while (gate / f"hold-{{trial}}").exists():
                    time.sleep(0.05)
            os.execv(sys.executable, [sys.executable, {str(fake_train)!r}, *sys.argv[1:]])
            """,
        )

    def experiment(self, name: str, phase: Phase) -> Experiment:
        """Build a persistent experiment ``t`` under ``root/name`` running the gated trainer.

        :param str name: Directory holding this copy's ledger and workdir.
        :param Phase phase: The experiment's one phase.
        :return Experiment: The experiment.
        """
        return make_experiment(
            persistent=self.root / name,
            trial_command=f"python {self.trainer} {{overrides}}",
            metric=FAKE_TRAIN_METRIC,
            phases=[phase],
        )

    def config(self, experiment: Experiment) -> Path:
        """Write ``experiment`` as the YAML file a ``phasesweep run`` subprocess loads.

        :param Experiment experiment: The experiment to write.
        :return Path: The config path.
        """
        assert experiment.workdir is not None
        path = Path(experiment.workdir).parent / "experiment.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_experiment_config(path, experiment)
        return path

    def interrupt(self, config: Path, trial: int, sig: signal.Signals) -> None:
        """Run ``config`` until ``trial`` is in flight, then stop the run with ``sig``.

        :param Path config: Config to run.
        :param int trial: Trial number the trainer holds in flight.
        :param signal.Signals sig: ``SIGINT``, ``SIGHUP``, ``SIGTERM`` or ``SIGKILL``.
        """
        (self.gate / f"hold-{trial}").touch()
        reached = self.gate / f"reached-{trial}"
        self.interrupt_when(config, reached.exists, sig, waiting_for=f"trial {trial} started")

    def release(self) -> None:
        """Remove every hold, so a trainer still waiting on one finishes."""
        for hold in self.gate.glob("hold-*"):
            hold.unlink()
