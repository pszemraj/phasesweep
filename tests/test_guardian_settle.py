"""The lease guardian gives a trainer's helper processes a bounded settle after the trainer root exits.

A helper that exits by itself within the settle, as CPython's resource tracker or an orphaned
DataLoader worker does, costs nothing: the trial keeps its root's exit code and its objective.
A member still running when the settle ends is terminated, named in the failure reason, and
fails the trial even after a zero exit, with return code 1, so a later change of reading
settings cannot turn it into a measurement. On Linux the guardian adopts descendants that left
the root's group, such as ranks torchrun starts in sessions of their own, and the same rules
hold for them.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine import cleanup
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import ATTEMPT_ID_ATTR, _trial_attempt_dir
from phasesweep.runtime import process, reaper, supervisor
from phasesweep.runtime.process import ProcessResult, read_attempt_lifecycle, run_supervised
from phasesweep.runtime.reaper import StaleProcessIdentity
from tests.conftest import (
    addressed_phase_study,
    assert_descendant_dies,
    console_script,
    json_key_metric,
    make_experiment,
    phase_trials,
    reading_experiment,
    use_guardian_timing,
    write_experiment_config,
    write_trainer,
)

pytestmark = pytest.mark.integration

#: Forks a helper that waits for the root to exit, lingers ``sys.argv[2]`` seconds and exits;
#: the root exits with ``sys.argv[3]``, or dies of signal ``-sys.argv[3]`` when it is negative.
#: The helper records a SIGTERM instead of dying of it.
_HELPER_TRAINER = """
import os, signal, sys, time
from pathlib import Path
marks = Path(sys.argv[1])
linger = float(sys.argv[2])
parent = os.getpid()
if os.fork() == 0:
    signal.signal(signal.SIGTERM, lambda *_: (marks / "helper_sigterm").touch())
    while os.getppid() == parent:
        time.sleep(0.005)
    time.sleep(linger)
    (marks / "helper_done").touch()
    os._exit(0)
code = int(sys.argv[3])
if code < 0:
    if -code != signal.SIGKILL:
        signal.signal(-code, signal.SIG_DFL)
    os.kill(os.getpid(), -code)
os._exit(code)
"""

#: Records its PID and the time each SIGTERM arrives, which it survives.
_PERSISTENT_CHILD = """
import pathlib, signal, sys, time, os
marks = pathlib.Path(sys.argv[1])
signal.signal(signal.SIGTERM, lambda *_: (marks / "child_sigterm").write_text(repr(time.monotonic())))
(marks / "child_pid.tmp").write_text(str(os.getpid()))
(marks / "child_pid.tmp").replace(marks / "child_pid")
time.sleep(60)
"""

#: Starts ``_PERSISTENT_CHILD``, in a session of its own as torchrun starts a rank when
#: ``sys.argv[2]`` is ``killed``, records when it ends itself, and exits 0 or, when ``killed``,
#: SIGKILLs itself.
_PERSISTENT_TRAINER = f"""
import os, signal, subprocess, sys, time
from pathlib import Path
marks = Path(sys.argv[1])
killed = sys.argv[2:] == ["killed"]
subprocess.Popen([sys.executable, "-c", {_PERSISTENT_CHILD!r}, str(marks)], start_new_session=killed)
while not (marks / "child_pid").exists():
    time.sleep(0.005)
(marks / "root_exit").write_text(repr(time.monotonic()))
if killed:
    os.kill(os.getpid(), signal.SIGKILL)
"""

_LINUX_ADOPTION = pytest.mark.skipif(
    sys.platform != "linux", reason="adoption needs a Linux child subreaper"
)


def _trainer(tmp_path: Path, body: str) -> tuple[Path, Path]:
    """Write a trainer script and the directory it leaves its marks in.

    :param Path tmp_path: Test directory.
    :param str body: Trainer source.
    :return tuple[Path, Path]: The trainer script and its marks directory.
    """
    marks = tmp_path / "marks"
    marks.mkdir()
    return write_trainer(tmp_path / "trainer.py", body), marks


def _supervise(
    attempt_dir: Path, argv: list[str], *, held_lock_fds: tuple[int, ...] = ()
) -> ProcessResult:
    """Run ``argv`` as a supervised trial in ``attempt_dir``.

    :param Path attempt_dir: Attempt directory, created here.
    :param list[str] argv: Trainer command, run through ``exec`` so it is the group root.
    :param tuple[int, ...] held_lock_fds: Descriptors the guardian inherits as its leases.
    :return ProcessResult: The supervision result.
    """
    attempt_dir.mkdir()
    with (attempt_dir / "out.log").open("w") as out, (attempt_dir / "err.log").open("w") as err:
        return run_supervised(
            "exec " + shlex.join(argv),
            env=os.environ.copy(),
            stdout=out,
            stderr=err,
            timeout=30.0,
            attempt_dir=attempt_dir,
            attempt_id=attempt_dir.name,
            held_lock_fds=held_lock_fds,
        )


def _parent_of(pid: int) -> int:
    """Return the parent PID that ``/proc/<pid>/stat`` records.

    :param int pid: Live process.
    :return int: Its parent's PID.
    """
    stat = Path(f"/proc/{pid}/stat").read_bytes()
    return int(stat[stat.rfind(b")") + 2 :].split()[1])


def _assert_child_outlived_the_settle(marks: Path) -> int:
    """Assert that ``_PERSISTENT_CHILD`` met no signal before the 0.5 s settle ended and is gone now; return its PID."""
    child_pid = int((marks / "child_pid").read_text())
    assert_descendant_dies(child_pid, on_timeout_msg=f"child {child_pid} survived the guardian")
    root_exit = float((marks / "root_exit").read_text())
    assert float((marks / "child_sigterm").read_text()) - root_exit >= 0.5
    return child_pid


def test_a_helper_that_exits_within_the_settle_keeps_the_roots_exit(tmp_path: Path) -> None:
    """A helper outliving its root by 0.2 s is waited for, not signalled."""
    trainer, marks = _trainer(tmp_path, _HELPER_TRAINER)

    result = _supervise(tmp_path / "helper", [sys.executable, str(trainer), str(marks), "0.2", "0"])

    assert (result.return_code, result.failure_reason, result.cleanup_confirmed) == (0, None, True)
    assert (marks / "helper_done").exists()
    assert not (marks / "helper_sigterm").exists()


def test_a_persistent_child_is_terminated_after_the_settle_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGTERM-ignoring child is signalled only once the settle ends, killed, and named in the trial's failure by PID and program, never by its arguments."""
    use_guardian_timing(monkeypatch, tmp_path, settle_seconds=0.5, term_grace_seconds=0.5)
    trainer, marks = _trainer(tmp_path, _PERSISTENT_TRAINER)

    result = _supervise(tmp_path / "persistent", [sys.executable, str(trainer), str(marks)])

    child_pid = _assert_child_outlived_the_settle(marks)
    assert (result.return_code, result.cleanup_confirmed) == (1, True)
    assert result.failure_reason is not None
    if sys.platform == "linux":
        executable = Path(sys.executable).resolve().name
        assert f" ({child_pid} ({executable}));" in result.failure_reason


#: Writes the same ``r.json`` at every ``--x`` and exits 0; at ``--x 2`` it first starts a
#: child that outlives any settle, so the guardian must terminate it.
_LEAKING_AT_X2 = """
import argparse, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--x", type=int, required=True)
args, _ = ap.parse_known_args()
Path(args.out).write_text('{"loss": 0.5}')
if args.x == 2:
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
"""


def test_a_reading_change_never_rescues_a_trainer_that_needed_forced_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of two trials with identical result bytes that failed under a wrong key, a corrected key measures only the one whose trainer exited cleanly."""
    use_guardian_timing(monkeypatch, tmp_path, settle_seconds=0.3, term_grace_seconds=0.3)
    trainer = write_trainer(tmp_path / "trainer.py", _LEAKING_AT_X2)
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        max_consecutive_failures=5,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(
            reading_experiment(tmp_path, trainer, json_key_metric("los"), phases=[phase])
        )

    fixed = reading_experiment(tmp_path, trainer, json_key_metric("loss"), phases=[phase])
    run_experiment(fixed)

    trials = addressed_phase_study(fixed).get_trials()
    assert {trial.params["x"]: (trial.state, trial.value) for trial in trials} == {
        1: (optuna.trial.TrialState.COMPLETE, 0.5),
        2: (optuna.trial.TrialState.FAIL, None),
    }


@_LINUX_ADOPTION
def test_a_killed_launchers_session_escaped_child_holds_the_lease_until_terminated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guardian adopts a child its SIGKILLed root started in a new session, holds the lease while it runs, then terminates it, leaving the kill as the trial's ending."""
    use_guardian_timing(monkeypatch, tmp_path, settle_seconds=0.5, term_grace_seconds=0.5)
    trainer, marks = _trainer(tmp_path, _PERSISTENT_TRAINER)
    lease_read, lease_write = os.pipe()
    real_wait = process._wait_for_guardian_exit

    def wait_for_cleanup(proc: subprocess.Popen[bytes]) -> bool:
        # The root is dead and its child still runs, now as the guardian's own child.
        assert _parent_of(int((marks / "child_pid").read_text())) == proc.pid
        lease = os.readlink(f"/proc/self/fd/{lease_write}")
        assert os.readlink(f"/proc/{proc.pid}/fd/{lease_write}") == lease
        return real_wait(proc)

    monkeypatch.setattr(process, "_wait_for_guardian_exit", wait_for_cleanup)
    try:
        result = _supervise(
            tmp_path / "launcher",
            [sys.executable, str(trainer), str(marks), "killed"],
            held_lock_fds=(lease_write,),
        )
    finally:
        os.close(lease_write)
        os.close(lease_read)

    _assert_child_outlived_the_settle(marks)
    assert (result.return_code, result.failure_reason, result.cleanup_confirmed) == (
        -signal.SIGKILL,
        None,
        True,
    )


#: Makes the guardian send itself a SIGTERM while its exited root is still a zombie, which
#: ``cancel()`` then reaps, or as the helper settle starts; ``none`` sends nothing. ``os.kill``
#: runs the handler before it returns. The root is the guardian's first child to exit, because
#: the trainer's helpers outlive it.
_RACE_PATCH = """
import os, signal
real_waitpid = os.waitpid
real_wait_for_group_exit = guardian._wait_for_group_exit
moment = {moment!r}
fired = []
def request():
    fired.append(True)
    os.kill(os.getpid(), signal.SIGTERM)
def racing_waitpid(pid, options):
    if options == 0 and not fired and moment == "before-reap":
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT)
        request()
    return real_waitpid(pid, options)
def racing_wait_for_group_exit(*args, **kwargs):
    if moment == "during-settle" and not fired:
        request()
    return real_wait_for_group_exit(*args, **kwargs)
os.waitpid = racing_waitpid
guardian._wait_for_group_exit = racing_wait_for_group_exit
"""


@pytest.mark.skipif(sys.platform != "linux", reason="holds the zombie root with os.waitid")
@pytest.mark.parametrize(
    ("moment", "root", "ended_by", "return_code"),
    [
        pytest.param("before-reap", 0, "trainer", 0, id="finished"),
        pytest.param("during-settle", -9, "trainer", -9, id="sigkill"),
        pytest.param("none", -15, "trainer", -15, id="sigterm-without-request"),
        pytest.param("before-reap", -15, "cancelled", None, id="sigterm"),
        pytest.param("during-settle", 143, "cancelled", None, id="shell-sigterm"),
    ],
)
def test_a_request_racing_the_roots_exit_cancels_only_a_root_a_shutdown_signal_killed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
    root: int,
    ended_by: str,
    return_code: int | None,
) -> None:
    """A request that lands after the root ended keeps its exit, its failure or its SIGKILL, and only a root that the request's own signal killed, directly or through a shell, counts as cancelled."""
    use_guardian_timing(
        monkeypatch,
        tmp_path,
        settle_seconds=5.0,
        term_grace_seconds=0.5,
        patch=_RACE_PATCH.format(moment=moment),
    )
    trainer, marks = _trainer(tmp_path, _HELPER_TRAINER)
    process.write_attempt_lifecycle(tmp_path, attempt_id="settle", state="launching")
    with (tmp_path / "guardian.log").open("w") as output:
        guardian, pgid, ack_write, status_read = process._spawn_blocked_supervisor(
            stdout=output,
            stderr=output,
            lifecycle_args=(str(tmp_path), "settle", str(time.monotonic())),
            label="trial",
        )
    command = "exec " + shlex.join([sys.executable, str(trainer), str(marks), "0.3", str(root)])
    try:
        process._write_all(
            ack_write, supervisor.encode_launch_payload(command, os.environ.copy(), None)
        )
        os.close(ack_write)
        guardian.wait(timeout=10)
    finally:
        os.close(status_read)
        if supervisor.group_alive(pgid):
            reaper._terminate_process_groups((pgid,), grace_seconds=0.1)
        process._unregister(pgid)

    lifecycle = read_attempt_lifecycle(tmp_path, expected_attempt_id="settle")
    assert lifecycle is not None
    assert (
        lifecycle.state,
        lifecycle.ended_by,
        lifecycle.return_code,
        lifecycle.cleanup_confirmed,
    ) == ("exited", ended_by, return_code, True)
    if root == 0:
        assert (marks / "helper_done").exists() and not (marks / "helper_sigterm").exists()


@_LINUX_ADOPTION
def test_restart_during_the_settle_keeps_the_killed_controllers_finished_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun waits for the guardian of a killed run's finished trainer and publishes that result without training again."""
    trainer, marks = _trainer(
        tmp_path,
        r"""
        import os, signal, time
        from pathlib import Path
        marks = Path(__file__).parent / "marks"
        with (marks / "calls").open("a") as calls:
            calls.write("run\n")
        print("x=0.5", flush=True)
        parent = os.getpid()
        if os.fork() == 0:
            os.setsid()
            signal.signal(signal.SIGTERM, lambda *_: (marks / "helper_sigterm").touch())
            while os.getppid() == parent:
                time.sleep(0.005)
            (marks / "helper_pid.tmp").write_text(str(os.getpid()))
            (marks / "helper_pid.tmp").replace(marks / "helper_pid")
            deadline = time.monotonic() + 30
            while not (marks / "release").exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            (marks / "helper_done").touch()
            os._exit(0)
        os._exit(0)
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, n_trials=1, gpu_policy="none"
    )
    experiment = experiment.model_copy(update={"trial_command": "exec " + experiment.trial_command})
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    with (tmp_path / "controller.log").open("w") as output:
        controller = subprocess.Popen(
            [str(console_script("phasesweep")), "run", str(config)],
            stdout=output,
            stderr=output,
        )
    try:
        deadline = time.monotonic() + 15
        while not (marks / "helper_pid").exists():
            assert time.monotonic() < deadline, "the helper never outlived its root"
            time.sleep(0.01)
        helper_pid = int((marks / "helper_pid").read_text())
        (trial,) = phase_trials(experiment)
        assert trial.state == optuna.trial.TrialState.RUNNING
        attempt_dir = _trial_attempt_dir(trial, _experiment_dir(experiment))
        assert attempt_dir is not None
        identity = reaper.read_stale_process_identity(
            attempt_dir, expected_attempt_id=trial.user_attrs[ATTEMPT_ID_ATTR]
        )
        controller.kill()
        assert controller.wait(timeout=5) == -signal.SIGKILL

        guardian_state = cleanup._stale_guardian_state

        def release_helper(stale: StaleProcessIdentity) -> str:
            """Release the helper only once the wait has found its guardian.

            :param StaleProcessIdentity stale: Identity of the guardian the run waits for.
            :return str: The guardian's state.
            """
            assert stale == identity
            if not (marks / "release").exists():
                assert reaper.is_pid_alive(helper_pid)
                (marks / "release").touch()
            return guardian_state(stale)

        monkeypatch.setattr(cleanup, "_stale_guardian_state", release_helper)
        winners = run_experiment(experiment)
        assert (marks / "helper_done").exists() and not (marks / "helper_sigterm").exists()
        (recovered,) = phase_trials(experiment)
        assert (recovered.state, recovered.value) == (optuna.trial.TrialState.COMPLETE, 0.5)
        assert winners["p"].trial_number == trial.number
        assert (marks / "calls").read_text().splitlines() == ["run"]
    finally:
        (marks / "release").touch()
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=5)
