"""The lease guardian gives a trainer's helper processes a bounded settle after the trainer root exits.

A helper that exits by itself within the settle, as CPython's resource tracker or an orphaned
DataLoader worker does, costs nothing: the trial keeps its root's exit code and its objective.
A member still running when the settle ends is terminated, named in the failure reason, and
fails the trial even after a zero exit, with return code 1, so a later change of reading
settings cannot turn it into a measurement. Once the root has exited, a cancellation request no
longer cuts the settle short, and every wait that covers the guardian grows by the settle.
On Linux the guardian adopts descendants that left the root's group, such as ranks torchrun
starts in sessions of their own, reaps each one as it exits, and the same rules hold for them.
"""

from __future__ import annotations

import errno
import logging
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
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.paths import _experiment_dir, _run_log_path
from phasesweep.engine.state import ATTEMPT_ID_ATTR, FAILURE_REASON_ATTR, _trial_attempt_dir
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime import process, reaper, supervisor
from phasesweep.runtime.process import ProcessResult, read_attempt_lifecycle, run_supervised
from phasesweep.runtime.reaper import PROCESS_IDENTITY_FILE, StaleProcessIdentity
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
#: The helper records a SIGTERM instead of dying of it, and leaves the root's session first
#: when ``sys.argv[4]`` is ``session``.
_HELPER_TRAINER = """
import os, signal, sys, time
from pathlib import Path
marks = Path(sys.argv[1])
linger = float(sys.argv[2])
parent = os.getpid()
if os.fork() == 0:
    if sys.argv[4:] == ["session"]:
        os.setsid()
    signal.signal(signal.SIGTERM, lambda *_: (marks / "helper_sigterm").touch())
    while os.getppid() == parent:
        time.sleep(0.005)
    (marks / "root_gone").touch()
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

#: Starts ``_PERSISTENT_CHILD`` in its own group, records when it exits, and exits with
#: ``sys.argv[2]``, 0 when omitted.
_PERSISTENT_TRAINER = f"""
import subprocess, sys, time
from pathlib import Path
marks = Path(sys.argv[1])
subprocess.Popen([sys.executable, "-c", {_PERSISTENT_CHILD!r}, str(marks)])
while not (marks / "child_pid").exists():
    time.sleep(0.005)
(marks / "root_exit").write_text(repr(time.monotonic()))
sys.exit(int(sys.argv[2]) if sys.argv[2:] else 0)
"""

#: Starts ``_PERSISTENT_CHILD`` in a session of its own, as torchrun starts a rank, records
#: when it dies, and SIGKILLs itself, as a killed launcher ends.
_KILLED_LAUNCHER = f"""
import os, signal, subprocess, sys, time
from pathlib import Path
marks = Path(sys.argv[1])
subprocess.Popen([sys.executable, "-c", {_PERSISTENT_CHILD!r}, str(marks)], start_new_session=True)
while not (marks / "child_pid").exists():
    time.sleep(0.005)
(marks / "root_exit").write_text(repr(time.monotonic()))
os.kill(os.getpid(), signal.SIGKILL)
"""

#: ``use_guardian_timing`` patch under which the kernel refuses ``PR_SET_CHILD_SUBREAPER``.
_REFUSED_SUBREAPER_PATCH = """
import ctypes
class _RefusingLibc:
    def prctl(self, *_args):
        return -1
ctypes.CDLL = lambda *_args, **_kwargs: _RefusingLibc()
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
    attempt_dir: Path, argv: list[str], *, timeout: float, held_lock_fds: tuple[int, ...] = ()
) -> ProcessResult:
    """Run ``argv`` as a supervised trial in ``attempt_dir``.

    :param Path attempt_dir: Attempt directory, created here.
    :param list[str] argv: Trainer command, run through ``exec`` so it is the group root.
    :param float timeout: Trial wallclock budget.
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
            timeout=timeout,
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


def _wait_for_mark(mark: Path) -> None:
    """Wait up to ten seconds for a trainer to create ``mark``.

    :param Path mark: File the trainer creates.
    """
    deadline = time.monotonic() + 10.0
    while not mark.exists():
        assert time.monotonic() < deadline, f"{mark.name} never appeared"
        time.sleep(0.01)


def _assert_exited(attempt_dir: Path, return_code: int) -> None:
    """Assert the guardian recorded a confirmed exit with ``return_code``.

    :param Path attempt_dir: Attempt directory whose name is its attempt ID.
    :param int return_code: Expected recorded return code.
    """
    lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_dir.name)
    assert lifecycle is not None
    assert (lifecycle.state, lifecycle.return_code, lifecycle.cleanup_confirmed) == (
        "exited",
        return_code,
        True,
    )


@pytest.mark.parametrize("code", [0, 3])
def test_a_helper_that_exits_within_the_settle_keeps_the_roots_exit(
    tmp_path: Path, code: int
) -> None:
    """A helper outliving its root by 0.2 s is waited for, not signalled, at any exit code."""
    trainer, marks = _trainer(tmp_path, _HELPER_TRAINER)

    started = time.monotonic()
    result = _supervise(
        tmp_path / f"helper-{code}",
        [sys.executable, str(trainer), str(marks), "0.2", str(code)],
        timeout=30.0,
    )
    elapsed = time.monotonic() - started

    assert (result.return_code, result.failure_reason, result.cleanup_confirmed) == (
        code,
        None,
        True,
    )
    _assert_exited(tmp_path / f"helper-{code}", code)
    assert (marks / "helper_done").exists()
    assert not (marks / "helper_sigterm").exists()
    assert elapsed >= result.duration_seconds + 0.2, "the trial's time includes the helper"
    assert elapsed < supervisor._HELPER_SETTLE_SECONDS / 2


def test_a_persistent_child_is_terminated_after_the_settle_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A SIGTERM-ignoring child is signalled only once the settle ends, killed, and named; the trial's reason names it, so run.log alone keeps the INFO line."""
    caplog.set_level(logging.INFO, logger="phasesweep.runtime.process")
    use_guardian_timing(monkeypatch, tmp_path, settle_seconds=0.5, term_grace_seconds=0.5)
    trainer, marks = _trainer(tmp_path, _PERSISTENT_TRAINER)
    attempt_dir = tmp_path / "persistent"

    result = _supervise(attempt_dir, [sys.executable, str(trainer), str(marks)], timeout=30.0)

    child_pid = int((marks / "child_pid").read_text())
    assert_descendant_dies(child_pid, on_timeout_msg=f"child {child_pid} survived the guardian")
    assert result.return_code == 1
    assert result.cleanup_confirmed
    assert result.failure_reason is not None
    assert result.failure_reason.startswith(
        "trainer root exited with code 0, but the trainer still had live descendants 0.5s later"
    )
    assert result.failure_reason.endswith(
        ". They were terminated. Make the trainer wait for its children before exiting."
    )
    if sys.platform == "linux":
        executable = Path(sys.executable).resolve().name
        assert f": {child_pid} ({executable})." in result.failure_reason
    named = [r.levelno for r in caplog.records if "still had live descendants" in r.getMessage()]
    assert named == [logging.INFO]
    _assert_exited(attempt_dir, 1)
    assert (attempt_dir / PROCESS_IDENTITY_FILE).exists()
    root_exit = float((marks / "root_exit").read_text())
    assert float((marks / "child_sigterm").read_text()) - root_exit >= 0.5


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
    """Of two trials with identical result bytes that failed under a wrong key, a corrected key measures only the one whose trainer exited cleanly; forced descendant cleanup stays a failure."""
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

    states = {
        trial.params["x"]: (trial.state, trial.value)
        for trial in addressed_phase_study(fixed).get_trials()
    }
    assert states == {
        1: (optuna.trial.TrialState.COMPLETE, 0.5),
        2: (optuna.trial.TrialState.FAIL, None),
    }
    (leaked,) = [t for t in addressed_phase_study(fixed).get_trials() if t.params["x"] == 2]
    assert leaked.user_attrs[FAILURE_REASON_ATTR].startswith(
        "trainer root exited with code 0, but the trainer still had live descendants"
    )


@_LINUX_ADOPTION
def test_a_killed_launchers_session_escaped_child_holds_the_lease_until_terminated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The guardian adopts a child its SIGKILLed root started in a new session, holds the lease while it runs, then terminates it and names it in the log, leaving the kill as the trial's reason."""
    caplog.set_level(logging.INFO, logger="phasesweep.runtime.process")
    use_guardian_timing(monkeypatch, tmp_path, settle_seconds=0.5, term_grace_seconds=0.5)
    trainer, marks = _trainer(tmp_path, _KILLED_LAUNCHER)
    lease_read, lease_write = os.pipe()
    real_wait = process._wait_for_guardian_exit

    def wait_for_cleanup(proc: subprocess.Popen[bytes]) -> bool:
        # The root is dead and its child still runs, now as the guardian's own child.
        child_pid = int((marks / "child_pid").read_text())
        assert reaper.is_pid_alive(child_pid)
        assert _parent_of(child_pid) == proc.pid
        assert proc.poll() is None
        lease = os.readlink(f"/proc/self/fd/{lease_write}")
        assert os.readlink(f"/proc/{proc.pid}/fd/{lease_write}") == lease
        return real_wait(proc)

    monkeypatch.setattr(process, "_wait_for_guardian_exit", wait_for_cleanup)
    attempt_dir = tmp_path / "launcher"
    try:
        result = _supervise(
            attempt_dir,
            [sys.executable, str(trainer), str(marks)],
            timeout=30.0,
            held_lock_fds=(lease_write,),
        )
    finally:
        os.close(lease_write)
        os.close(lease_read)

    child_pid = int((marks / "child_pid").read_text())
    assert_descendant_dies(child_pid, on_timeout_msg=f"child {child_pid} survived the guardian")
    assert (result.return_code, result.failure_reason, result.cleanup_confirmed) == (
        -signal.SIGKILL,
        None,
        True,
    )
    executable = Path(sys.executable).resolve().name
    named = f"still had live descendants 0.5s later ({child_pid} ({executable}))"
    assert [r.levelno for r in caplog.records if named in r.getMessage()] == [logging.INFO]
    _assert_exited(attempt_dir, -signal.SIGKILL)
    root_exit = float((marks / "root_exit").read_text())
    assert float((marks / "child_sigterm").read_text()) - root_exit >= 0.5


@_LINUX_ADOPTION
def test_a_refused_subreaper_leaves_only_the_roots_group_watched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the kernel refuses ``PR_SET_CHILD_SUBREAPER``, a helper in its own session is not waited for."""
    use_guardian_timing(
        monkeypatch,
        tmp_path,
        settle_seconds=5.0,
        term_grace_seconds=0.5,
        patch=_REFUSED_SUBREAPER_PATCH,
    )
    trainer, marks = _trainer(tmp_path, _HELPER_TRAINER)
    attempt_dir = tmp_path / "refused"

    result = _supervise(
        attempt_dir,
        [sys.executable, str(trainer), str(marks), "1.0", "0", "session"],
        timeout=30.0,
    )

    assert (result.return_code, result.failure_reason, result.cleanup_confirmed) == (0, None, True)
    assert not (marks / "helper_done").exists(), "the guardian waited for a helper it cannot adopt"
    _assert_exited(attempt_dir, 0)
    _wait_for_mark(marks / "helper_done")


#: Leaves a helper in its own group for ``sys.argv[2]`` seconds and, through a parent that
#: exits at once, an orphan in a session of its own that exits half a second after the root.
_ORPHAN_DURING_SETTLE = """
import os, sys, time
from pathlib import Path
marks = Path(sys.argv[1])
if os.fork() == 0:
    time.sleep(float(sys.argv[2]))
    (marks / "helper_done").touch()
    os._exit(0)
if os.fork() == 0:
    if os.fork() == 0:
        os.setsid()
        while not (marks / "root_gone").exists():
            time.sleep(0.005)
        time.sleep(0.5)
        (marks / "orphan_done").touch()
        os._exit(0)
    os._exit(0)
(marks / "root_gone").touch()
os._exit(0)
"""


def _zombie_children(parent: int) -> list[int]:
    """List the children of ``parent`` that procfs shows as zombies.

    :param int parent: Process whose children are listed.
    :return list[int]: PIDs in state ``Z`` whose parent is ``parent``.
    """
    zombies = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_bytes()
        except OSError:
            continue
        fields = stat[stat.rfind(b")") + 2 :].split()
        if fields[0] == b"Z" and int(fields[1]) == parent:
            zombies.append(int(entry.name))
    return zombies


@_LINUX_ADOPTION
def test_an_orphan_that_exits_while_a_helper_keeps_the_group_alive_is_reaped_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the root exits, an adopted child that exits during the helper wait leaves no zombie under the guardian, though a helper keeps the root's group alive."""
    trainer, marks = _trainer(tmp_path, _ORPHAN_DURING_SETTLE)
    real_wait = process._wait_for_guardian_exit
    zombies: list[int] = []

    def wait_for_cleanup(proc: subprocess.Popen[bytes]) -> bool:
        _wait_for_mark(marks / "orphan_done")
        # Past the guardian's longest poll interval, so it has looked at least once.
        time.sleep(2 * supervisor._GROUP_MAX_POLL_SECONDS)
        assert not (marks / "helper_done").exists(), "the helper ended before the check"
        zombies.extend(_zombie_children(proc.pid))
        return real_wait(proc)

    monkeypatch.setattr(process, "_wait_for_guardian_exit", wait_for_cleanup)
    result = _supervise(
        tmp_path / "settle-orphan", [sys.executable, str(trainer), str(marks), "3.0"], timeout=30
    )

    assert zombies == []
    assert (result.return_code, result.failure_reason, result.cleanup_confirmed) == (0, None, True)
    assert (marks / "helper_done").exists()


def _spawn_guardian(
    tmp_path: Path, argv: list[str], *, until_root_exit: bool = True
) -> tuple[subprocess.Popen[bytes], int, int]:
    """Start a guardian for ``argv`` and, by default, wait until it reports the root's exit.

    :param Path tmp_path: Attempt directory, whose lifecycle the guardian writes.
    :param list[str] argv: Trainer command.
    :param bool until_root_exit: Whether to read the ``X`` byte before returning.
    :return tuple[subprocess.Popen[bytes], int, int]: Guardian, trainer group and the
        status pipe, past its ``X`` byte when ``until_root_exit`` is set.
    """
    process.write_attempt_lifecycle(tmp_path, attempt_id="settle", state="launching")
    with (tmp_path / "guardian.log").open("w") as output:
        guardian, pgid, ack_write, status_read = process._spawn_blocked_supervisor(
            stdout=output,
            stderr=output,
            lifecycle_args=(str(tmp_path), "settle", str(time.monotonic())),
            label="trial",
        )
    try:
        process._write_all(
            ack_write,
            supervisor.encode_launch_payload("exec " + shlex.join(argv), os.environ.copy(), None),
        )
    finally:
        os.close(ack_write)
    if until_root_exit:
        assert os.read(status_read, 1) == supervisor._TRAINER_ROOT_EXITED
    return guardian, pgid, status_read


def _finish_guardian(guardian: subprocess.Popen[bytes], pgid: int, status_read: int) -> bytes:
    """Wait for the guardian and return the rest of its status frame.

    :param subprocess.Popen[bytes] guardian: Guardian to wait for.
    :param int pgid: Its trainer group, killed if the guardian left it behind.
    :param int status_read: Status pipe, closed here.
    :return bytes: Everything the guardian wrote after ``X``.
    """
    try:
        guardian.wait(timeout=10)
        return os.read(status_read, 4096)
    finally:
        os.close(status_read)
        if supervisor.group_alive(pgid):
            reaper._terminate_process_groups((pgid,), grace_seconds=0.1)
        process._unregister(pgid)


def test_a_cancellation_before_the_payload_records_the_attempt_not_started(
    tmp_path: Path,
) -> None:
    """A guardian cancelled while its trainer still waits for the payload records ``not_started``.

    The controller aborts a launch whose identity or payload write failed by cancelling the
    guardian. The cancellation can land before the trainer reads end-of-file, and the trainer
    never ran either way, so the attempt is a launch failure, never an interruption owed a rerun.
    Holding the payload pipe open forces that ordering.
    """
    process.write_attempt_lifecycle(tmp_path, attempt_id="settle", state="launching")
    with (tmp_path / "guardian.log").open("w") as output:
        guardian, pgid, ack_write, status_read = process._spawn_blocked_supervisor(
            stdout=output,
            stderr=output,
            lifecycle_args=(str(tmp_path), "settle", str(time.monotonic())),
            label="trial",
        )
    try:
        # The ready frame has arrived, so the trainer is blocked reading the open payload pipe.
        guardian.send_signal(signal.SIGTERM)
        guardian.wait(timeout=10)
    finally:
        os.close(ack_write)
        os.close(status_read)
        process._unregister(pgid)

    lifecycle = read_attempt_lifecycle(tmp_path, expected_attempt_id="settle")
    assert lifecycle is not None and lifecycle.state == "exited" and lifecycle.cleanup_confirmed
    assert (lifecycle.ended_by, lifecycle.return_code) == ("not_started", None)
    assert not supervisor.group_alive(pgid)


#: Makes the guardian send itself a cancellation request at a fixed point after its root
#: exited: while the root is a zombie (``cancel()`` reaps it), just after its own blocking
#: ``waitpid`` reaped it, or as the helper settle starts; ``none`` sends nothing. ``os.kill``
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
    os.kill(os.getpid(), {requested!r})
def racing_waitpid(pid, options):
    if options != 0 or fired or moment not in ("before-reap", "after-reap"):
        return real_waitpid(pid, options)
    if moment == "before-reap":
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT)
        request()
        return real_waitpid(pid, options)
    result = real_waitpid(pid, options)
    request()
    return result
def racing_wait_for_group_exit(*args, **kwargs):
    if moment == "during-settle" and not fired:
        request()
    return real_wait_for_group_exit(*args, **kwargs)
os.waitpid = racing_waitpid
guardian._wait_for_group_exit = racing_wait_for_group_exit
"""

_TERM = int(signal.SIGTERM)
_TIMEOUT = int(supervisor.TIMEOUT_CANCEL_SIGNAL)


@pytest.mark.skipif(sys.platform != "linux", reason="holds the zombie root with os.waitid")
@pytest.mark.parametrize(
    ("moment", "requested", "root", "ended_by", "return_code"),
    [
        pytest.param("before-reap", _TERM, 0, "trainer", 0, id="exit-0-before-reap"),
        pytest.param("after-reap", _TERM, 0, "trainer", 0, id="exit-0-after-reap"),
        pytest.param("before-reap", _TERM, 3, "trainer", 3, id="exit-3-before-reap"),
        pytest.param("before-reap", _TERM, -9, "trainer", -9, id="sigkill-before-reap"),
        pytest.param("during-settle", _TERM, -9, "trainer", -9, id="sigkill-during-settle"),
        pytest.param("during-settle", _TERM, 137, "trainer", 137, id="shell-sigkill"),
        pytest.param("none", _TERM, 143, "trainer", 143, id="shell-sigterm-without-request"),
        pytest.param("before-reap", _TERM, 130, "cancelled", None, id="shell-sigint"),
        pytest.param("after-reap", _TERM, 129, "cancelled", None, id="shell-sighup"),
        pytest.param("during-settle", _TERM, 143, "cancelled", None, id="shell-sigterm"),
        pytest.param("none", _TERM, -15, "trainer", -15, id="sigterm-without-request"),
        pytest.param("before-reap", _TERM, -15, "cancelled", None, id="sigterm-before-reap"),
        pytest.param("after-reap", _TERM, -15, "cancelled", None, id="sigterm-after-reap"),
        pytest.param("during-settle", _TERM, -15, "cancelled", None, id="sigterm-during-settle"),
        pytest.param("before-reap", _TERM, -2, "cancelled", None, id="sigint-before-reap"),
        pytest.param("after-reap", _TERM, -1, "cancelled", None, id="sighup-after-reap"),
        pytest.param("after-reap", _TIMEOUT, -15, "timed_out", None, id="sigterm-timeout"),
    ],
)
def test_a_request_racing_the_roots_exit_cancels_only_a_root_a_shutdown_signal_killed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
    requested: int,
    root: int,
    ended_by: str,
    return_code: int | None,
) -> None:
    """A request that lands after the root ended keeps its exit, its failure or its SIGKILL.

    A root killed by SIGTERM, SIGINT or SIGHUP as the request lands is the request reaching
    it first, as when a service manager stops every process at once, so the attempt is the
    cancellation in every order. The same applies to a shell reporting the signal as 128
    plus its number. Without a request, that root stays the trainer's ending.
    """
    use_guardian_timing(
        monkeypatch,
        tmp_path,
        settle_seconds=5.0,
        term_grace_seconds=0.5,
        patch=_RACE_PATCH.format(moment=moment, requested=requested),
    )
    trainer, marks = _trainer(tmp_path, _HELPER_TRAINER)

    guardian, pgid, status_read = _spawn_guardian(
        tmp_path, [sys.executable, str(trainer), str(marks), "0.3", str(root)]
    )
    rest = _finish_guardian(guardian, pgid, status_read)

    assert (guardian.returncode, rest) == (-_TERM if return_code is None else return_code, b"")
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


#: Prints the objective, starts ``_PERSISTENT_CHILD``, which outlives any settle, prints an
#: error line on stderr and exits 3, as a crash that leaves a helper running ends.
_ENGINE_CRASH = """
import subprocess, sys, time
from pathlib import Path
marks = Path({marks!r})
print("x=0.5", flush=True)
subprocess.Popen([sys.executable, "-c", {child!r}, str(marks)])
while not (marks / "child_pid").exists():
    time.sleep(0.005)
print("torch.OutOfMemoryError: CUDA out of memory", file=sys.stderr, flush=True)
sys.exit(3)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="names survivors from procfs")
def test_a_crash_that_leaves_a_child_running_keeps_its_own_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exit 3 whose child outlives the settle fails with the exit code and the stderr line; run.log names the child."""
    use_guardian_timing(monkeypatch, tmp_path, settle_seconds=0.3, term_grace_seconds=0.3)
    marks = tmp_path / "marks"
    marks.mkdir()
    trainer = write_trainer(
        tmp_path / "trainer.py",
        _ENGINE_CRASH.format(marks=str(marks), child=_PERSISTENT_CHILD),
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, n_trials=1, gpu_policy="none"
    )

    with pytest.raises(PhaseSweepError):
        run_experiment(experiment)

    child_pid = int((marks / "child_pid").read_text())
    assert_descendant_dies(child_pid, on_timeout_msg=f"child {child_pid} survived the guardian")
    (trial,) = phase_trials(experiment)
    assert trial.state == optuna.trial.TrialState.FAIL
    assert trial.user_attrs[FAILURE_REASON_ATTR] == (
        "non-zero exit code 3; stderr: torch.OutOfMemoryError: CUDA out of memory"
    )
    run_log = _run_log_path(experiment).read_text(encoding="utf-8")
    assert (
        f"exited with code 3 but the trainer still had live descendants 0.3s later ({child_pid} ("
        in run_log
    )


@_LINUX_ADOPTION
@pytest.mark.parametrize("older_kernel", [False, True], ids=["native", "no-pidfd-syscall"])
def test_restart_during_the_settle_keeps_the_killed_controllers_finished_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, older_kernel: bool
) -> None:
    """Recovery waits for an escaped helper's guardian and retains the original objective."""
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
            (marks / "helper_pid").write_text(str(os.getpid()))
            (marks / "root_gone").touch()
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
        _wait_for_mark(marks / "root_gone")
        helper_pid = int((marks / "helper_pid").read_text())
        (trial,) = phase_trials(experiment)
        assert trial.state == optuna.trial.TrialState.RUNNING
        attempt = trial.user_attrs[ATTEMPT_ID_ATTR]
        attempt_dir = _trial_attempt_dir(trial, _experiment_dir(experiment))
        assert attempt_dir is not None
        identity = reaper.read_stale_process_identity(attempt_dir, expected_attempt_id=attempt)
        assert identity.guardian_starttime is not None
        assert _parent_of(helper_pid) == identity.guardian_pid
        deadline = time.monotonic() + 5
        while supervisor.group_alive(identity.pgid):
            assert time.monotonic() < deadline, "trainer group still lives"
            time.sleep(0.01)
        controller.kill()
        assert controller.wait(timeout=5) == -signal.SIGKILL

        if older_kernel:

            def no_pidfd(pid: int) -> int:
                raise OSError(errno.ENOSYS, "pidfd_open unavailable")

            monkeypatch.setattr(os, "pidfd_open", no_pidfd, raising=False)

        settle = reaper._stop_stale_guardian

        def release_helper(stale: StaleProcessIdentity) -> bool:
            """Release the helper only once recovery has found its guardian.

            :param StaleProcessIdentity stale: Verified identity selected for guardian cleanup.
            :return bool: Whether the guardian has exited.
            """
            assert stale == identity
            assert reaper.is_pid_alive(helper_pid)
            (marks / "release").touch()
            return settle(stale)

        monkeypatch.setattr(reaper, "_stop_stale_guardian", release_helper)
        winners = run_experiment(experiment)
        assert (marks / "helper_done").exists()
        assert not (marks / "helper_sigterm").exists()
        assert not reaper.is_pid_alive(helper_pid)
        (recovered,) = phase_trials(experiment)
        assert (recovered.state, recovered.value) == (optuna.trial.TrialState.COMPLETE, 0.5)
        assert winners["p"].trial_number == trial.number
        assert (marks / "calls").read_text().splitlines() == ["run"]
        lifecycle = read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt)
        assert lifecycle is not None
        assert (lifecycle.state, lifecycle.return_code, lifecycle.cleanup_confirmed) == (
            "exited",
            0,
            True,
        )
    finally:
        (marks / "release").touch()
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=5)


@pytest.mark.skipif(sys.platform != "linux", reason="reads the Linux procfs executable link")
def test_survivor_description_omits_command_arguments() -> None:
    """A helper is identified by PID and executable without leaking a credential in its arguments."""
    argument = "--token=sentinel-argument-only"
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", argument])
    try:
        deadline = time.monotonic() + 5.0
        cmdline = Path(f"/proc/{proc.pid}/cmdline")
        while time.monotonic() < deadline and argument.encode() not in cmdline.read_bytes():
            time.sleep(0.01)
        assert argument.encode() in cmdline.read_bytes()
        described = supervisor._describe_members([proc.pid])
    finally:
        proc.kill()
        proc.wait(timeout=5)

    assert argument not in described
    assert described == f"{proc.pid} ({Path(sys.executable).resolve().name})"
