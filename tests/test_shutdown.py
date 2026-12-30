"""``phasesweep.runtime.shutdown``: signal-handler scope, deferral, absorption, restoration and ownership tokens."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine import phase as phase_module
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.runtime import shutdown as runtime_shutdown
from phasesweep.runtime.console import ConsoleHandler
from phasesweep.runtime.process import ATTEMPT_LIFECYCLE_FILE, fd_ready, run_supervised
from phasesweep.runtime.reaper import PROCESS_IDENTITY_FILE
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    ShutdownLaunchRefusedError,
    SignalOwnershipUnavailableError,
    install_signal_handlers,
    signal_handler_scope,
)
from phasesweep.runtime.terminal import REPORT_LOGGER
from tests.conftest import (
    make_experiment,
    write_constant_trainer,
    write_trainer,
)

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer


@pytest.mark.integration
def test_signal_handler_scope_restores_host_signal_state_on_success_and_failure(
    tmp_path: Path,
) -> None:
    """run_experiment restores the host's prior signal handlers and mask on every exit path.

    A library that leaves its own SIGTERM/SIGINT/SIGHUP handlers and unblocked
    mask installed after returning steals the embedding process's own
    shutdown handling permanently. This must be undone whether the run
    succeeds or raises.
    """

    def host_handler(_signum: int, _frame: object) -> None:
        raise AssertionError("host handler should never fire during this test")

    def assert_host_state_active() -> None:
        for sig in runtime_shutdown._SHUTDOWN_SIGNALS:
            assert signal.getsignal(sig) is host_handler
        current_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        assert set(runtime_shutdown._SHUTDOWN_SIGNALS) <= current_mask

    for sig in runtime_shutdown._SHUTDOWN_SIGNALS:
        signal.signal(sig, host_handler)
    signal.pthread_sigmask(signal.SIG_BLOCK, set(runtime_shutdown._SHUTDOWN_SIGNALS))

    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(workdir=tmp_path / "runs", trainer=trainer, n_trials=1)
    run_experiment(experiment)
    assert_host_state_active()

    failing_trainer = write_trainer(tmp_path / "failing.py", "raise SystemExit(1)")
    failing_experiment = make_experiment(
        experiment="fails",
        workdir=tmp_path / "runs",
        trainer=failing_trainer,
        n_trials=1,
        max_consecutive_failures=1,
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(failing_experiment)
    assert_host_state_active()


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_signal_handler_scope_delivers_pending_signal_to_host_handler_after_restore() -> None:
    """A signal pending at scope-exit must reach the restored HOST handler, not
    ``_shutdown_handler`` mid-restoration.

    Restoring the mask before the host handlers would let a pending SIGTERM
    fire while ``_shutdown_handler`` was still installed for it, raising
    ``PhaseSweepShutdown`` out of the cleanup path and leaving some host
    handlers unrestored. The required order is: block, then restore handlers,
    then restore the mask.
    """
    received: list[int] = []

    def host_handler(signum: int, _frame: object) -> None:
        received.append(signum)

    prior_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    for sig in runtime_shutdown._SHUTDOWN_SIGNALS:
        signal.signal(sig, host_handler)

    with signal_handler_scope():
        # Queue SIGTERM on this blocked thread, even if other threads have it
        # unblocked (the scope's own entry unblocks it here).
        signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGTERM,))
        signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
        assert received == [], "signal fired before scope exit"

    # CPython only invokes the Python-level handler at the next eval-breaker check,
    # not necessarily synchronously with the unblocking call, so poll briefly
    # instead of asserting immediately.
    deadline = time.monotonic() + 2.0
    while not received and time.monotonic() < deadline:
        time.sleep(0.001)
    assert received == [signal.SIGTERM]
    assert signal.getsignal(signal.SIGTERM) is host_handler
    assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == prior_mask


def test_a_repeated_signal_keeps_the_first_parallel_cleanup_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second signal during a parallel batch adds to the first handler's cleanup evidence."""
    guardian = subprocess.Popen([sys.executable, "-c", "pass"])
    guardian.wait()
    stopped: list[tuple[int, ...]] = []

    def stop_and_forget(pgids: tuple[int, ...], **_options: object) -> dict[int, bool]:
        # The first signal leaves its group unconfirmed, and the worker then forgets the group.
        stopped.append(pgids)
        runtime_shutdown._active_children.clear()
        return dict.fromkeys(pgids, False)

    monkeypatch.setattr(runtime_shutdown, "_terminate_process_groups", stop_and_forget)
    monkeypatch.setattr(
        runtime_shutdown,
        "_active_children",
        {4242: runtime_shutdown._RegisteredGroup(guardian, "trial")},
    )
    monkeypatch.setattr(runtime_shutdown, "_servicing_signum", None)

    with (
        pytest.raises(PhaseSweepShutdown) as raised,
        runtime_shutdown.defer_parallel_shutdown_exit(2),
    ):
        runtime_shutdown._shutdown_handler(signal.SIGINT, None)
        runtime_shutdown._shutdown_handler(signal.SIGTERM, None)

    assert stopped == [(4242,), ()]
    assert raised.value.signum == signal.SIGINT
    assert raised.value.report.child_pgids == (4242,)
    assert not raised.value.report.cleanup_confirmed


class _InterruptedWrite(io.RawIOBase):
    """A descriptor whose first write is interrupted by Ctrl-C while its buffer is locked."""

    def __init__(self) -> None:
        """Start with nothing written."""
        super().__init__()
        self.written = b""

    def writable(self) -> bool:
        """Say that the stream takes text."""
        return True

    def write(self, data: ReadableBuffer, /) -> int:
        """Take the text, and send SIGINT on the first call."""
        first, self.written = not self.written, self.written + bytes(data)
        if first:
            os.kill(os.getpid(), signal.SIGINT)
        return memoryview(data).nbytes


@pytest.mark.signals_own_pid
def test_a_signal_inside_a_console_write_still_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Ctrl-C lands while a progress line is being written, so stderr refuses the handler's own lines. The trainers are stopped and the run ends all the same, without a traceback."""
    guardian = subprocess.Popen([sys.executable, "-c", "pass"])
    guardian.wait()
    stopped: list[tuple[int, ...]] = []

    def stop(pgids: tuple[int, ...], **_options: object) -> dict[int, bool]:
        # Supervision logs from inside the handler too.
        logging.getLogger("phasesweep.runtime.process").warning("still running")
        stopped.append(pgids)
        return dict.fromkeys(pgids, True)

    monkeypatch.setattr(runtime_shutdown, "_terminate_process_groups", stop)
    monkeypatch.setattr(
        runtime_shutdown,
        "_active_children",
        {4242: runtime_shutdown._RegisteredGroup(guardian, "trial")},
    )
    terminal = _InterruptedWrite()
    monkeypatch.setattr(
        sys, "stderr", io.TextIOWrapper(io.BufferedWriter(terminal), line_buffering=True)
    )
    console, report = ConsoleHandler(), logging.getLogger(REPORT_LOGGER)
    monkeypatch.setattr(logging.getLogger(), "handlers", [console])
    caplog.set_level(logging.INFO, REPORT_LOGGER)

    with signal_handler_scope(), pytest.raises(PhaseSweepShutdown):
        report.info("trial 1 COMPLETE")

    assert stopped == [(4242,)]
    assert b"Logging error" not in terminal.written
    assert logging.raiseExceptions


def test_worker_thread_install_cannot_steal_scope_ownership() -> None:
    """A worker-thread ``install_signal_handlers()`` raises and takes nothing.

    During an open main-thread ``signal_handler_scope()`` every shutdown
    handler already points at ``_shutdown_handler``, so a worker thread must
    not take the idempotent fast path, flip ``_process_lifetime_owner``, and
    silently convert the scope's temporary installation into permanent
    process ownership — the scope exit would then skip restoring the host's
    handlers. The install rejects off-main-thread callers before touching any
    ownership state.
    """

    def host_handler(_signum: int, _frame: object) -> None:
        raise AssertionError("host handler should never fire during this test")

    for sig in runtime_shutdown._SHUTDOWN_SIGNALS:
        signal.signal(sig, host_handler)

    with signal_handler_scope():
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            pytest.raises(SignalOwnershipUnavailableError),
        ):
            pool.submit(install_signal_handlers).result()
        assert not runtime_shutdown._process_lifetime_owner

    assert not runtime_shutdown._process_lifetime_owner
    # The scope's exit restored the host's handlers because no legitimate
    # process-lifetime handover happened.
    for sig in runtime_shutdown._SHUTDOWN_SIGNALS:
        assert signal.getsignal(sig) is host_handler


@pytest.mark.signals_own_pid
@pytest.mark.parametrize("already_blocked", [False, True])
def test_absorption_without_timed_wait_preserves_nested_mask_and_shutdown(
    monkeypatch: pytest.MonkeyPatch, already_blocked: bool
) -> None:
    """A queued shutdown is absorbed and retained even inside an already-masked scope."""
    monkeypatch.delattr(signal, "sigtimedwait", raising=False)
    prior_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    try:
        install_signal_handlers()
        if already_blocked:
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        expected_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())

        with runtime_shutdown.absorb_shutdown_signals() as absorbed:
            signal.pthread_kill(threading.get_ident(), signal.SIGTERM)

        assert absorbed.signum == signal.SIGTERM
        assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == expected_mask
        assert signal.SIGTERM not in signal.sigpending()
        with pytest.raises(PhaseSweepShutdown) as exc_info:
            runtime_shutdown.service_pending_shutdown()
        assert exc_info.value.signum == signal.SIGTERM
    finally:
        runtime_shutdown._deferred_shutdown_signum = None
        signal.pthread_sigmask(signal.SIG_SETMASK, prior_mask)


def test_worker_absorption_without_timed_wait_leaves_signal_for_main_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker reports a pending signal without consuming it or waiting for another signal."""
    monkeypatch.delattr(signal, "sigtimedwait", raising=False)
    monkeypatch.setattr(signal, "sigpending", lambda: {signal.SIGTERM})
    masks: list[tuple[int, set[int]]] = []

    def mask(how: int, signals: Collection[int]) -> set[int]:
        masks.append((how, set(signals)))
        return {signal.SIGINT}

    monkeypatch.setattr(signal, "pthread_sigmask", mask)
    monkeypatch.setattr(signal, "sigwait", lambda *_args: pytest.fail("must never wait"))

    def absorb() -> int | None:
        with runtime_shutdown.absorb_shutdown_signals() as absorbed:
            pass
        return absorbed.signum

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(absorb).result(timeout=2) == signal.SIGTERM

    assert masks == [
        (signal.SIG_BLOCK, set(runtime_shutdown._SHUTDOWN_SIGNALS)),
        (signal.SIG_SETMASK, {signal.SIGINT}),
    ]
    assert signal.sigpending() == {signal.SIGTERM}
    assert runtime_shutdown._deferred_shutdown_signum is None


# Sets SIGHUP's disposition, then execs the ownership child, as nohup does to its command.
_EXEC_WITH_SIGHUP = (
    "import os, signal, sys\n"
    "signal.signal(signal.SIGHUP, signal.Handlers[sys.argv[1]])\n"
    "os.execv(sys.executable, [sys.executable, '-c', *sys.argv[2:]])\n"
)

# Takes ownership one way, then waits for the parent on stdin with SIGHUP arriving
# from the parent, and from itself inside a deferral and an absorb window.
_OWNERSHIP_CHILD = r"""
import os, signal, sys
from phasesweep.runtime import shutdown

def body():
    print("ready", signal.getsignal(signal.SIGHUP) is signal.SIG_IGN, flush=True)
    sys.stdin.readline()
    with shutdown.defer_shutdown_signals():
        os.kill(os.getpid(), signal.SIGHUP)
    with shutdown.absorb_shutdown_signals() as absorbed:
        os.kill(os.getpid(), signal.SIGHUP)
    print(
        "survived",
        absorbed.signum,
        shutdown.servicing_shutdown_signal(),
        shutdown._deferred_shutdown_signum,
        signal.getsignal(signal.SIGHUP) is signal.SIG_IGN,
        flush=True,
    )
    sys.stdin.readline()

if sys.argv[1] == "install":
    shutdown.install_signal_handlers()
    body()
else:
    with shutdown.signal_handler_scope():
        body()
"""


@contextlib.contextmanager
def _ownership_child(sighup: str, entry: str, exit_code: int) -> Iterator[subprocess.Popen[str]]:
    """Send SIGHUP once the child owns shutdown handling, then check its exit status.

    :param str sighup: ``SIG_IGN`` or ``SIG_DFL``, the disposition the process starts with.
    :param str entry: ``install`` for :func:`install_signal_handlers`, ``scope`` for
        :func:`signal_handler_scope`.
    :param int exit_code: The status the child must exit with.
    :return Iterator[subprocess.Popen[str]]: The child after sending SIGHUP.
    """
    with subprocess.Popen(
        [sys.executable, "-c", _EXEC_WITH_SIGHUP, sighup, _OWNERSHIP_CHILD, entry],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            assert proc.stdout is not None and proc.stderr is not None
            assert proc.stdout.readline() == f"ready {sighup == 'SIG_IGN'}\n"
            os.kill(proc.pid, signal.SIGHUP)
            yield proc
            proc.wait(timeout=10.0)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5.0)
        assert proc.returncode == exit_code, proc.stderr.read()


@pytest.mark.integration
@pytest.mark.parametrize("entry", ["install", "scope"])
@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_sighup_ignored_at_first_ownership_stays_ignored_while_term_and_int_still_stop(
    entry: str, stop: signal.Signals
) -> None:
    """A process started under nohup survives SIGHUP and records no shutdown; SIGTERM and SIGINT still stop it.

    SIGHUP from outside, inside a deferral and inside an absorb window is dropped by the
    kernel, so nothing is absorbed, deferred or serviced, and SIGHUP is still ignored.
    """
    with _ownership_child("SIG_IGN", entry, 128 + stop) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write("continue\n")
        proc.stdin.flush()
        assert proc.stdout.readline() == "survived None None None True\n"
        os.kill(proc.pid, stop)


@pytest.mark.integration
@pytest.mark.parametrize("entry", ["install", "scope"])
def test_sighup_at_default_on_first_ownership_still_stops_the_process(entry: str) -> None:
    """A process started with SIGHUP at its default takes SIGHUP as a shutdown and exits 129."""
    with _ownership_child("SIG_DFL", entry, 128 + signal.SIGHUP):
        pass


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "linux", reason="reads Linux procfs SigIgn and SigCgt")
@pytest.mark.parametrize("ignored", [True, False], ids=["nohup", "terminal"])
def test_trainer_inherits_the_runs_sighup_disposition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignored: bool
) -> None:
    """A trainer launched by a run that keeps SIGHUP ignored, as under ``nohup``, starts with it ignored; under a run that handles SIGHUP it starts at the default."""
    monkeypatch.setattr(runtime_shutdown, "_owned_signals", None)
    signal.signal(signal.SIGHUP, signal.SIG_IGN if ignored else signal.SIG_DFL)
    install_signal_handlers()
    assert (signal.getsignal(signal.SIGHUP) is signal.SIG_IGN) is ignored
    ignored_mask, caught_mask = _trainer_signal_masks(tmp_path)
    sighup_bit = 1 << (signal.SIGHUP - 1)
    assert bool(ignored_mask & sighup_bit) is ignored
    assert not caught_mask & sighup_bit


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "linux", reason="reads Linux procfs SigIgn")
def test_trainer_starts_with_the_signals_python_ignores_at_default(tmp_path: Path) -> None:
    """A trainer starts with SIGPIPE and SIGXFSZ at their defaults, as a program a shell starts does, although the guardian that launches it is a Python process and ignores both."""
    assert signal.getsignal(signal.SIGPIPE) is signal.SIG_IGN
    ignored_mask, _caught = _trainer_signal_masks(tmp_path)
    for restored in (signal.SIGPIPE, signal.SIGXFSZ):
        assert not ignored_mask & (1 << (restored - 1)), restored.name


def _trainer_signal_masks(tmp_path: Path) -> tuple[int, int]:
    """Run a supervised trainer that records its own signal dispositions as it starts.

    :param Path tmp_path: Scratch directory for the attempt and the recorded status.
    :return tuple[int, int]: The trainer's ignored and caught signal masks from procfs.
    """
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    status_out = tmp_path / "status.txt"
    with (
        (attempt_dir / "stdout.log").open("w") as stdout,
        (attempt_dir / "stderr.log").open("w") as stderr,
    ):
        result = run_supervised(
            f"cp /proc/self/status {status_out}",
            env=dict(os.environ),
            stdout=stdout,
            stderr=stderr,
            timeout=30.0,
            attempt_dir=attempt_dir,
            attempt_id="signal-mask-attempt",
        )
    assert result.return_code == 0
    fields = dict(line.split(":", 1) for line in status_out.read_text().splitlines())
    return int(fields["SigIgn"], 16), int(fields["SigCgt"], 16)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("body", "marker"),
    [
        pytest.param(
            "signal.signal(signal.SIGTERM, lambda *_: print('host-handler', flush=True))\n"
            "signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGTERM,))\n"
            "print('queued', flush=True)\n"
            # Thread-directed, so the signal stays pending on the masked main thread. A
            # process-directed one goes to an unmasked library pool thread, and the host
            # handler then runs if the main thread is slow to reach the installation.
            "signal.pthread_kill(threading.get_ident(), signal.SIGTERM)\n"
            "install_signal_handlers()\n",
            "queued",
            id="pending-before-installation",
        ),
        pytest.param(
            "signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGTERM,))\n"
            "install_signal_handlers()\n"
            "with defer_shutdown_signals():\n"
            "    print('queued', flush=True)\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n",
            "queued",
            id="inherited-shutdown-mask",
        ),
        pytest.param(
            "install_signal_handlers()\n"
            "with defer_shutdown_signals(), _launch_lock:\n"
            "    print('queued', flush=True)\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n",
            "queued",
            id="launch-lock",
        ),
        pytest.param(
            "install_signal_handlers()\n"
            "with defer_shutdown_signals():\n"
            "    with _lock:\n"
            "        print('locked', flush=True)\n"
            "        os.kill(os.getpid(), signal.SIGTERM)\n",
            "locked",
            id="registry-lock",
        ),
    ],
)
def test_deferred_sigterm_exits_without_deadlocking(body: str, marker: str) -> None:
    """Queued shutdown uses installed handlers before unblocking or leaving critical locks."""
    code = (
        "import os, signal, threading\n"
        "from phasesweep.runtime.shutdown import (install_signal_handlers, "
        "defer_shutdown_signals, _launch_lock, _lock)\n"
        + body
        + "print('post-context', flush=True)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        timeout=5.0,
        check=False,
    )
    assert marker in proc.stdout
    assert "host-handler" not in proc.stdout
    assert proc.returncode == 128 + signal.SIGTERM


@pytest.mark.integration
def test_sigterm_via_worker_thread_mid_launch_window_defers_instead_of_deadlocking() -> None:
    """A signal tripped by a non-main thread mid-window must defer, not deadlock.

    Kernel masking in ``defer_shutdown_signals`` only covers the main thread.
    Library pools (e.g. BLAS workers pulled in via numpy/optuna) keep SIGTERM
    unblocked, so a process-directed SIGTERM sent during the masked launch
    window is delivered to one of them — and CPython then runs the Python
    handler in the main thread anyway, mid-critical-section. A handler that
    re-acquired ``_launch_lock`` held by that same thread would hang until the
    MCP server's cancellation grace SIGKILLed the runner with no status.json written.
    The handler must record the signal and let the window exit service it.
    """
    code = r"""
import os, signal, threading, time
import phasesweep.runtime.shutdown as shutdown_mod
from phasesweep.runtime.shutdown import install_signal_handlers, defer_shutdown_signals, _launch_lock

install_signal_handlers()

# Stand-in for a BLAS pool worker: SIGTERM stays unblocked here, so the kernel
# delivers the process-directed signal to this thread while the main thread is
# masked inside the launch window.
ready = threading.Event()
def helper():
    ready.set()
    threading.Event().wait(30)
threading.Thread(target=helper, daemon=True).start()
assert ready.wait(5)

with defer_shutdown_signals(), _launch_lock:
    os.kill(os.getpid(), signal.SIGTERM)
    deadline = time.time() + 5
    while shutdown_mod._deferred_shutdown_signum is None and time.time() < deadline:
        time.sleep(0.005)
    print("recorded-mid-window" if shutdown_mod._deferred_shutdown_signum is not None
          else "never-recorded", flush=True)
print("post-context", flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        timeout=15.0,
        check=False,
    )
    assert "recorded-mid-window" in proc.stdout, proc.stdout + proc.stderr
    assert "post-context" not in proc.stdout  # window exit must raise the shutdown
    assert proc.returncode == 128 + signal.SIGTERM


def test_a_launch_while_a_shutdown_is_serviced_starts_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch that reaches the launch lock after the handler named its signal is refused before any spawn."""
    monkeypatch.setattr(
        "phasesweep.runtime.process.servicing_shutdown_signal", lambda: signal.SIGTERM
    )
    ran = tmp_path / "ran"
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    with (
        (attempt_dir / "stdout.log").open("w") as stdout,
        (attempt_dir / "stderr.log").open("w") as stderr,
        pytest.raises(
            ShutdownLaunchRefusedError,
            match="^trainer launch refused: stopped by SIGTERM$",
        ),
    ):
        run_supervised(
            f"{sys.executable} -c 'open({str(ran)!r}, \"w\")'",
            env=dict(os.environ),
            stdout=stdout,
            stderr=stderr,
            timeout=10.0,
            attempt_dir=attempt_dir,
            attempt_id="refused-attempt",
        )
    assert not ran.exists()
    assert not (attempt_dir / PROCESS_IDENTITY_FILE).exists()
    lifecycle = json.loads((attempt_dir / ATTEMPT_LIFECYCLE_FILE).read_text())
    assert lifecycle["state"] == "exited"
    assert lifecycle["cleanup_confirmed"] is True


def _assert_shutdown_recovery(
    experiment: Experiment, tmp_path: Path, stopped: PhaseSweepShutdown, interrupted_count: int
) -> None:
    """Check the SIGTERM exit and the one remaining result after resuming the sweep.

    :param Experiment experiment: Sweep whose first invocation stopped.
    :param Path tmp_path: Directory holding the trial result files.
    :param PhaseSweepShutdown stopped: Shutdown observed by the interrupted invocation.
    :param int interrupted_count: Number of results already written when the sweep stopped.
    """
    assert stopped.code == 128 + signal.SIGTERM
    assert len(list(tmp_path.rglob("r.json"))) == interrupted_count
    assert set(run_experiment(experiment)) == {"p"}
    assert len(list(tmp_path.rglob("r.json"))) == interrupted_count + 1


@pytest.mark.integration
def test_a_shutdown_serviced_before_a_run_stops_that_run_before_any_launch(
    tmp_path: Path,
) -> None:
    """A shutdown serviced while no run is under way, its exit discarded, stops the next run's start with the signal's status and launches nothing; the run after that trains."""
    # The CLI and the MCP runner own the signals from process start, before any run's scope.
    install_signal_handlers()
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    # Stands in for a validation callback that discards the handler's exit.
    with pytest.raises(PhaseSweepShutdown):
        runtime_shutdown._shutdown_handler(signal.SIGTERM, None)

    with pytest.raises(PhaseSweepShutdown) as stopped:
        run_experiment(experiment)

    _assert_shutdown_recovery(experiment, tmp_path, stopped.value, interrupted_count=0)


@pytest.mark.integration
def test_a_shutdown_discarded_between_trials_ends_its_run_and_not_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shutdown whose exit is discarded between two trials refuses the next launch and ends the run with the signal's status; the next run in the same process trains."""
    install_signal_handlers()
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=2
    )
    after_trial = phase_module._after_trial

    def discard_a_shutdown_after_the_first_trial(
        run: phase_module._PhaseExecution, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> None:
        after_trial(run, study, trial)
        if trial.number == 0:
            with contextlib.suppress(PhaseSweepShutdown):
                runtime_shutdown._shutdown_handler(signal.SIGTERM, None)

    with monkeypatch.context() as patch:
        patch.setattr(phase_module, "_after_trial", discard_a_shutdown_after_the_first_trial)
        with pytest.raises(PhaseSweepShutdown) as stopped:
            run_experiment(experiment)

    _assert_shutdown_recovery(experiment, tmp_path, stopped.value, interrupted_count=1)


@pytest.mark.integration
@pytest.mark.parametrize("guardian_wait_locked", [False, True])
def test_cleanup_takes_over_when_guardian_dies_in_final_confirmation(
    monkeypatch: pytest.MonkeyPatch, guardian_wait_locked: bool
) -> None:
    """Final-window guardian death triggers direct cleanup even when its waitpid lock is held."""
    import phasesweep.runtime.reaper as reaper

    command = [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(60)",
    ]
    trainer = subprocess.Popen(command, stdout=subprocess.PIPE, start_new_session=True)
    guardian = subprocess.Popen(command, stdout=subprocess.PIPE, start_new_session=True)
    real_probe = reaper._supervisor.group_alive
    killed_guardian = False

    def probe(pgid: int, members: list[int] | None = None) -> bool:
        nonlocal killed_guardian
        if pgid == trainer.pid and not killed_guardian:
            killed_guardian = True
            guardian.kill()
            # Reap without the Popen lock so the locked case still probes group liveness.
            deadline = time.monotonic() + 5
            while True:
                waited, status = os.waitpid(guardian.pid, os.WNOHANG)
                if waited == guardian.pid:
                    assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL
                    break
                assert time.monotonic() < deadline
                time.sleep(0.01)
        return real_probe(pgid, members)

    try:
        for proc in (trainer, guardian):
            assert proc.stdout is not None and fd_ready(proc.stdout.fileno(), timeout=5)
            assert proc.stdout.readline() == b"ready\n"
        monkeypatch.setattr(reaper._supervisor, "group_alive", probe)
        if guardian_wait_locked:
            guardian._waitpid_lock.acquire()
        try:
            verdicts = reaper._terminate_process_groups(
                (trainer.pid,), grace_seconds=0.0, guardians={trainer.pid: guardian}
            )
        finally:
            if guardian_wait_locked:
                guardian._waitpid_lock.release()
        assert killed_guardian
        assert verdicts == {trainer.pid: True}
        assert not real_probe(trainer.pid)
    finally:
        for proc in (trainer, guardian):
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
