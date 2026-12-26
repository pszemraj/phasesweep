"""Shutdown-signal handling and the live-child registry it drains.

A SIGHUP ignored when ownership is first taken, as under ``nohup``, stays ignored.
"""

from __future__ import annotations

import contextlib
import logging
import signal
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from types import FrameType

from phasesweep.runtime.reaper import _KILL_GRACE_SECONDS, _terminate_process_groups
from phasesweep.runtime.terminal import REPORT_LOGGER, ReportText, plural

# Process supervision logs on one channel, whichever module does the work.
log = logging.getLogger("phasesweep.runtime.process")
# The one line a person reads when a signal arrives; everything else stays in run.log.
console = logging.getLogger(REPORT_LOGGER)

#: What the interrupt line calls a registered trainer; every other label names a worker.
TRAINER_LABEL = "trial"

_INSTALL_FROM_MAIN_THREAD = (
    "Shutdown signals can be owned only from the main thread; "
    "call install_signal_handlers() there at process start."
)


@dataclass(frozen=True)
class _RegisteredGroup:
    """A live process group the shutdown handler stops, and what the interrupt line calls it."""

    guardian: subprocess.Popen[bytes]
    label: str


_lock = threading.Lock()
_active_children: dict[int, _RegisteredGroup] = {}  # pgid -> its guardian and label

# Serialize spawning and registration against the handler's child snapshot.
# The handler waits until each in-flight launch registers its PGID or fails.
_launch_lock = threading.Lock()
_shutdown_handler_lock = threading.Lock()
# The package must import anywhere so that
# require_supported_runtime(), not an AttributeError, reports a host without SIGHUP.
# Code that installs, masks or drains these goes through _owned_shutdown_signals().
_SHUTDOWN_SIGNALS: tuple[int, ...] = tuple(
    signal.Signals[name] for name in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, name)
)
_SIGHUP = signal.Signals.__members__.get("SIGHUP")
# Fixed by the first ownership in this process.
_owned_signals: tuple[int, ...] | None = None

# What signal.getsignal returns and signal.signal accepts.
_SignalHandler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None


def _owned_shutdown_signals(*, taking_ownership: bool = False) -> tuple[int, ...]:
    """Return the shutdown signals phasesweep owns in this process.

    The first ownership fixes the set; a SIGHUP ignored then (``nohup``) is left out for good.

    :param bool taking_ownership: The caller is about to install handlers, fixing the set.
    :return tuple[int, ...]: The owned signals, in ``_SHUTDOWN_SIGNALS`` order.
    """
    global _owned_signals
    if _owned_signals is not None:
        return _owned_signals
    owned = tuple(
        sig
        for sig in _SHUTDOWN_SIGNALS
        if sig != _SIGHUP or signal.getsignal(sig) is not signal.SIG_IGN
    )
    if taking_ownership:
        _owned_signals = owned
    return owned


@dataclass(frozen=True)
class ShutdownCleanupReport:
    """Cleanup evidence captured when the orchestrator handles a shutdown signal."""

    signum: int
    cleanup_confirmed: bool
    child_pgids: tuple[int, ...]


class SignalOwnershipUnavailableError(RuntimeError):
    """Raised when shutdown-signal ownership is needed but cannot be taken here."""


class PhaseSweepShutdown(SystemExit):
    """SystemExit carrying cleanup evidence and post-publication state."""

    def __init__(self, signum: int, report: ShutdownCleanupReport) -> None:
        """Create a POSIX-style signaled exit with structured cleanup evidence.

        :param int signum: Shutdown signal that triggered the exit; the code is ``128 + signum``.
        :param ShutdownCleanupReport report: Cleanup evidence for the groups it terminated.
        """
        super().__init__(128 + signum)
        self.signum = signum
        self.report = report
        # Set by the engine's post-publication shutdown checkpoint.
        self.published_result_committed = False


def shutdown_raised_over(exc: BaseException) -> PhaseSweepShutdown | None:
    """Return the shutdown ``exc`` is, or was raised while handling or from.

    The handler raises at whatever bytecode runs, so a library's cleanup can raise over it.

    :param BaseException exc: An exception leaving the code a shutdown may interrupt.
    :return PhaseSweepShutdown | None: The first shutdown in its cause and context chains.
    """
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if isinstance(current, PhaseSweepShutdown):
            return current
        if id(current) not in seen:
            seen.add(id(current))
            pending.extend(
                link for link in (current.__cause__, current.__context__) if link is not None
            )
    return None


# Kernel masks are per-thread; CPython dispatches all Python handlers on the
# main thread, including signals delivered elsewhere. Defer there to avoid
# re-entering launch/registry locks; the outermost exit services the signal.
# These variables are mutated only on the main thread.
_deferred_shutdown_signum: int | None = None
_main_thread_defer_depth = 0

# Set before the child snapshot lock: workers record interruption and refuse
# launches, or register a child the snapshot includes. Reset at the next run.
_servicing_signum: int | None = None

# The handler raises in whatever frame the signal interrupted, and some frames discard what they
# raise (a pydantic validation callback, a finalizer). A shutdown raised while no run is under
# way is kept here until the next run's start raises it again instead of training.
_owed_shutdown: ShutdownCleanupReport | None = None


@dataclass
class _ParallelShutdown:
    """Cleanup evidence to raise once the main thread has joined the workers."""

    report: ShutdownCleanupReport | None = None


_parallel_shutdown: _ParallelShutdown | None = None

# Wake worker waits after ``_servicing_signum`` is set.
_shutdown_wakers: list[Callable[[], None]] = []


@contextlib.contextmanager
def defer_parallel_shutdown_exit(n_jobs: int) -> Iterator[None]:
    """Stop children immediately but let the parallel scheduler release its locks.

    Raising inside a wait can leave a future locked by the main thread while it
    joins the very worker that needs the lock to finish. The trial callback stops
    scheduling and the main thread raises with the handler's original report.

    :param int n_jobs: Number of jobs passed to the optimizer.
    :return Iterator[None]: Context for one optimization batch.
    :raises PhaseSweepShutdown: A shutdown was handled during the batch.
    """
    global _parallel_shutdown
    if n_jobs == 1 or threading.current_thread() is not threading.main_thread():
        yield
        return
    pending = _ParallelShutdown()
    try:
        _parallel_shutdown = pending
        yield
    finally:
        _parallel_shutdown = None
        if pending.report is not None:
            raise PhaseSweepShutdown(pending.report.signum, pending.report)


def signal_name(signum: int) -> str:
    """Name a signal as the interrupt line, the recorded cause and the log lines show it.

    :param int signum: Signal number.
    :return str: Its name, such as ``SIGINT``, or ``signal N`` for a number with none.
    """
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


def interruption_cause(signum: int) -> str:
    """Return the cause text recorded for a trial the orchestrator's shutdown signal stopped.

    :param int signum: The shutdown signal being serviced.
    :return str: The cause, such as ``stopped by SIGINT``.
    """
    return f"stopped by {signal_name(signum)}"


class ShutdownLaunchRefusedError(RuntimeError):
    """Raised by a launch that a shutdown being serviced refused before any process started."""

    def __init__(self, signum: int) -> None:
        """Name the signal that refused the launch.

        :param int signum: The shutdown signal being serviced.
        """
        super().__init__(f"trainer launch refused: {interruption_cause(signum)}")
        self.signum = signum


def servicing_shutdown_signal() -> int | None:
    """Return the shutdown signal the handler is servicing.

    :return int | None: The signal number, or ``None`` when no shutdown is under way.
    """
    return _servicing_signum


def register_shutdown_waker(waker: Callable[[], None]) -> None:
    """Have the shutdown handler call ``waker`` once a shutdown is being serviced.

    A waker runs inside the signal handler, so it must only notify threads: no blocking, no I/O.

    :param Callable[[], None] waker: Callable that wakes threads blocked in a wait.
    """
    _shutdown_wakers.append(waker)


def _interrupt_text(signum: int, running: Sequence[str]) -> str:
    """Say in plain words that a shutdown signal arrived and what it stops.

    :param int signum: Shutdown signal number.
    :param Sequence[str] running: Label of each group the signal will stop, in registration order.
    :return str: The line, such as ``Interrupted (SIGINT): stopping 2 trials and waiting ...``.
    """
    name = signal_name(signum)
    if not running:
        # The run may be waiting for a trainer an earlier run left.
        return f"Interrupted ({name}): no trial of this run is running."
    counts = Counter(running)
    trials = counts.pop(TRAINER_LABEL, 0)
    others = [plural(count, label) for label, count in counts.items()]
    if not trials:
        # "trial" keeps the commonest worker-only line, one MLflow request, within 80 columns
        # behind the report's time prefix.
        return f"Interrupted ({name}): no trial is running; stopping {' and '.join(others)}."
    # A trainer that ignores SIGTERM keeps the run silent until its grace period ends, so the
    # line says the run is waiting.
    pronoun = "it" if len(running) == 1 else "them"
    stopping = " and ".join([plural(trials, TRAINER_LABEL), *others])
    return f"Interrupted ({name}): stopping {stopping} and waiting for {pronoun} to exit."


def _shutdown_handler(signum: int, _frame: FrameType | None) -> None:
    """Terminate all tracked process groups, then exit.

    Never call ``proc.wait()`` here: its interrupted waitpid lock is non-reentrant. A critical
    section records the signal for its exit checkpoint; a concurrent invocation just returns.
    An exit raised while no run's scope is open is also owed to the next run's start.

    :param int signum: Shutdown signal number.
    :param FrameType | None _frame: Unused frame required by the signal handler protocol.
    :raises PhaseSweepShutdown: When neither cleanup nor the exit is deferred.
    """
    global _deferred_shutdown_signum, _owed_shutdown, _servicing_signum

    # A second signal must not re-enter registry locks or replace the first
    # handler's cleanup evidence.
    if not _shutdown_handler_lock.acquire(blocking=False):
        return

    # The signal can land inside a write to the terminal, which then refuses every line written
    # here, and so does logging's own report of that, by raising. No line may cost the stop.
    report_errors, logging.raiseExceptions = logging.raiseExceptions, False
    try:
        if _main_thread_defer_depth > 0:
            # Avoid reacquiring locks held by the interrupted critical section.
            _deferred_shutdown_signum = signum
            return
        # This invocation supersedes every recorded-but-unserviced signal.
        _deferred_shutdown_signum = None
        _servicing_signum = signum
        for waker in _shutdown_wakers:
            try:
                waker()
            except Exception:
                log.debug(
                    "Failed to wake a waiting thread after %s", signal_name(signum), exc_info=True
                )

        with _launch_lock, _lock:
            registered = dict(_active_children)
        guardians = {pgid: group.guardian for pgid, group in registered.items()}
        pgids = tuple(registered)

        console.info(
            ReportText(_interrupt_text(signum, [group.label for group in registered.values()]))
        )

        confirmed_by_pgid: dict[int, bool] = {}
        try:
            confirmed_by_pgid = _terminate_process_groups(
                pgids,
                grace_seconds=_KILL_GRACE_SECONDS,
                guardians=guardians,
            )
        except Exception:
            log.exception(
                "Failed while cleaning child process groups after %s", signal_name(signum)
            )

        cleanup_confirmed = all(confirmed_by_pgid.get(pgid, False) for pgid in pgids)
        report = ShutdownCleanupReport(
            signum=signum,
            cleanup_confirmed=cleanup_confirmed,
            child_pgids=pgids,
        )
        if cleanup_confirmed:
            # The expected outcome of a shutdown, so the console says nothing more about it.
            log.info(
                "Received %s; confirmed cleanup for %s",
                signal_name(signum),
                plural(len(pgids), "child group"),
            )
        else:
            uncertain = [pgid for pgid in pgids if not confirmed_by_pgid.get(pgid, False)]
            log.error(
                "Received %s; process groups %s could not be confirmed gone.",
                signal_name(signum),
                uncertain,
            )

        if _parallel_shutdown is not None:
            first = _parallel_shutdown.report
            if first is not None:
                # A repeated signal finds the groups already stopped, so it adds to the first
                # handler's evidence and never replaces it.
                report = ShutdownCleanupReport(
                    signum=first.signum,
                    cleanup_confirmed=first.cleanup_confirmed and cleanup_confirmed,
                    child_pgids=tuple(dict.fromkeys((*first.child_pgids, *pgids))),
                )
            _parallel_shutdown.report = report
            return
        if _scope_depth == 0:
            _owed_shutdown = report
        raise PhaseSweepShutdown(signum, report)
    finally:
        logging.raiseExceptions = report_errors
        _shutdown_handler_lock.release()


def _unblock_shutdown_signals() -> None:
    """Ensure the owned shutdown signals can reach the main-thread handler."""
    signal.pthread_sigmask(signal.SIG_UNBLOCK, _owned_shutdown_signals())


# Ownership state. ``_scope_depth`` counts open run scopes under either kind of ownership, so the
# handler can tell a shutdown inside a run from one before it.
_process_lifetime_owner = False
_scope_depth = 0


def install_signal_handlers() -> None:
    """Take process-lifetime ownership of the shutdown signals, reinstalling replaced handlers.

    :raises SignalOwnershipUnavailableError: when called outside the main thread.
    """
    global _process_lifetime_owner
    if threading.current_thread() is not threading.main_thread():
        raise SignalOwnershipUnavailableError(_INSTALL_FROM_MAIN_THREAD)
    owned = _owned_shutdown_signals(taking_ownership=True)
    stale = [sig for sig in owned if signal.getsignal(sig) is not _shutdown_handler]
    if stale and _process_lifetime_owner:
        log.debug(
            "Shutdown handler(s) for %s were replaced after phasesweep installed its own; "
            "reinstalling them for child cleanup.",
            ", ".join(signal_name(sig) for sig in stale),
        )
    for sig in stale:
        signal.signal(sig, _shutdown_handler)
    _process_lifetime_owner = True
    _unblock_shutdown_signals()


def _restore_host_signal_state(
    prior_handlers: dict[int, _SignalHandler],
    prior_mask: Collection[int],
) -> Exception | None:
    """Restore the embedding process's shutdown handlers and signal mask.

    Block signals, restore handlers, then restore the mask, continuing past a failed handler.

    :param dict[int, _SignalHandler] prior_handlers: Handlers captured before the scope.
    :param Collection[int] prior_mask: Thread signal mask captured before the scope.
    :return Exception | None: The first restoration failure, or ``None``.
    """
    signal.pthread_sigmask(signal.SIG_BLOCK, _owned_shutdown_signals())
    restoration_error: Exception | None = None
    for sig, handler in prior_handlers.items():
        if handler is None:
            log.debug(
                "%s had no Python-level handler before this scope; leaving "
                "phasesweep's shutdown handler installed for it.",
                signal_name(sig),
            )
            continue
        try:
            signal.signal(sig, handler)
        except Exception as exc:  # continue past one bad restore
            log.debug(
                "Failed to restore the prior handler for %s after scope exit",
                signal_name(sig),
                exc_info=True,
            )
            if restoration_error is None:
                restoration_error = exc
    signal.pthread_sigmask(signal.SIG_SETMASK, prior_mask)
    return restoration_error


@contextlib.contextmanager
def signal_handler_scope() -> Iterator[None]:
    """Own shutdown signals for one run, temporarily unless ownership is process-lifetime.

    Nested calls share ownership; process-lifetime ownership skips installation and restoration.
    The outermost entry starts the run with no shutdown under way, or raises one owed from before.

    :raises PhaseSweepShutdown: A shutdown raised while no run was under way is owed to this one.
    :raises SignalOwnershipUnavailableError: when off the main thread without lifetime ownership.
    :return Iterator[None]: Context for the run whose children require shutdown cleanup.
    """
    global _owed_shutdown, _scope_depth, _servicing_signum

    on_main_thread = threading.current_thread() is threading.main_thread()
    if not (_process_lifetime_owner or on_main_thread):
        raise SignalOwnershipUnavailableError(_INSTALL_FROM_MAIN_THREAD)
    if _scope_depth == 0:
        owed, _owed_shutdown = _owed_shutdown, None
        if owed is not None:
            # The frame it was raised in may have discarded it, so this run starts nothing. The
            # recorded report keeps its cleanup evidence and prints no second interrupt line.
            raise PhaseSweepShutdown(owed.signum, owed)
        # A shutdown serviced inside an earlier run that has ended does not stop this one.
        _servicing_signum = None
    if _process_lifetime_owner:
        if on_main_thread:
            install_signal_handlers()
        _scope_depth += 1
        try:
            yield
        finally:
            _scope_depth -= 1
        return

    if _scope_depth > 0:
        _scope_depth += 1
        try:
            yield
        finally:
            _scope_depth -= 1
        return

    owned = _owned_shutdown_signals(taking_ownership=True)
    prior_handlers: dict[int, _SignalHandler] = {sig: signal.getsignal(sig) for sig in owned}
    # Read the mask without changing it.
    prior_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    _scope_depth = 1
    try:
        for sig in owned:
            signal.signal(sig, _shutdown_handler)
        _unblock_shutdown_signals()
        yield
    finally:
        _scope_depth = 0
        restoration_error: Exception | None = None
        if not _process_lifetime_owner:
            restoration_error = _restore_host_signal_state(prior_handlers, prior_mask)
        if restoration_error is not None:
            if sys.exc_info()[1] is None:
                raise restoration_error
            log.debug(
                "Signal handler restoration failed while another exception was already "
                "propagating out of this scope; not overriding it: %s",
                restoration_error,
            )


@contextlib.contextmanager
def defer_shutdown_signals() -> Iterator[None]:
    """Defer shutdown handling until the outermost critical section exits.

    Kernel masking covers this thread; main-thread deferral also covers signals sent to others.

    :return Iterator[None]: Context for the critical section.
    """
    global _main_thread_defer_depth
    is_main = threading.current_thread() is threading.main_thread()
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, _owned_shutdown_signals())
    if is_main:
        _main_thread_defer_depth += 1
    try:
        yield
    finally:
        if is_main:
            _main_thread_defer_depth -= 1
        # Mask restoration delivers queued signals after deferral ends.
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        if is_main and _main_thread_defer_depth == 0 and _deferred_shutdown_signum is not None:
            service_pending_shutdown()


def service_pending_shutdown() -> None:
    """Deliver a deferred shutdown signal before starting new work.

    It raises in this checkpoint's caller, which receives the exit, so the next run owes nothing.

    :raises PhaseSweepShutdown: when a signal is pending and no critical section is open.
    """
    global _deferred_shutdown_signum, _owed_shutdown
    signum = _deferred_shutdown_signum
    _deferred_shutdown_signum = None
    if signum is not None:
        try:
            _shutdown_handler(signum, None)
        except PhaseSweepShutdown:
            _owed_shutdown = None
            raise


@dataclass
class AbsorbedShutdown:
    """Outcome of one :func:`absorb_shutdown_signals` window."""

    signum: int | None = None


@contextlib.contextmanager
def absorb_shutdown_signals() -> Iterator[AbsorbedShutdown]:
    """Complete a one-way commit before servicing shutdown.

    Signals arriving inside the window are retained for a later shutdown checkpoint.

    :return Iterator[AbsorbedShutdown]: Outcome whose ``signum`` is set on window exit.
    """
    global _main_thread_defer_depth
    global _deferred_shutdown_signum
    absorbed = AbsorbedShutdown()
    is_main = threading.current_thread() is threading.main_thread()
    # One set for the whole window: a SIGHUP left ignored is neither blocked nor drained.
    owned = _owned_shutdown_signals()
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, owned)
    if is_main:
        _main_thread_defer_depth += 1
    try:
        yield absorbed
    finally:
        drained: int | None = None
        if hasattr(signal, "sigtimedwait"):
            # A timed wait cannot block if another thread receives the signal first.
            while True:
                info = signal.sigtimedwait(owned, 0)
                if info is None:
                    break
                drained = info.si_signo
        elif is_main:
            # Deliver even an outer scope's masked signals into Python deferral,
            # which stays active until after the original mask is restored.
            signal.pthread_sigmask(signal.SIG_UNBLOCK, owned)
        else:
            # Workers cannot dispatch Python handlers. Observe without consuming
            # so restoration still delivers shutdown to the owning main thread.
            pending = signal.sigpending()
            drained = next((sig for sig in owned if sig in pending), None)
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        if is_main:
            _main_thread_defer_depth -= 1
            recorded = _deferred_shutdown_signum
            absorbed.signum = recorded if recorded is not None else drained
            if recorded is None and drained is not None:
                # Keep the drained signal pending for the next checkpoint.
                _deferred_shutdown_signum = drained
        else:
            absorbed.signum = drained


def _register(proc: subprocess.Popen[bytes], *, label: str, pgid: int) -> None:
    """Add a launched guardian's trainer group to the registry the shutdown handler stops.

    :param subprocess.Popen[bytes] proc: The guardian.
    :param str label: What the interrupt line calls the group, such as ``MLflow request``.
    :param int pgid: The trainer group ``proc`` guards.
    """
    with _lock:
        _active_children[pgid] = _RegisteredGroup(proc, label)


def _unregister(pgid: int) -> None:
    """Remove a process group from the registry; an unregistered group is ignored.

    :param int pgid: The registered process group.
    """
    with defer_shutdown_signals(), _lock:
        _active_children.pop(pgid, None)
