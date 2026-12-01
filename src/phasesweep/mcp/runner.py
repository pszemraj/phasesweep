"""Run one detached sweep and persist its terminal status."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

from phasesweep.config.io import load_experiment_snapshot
from phasesweep.config.models import Experiment
from phasesweep.engine.artifacts import LOG_FORMAT
from phasesweep.engine.run import PublicationHook, TerminalReport, run_experiment
from phasesweep.engine.state import Winner
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.mcp.errors import recover_run_step
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.runs import (
    LAUNCH_ACK_BYTE,
    LAUNCH_READY_BYTE,
    RUNNER_HEARTBEAT_INTERVAL_SECONDS,
    RunHandle,
    RunStore,
    write_status_file,
)
from phasesweep.mcp.snapshots import (
    capture_pre_generation_result_snapshot,
    capture_result_snapshot,
    finalize_result_snapshot,
    mark_result_snapshot_published,
)
from phasesweep.runtime.files import open_private_text
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.reaper import read_boot_id, read_pid_namespace, read_proc_starttime
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    absorb_shutdown_signals,
    defer_shutdown_signals,
    install_signal_handlers,
    signal_name,
)
from phasesweep.runtime.time import utc_now_iso

#: This module's file, which the MCP server launches by path as the detached runner.
RUNNER_SCRIPT_PATH = Path(__file__).resolve()

log = logging.getLogger("phasesweep.mcp.runner")


def _terminal_error(
    report: TerminalReport | None, fallback: BaseException
) -> tuple[BaseException, str | None, BaseException | None]:
    """Return the engine's primary error, its stage and its cleanup error, or the fallback's.

    A failure with no report came before the engine claimed a generation, so it is preflight.

    :param TerminalReport | None report: Engine terminal report, when one was delivered.
    :param BaseException fallback: Exception caught by the runner.
    :return tuple[BaseException, str | None, BaseException | None]: Primary error, failure
        stage and recorded cleanup error.
    """
    if report is None:
        return fallback, "preflight", None
    return report.primary_error or fallback, report.failure_stage, report.cleanup_error


# Sub-second backoffs between the three attempts of a terminal status write.
_STATUS_WRITE_BACKOFF_SECONDS: tuple[float, ...] = (0.05, 0.25)


def _write_status_file_with_retry(status_path: Path, payload: dict[str, object]) -> None:
    """Write terminal status, retrying only :class:`OSError`.

    :param Path status_path: Destination ``status.json`` path for the run.
    :param dict[str, object] payload: JSON-serializable terminal status payload.
    :raises OSError: The last attempt's persistence failure.
    :raises Exception: Any other failure, from the first attempt.
    """
    attempts = len(_STATUS_WRITE_BACKOFF_SECONDS) + 1
    for attempt, backoff in enumerate((*_STATUS_WRITE_BACKOFF_SECONDS, None), start=1):
        try:
            write_status_file(status_path, payload)
        except OSError:
            if backoff is None:
                raise
            log.warning(
                "failed to persist terminal status (attempt %d of %d); retrying in %.2fs",
                attempt,
                attempts,
                backoff,
                exc_info=True,
            )
            time.sleep(backoff)
        else:
            return


class _RunnerPublicationHook(PublicationHook):
    """Durably bridge the engine publication pointer to one MCP run snapshot."""

    def __init__(self, status_path: Path, status: dict[str, object]) -> None:
        """Create an empty publication transaction for one detached run.

        :param Path status_path: Durable MCP status file for the run.
        :param dict[str, object] status: Shared terminal-status facts.
        """
        self._status_path = status_path
        self._status = status
        self.snapshot: JsonObject | None = None
        self.state: Literal["prepared", "committed"] | None = None
        self.generation_id: str | None = None
        self.summary: Mapping[str, object] | None = None

    def prepare(
        self,
        *,
        experiment: Experiment,
        generation_id: str,
        winners: Mapping[str, Winner],
        summary: Mapping[str, object],
    ) -> None:
        """Persist the exact run result before the last-success pointer advances.

        :param Experiment experiment: Executed frozen experiment configuration.
        :param str generation_id: Generation ready for publication.
        :param Mapping[str, Winner] winners: Engine-selected generation winners.
        :param Mapping[str, object] summary: Validated generation summary awaiting publication.
        :raises Exception: If capture, validation, or durable persistence fails.
        """
        snapshot = capture_result_snapshot(
            experiment,
            generation_id=generation_id,
            engine_winners=winners,
        )
        prepared = {
            **self._status,
            "result_snapshot_state": "pending",
            "result_snapshot": snapshot,
            "result_publication_state": "prepared",
            "result_publication_generation_id": generation_id,
        }
        _write_status_file_with_retry(self._status_path, prepared)
        self.snapshot = snapshot
        self.state = "prepared"
        self.generation_id = generation_id
        self.summary = summary
        self._status["result_publication_state"] = "prepared"
        self._status["result_publication_generation_id"] = generation_id

    def committed(self, *, generation_id: str) -> None:
        """Record the committed publication in memory, then persist it.

        :param str generation_id: Generation whose pointer commit completed.
        :raises RuntimeError: If no matching prepared snapshot exists.
        :raises OSError: If the committed receipt cannot be persisted.
        """
        if (
            self.state != "prepared"
            or self.snapshot is None
            or self.generation_id != generation_id
            or self.summary is None
        ):
            raise RuntimeError("publication commit has no matching prepared run snapshot")
        committed = mark_result_snapshot_published(
            self.snapshot,
            generation_id=generation_id,
            published_summary=self.summary,
        )
        self.snapshot = committed
        self.state = "committed"
        self._status["result_publication_state"] = "committed"
        self._status["result_publication_generation_id"] = generation_id
        _write_status_file_with_retry(
            self._status_path,
            {
                **self._status,
                "result_snapshot_state": "pending",
                "result_snapshot": committed,
            },
        )

    def clear_uncommitted_marker(self) -> None:
        """Remove a normally reported preparation whose pointer never committed."""
        if self.state != "prepared":
            return
        self._status.pop("result_publication_state", None)
        self._status.pop("result_publication_generation_id", None)
        self.state = None
        self.generation_id = None
        self.summary = None


def _write_status(
    status_path: Path,
    payload: dict[str, object],
    *,
    result_snapshot: JsonObject | None,
    result_snapshot_error: str | None,
) -> bool:
    """Persist terminal evidence and its snapshot without masking the engine failure.

    A failed final write leaves the durable pending snapshot for operator recovery. Shutdown
    signals stay deferred until persistence finishes.

    :param Path status_path: JSON file where terminal cause should be recorded.
    :param dict[str, object] payload: Status payload containing run id, return code, and error class.
    :param JsonObject | None result_snapshot: Raw snapshot captured under the experiment lock.
    :param str | None result_snapshot_error: Capture error class when no snapshot exists.
    :return bool: Whether any terminal record (pending, complete or failed) reached disk.
    """
    with defer_shutdown_signals():
        terminal = {
            **payload,
            "ended_at": utc_now_iso(),
            "result_snapshot_state": "pending",
        }
        if result_snapshot is not None:
            terminal["result_snapshot"] = result_snapshot
        try:
            _write_status_file_with_retry(status_path, terminal)
        except OSError:
            log.exception(
                "failed to persist terminal status.json after every retry; the sweep's own "
                "outcome is unaffected but this run has no terminal MCP evidence"
            )
            return False
        except Exception as exc:  # terminal evidence must not mask the run's exit
            log.exception("failed to write status.json with the captured result snapshot")
            terminal.pop("result_snapshot", None)
            terminal["result_snapshot_state"] = "failed"
            terminal["result_snapshot_error"] = result_snapshot_error or type(exc).__name__
            try:
                _write_status_file_with_retry(status_path, terminal)
            except Exception:  # no further persistence fallback is available
                log.exception("failed to write status.json without the result snapshot")
                return False
            return True

        try:
            if result_snapshot is None:
                raise RuntimeError(result_snapshot_error or "terminal snapshot was not captured")
            terminal["result_snapshot"] = finalize_result_snapshot(result_snapshot)
        except Exception as exc:  # minimal terminal evidence is already durable
            terminal.pop("result_snapshot", None)
            terminal["result_snapshot_state"] = "failed"
            terminal["result_snapshot_error"] = result_snapshot_error or type(exc).__name__
            log.exception("failed to finalize terminal result snapshot")
        else:
            terminal["result_snapshot_state"] = "complete"

        try:
            _write_status_file_with_retry(status_path, terminal)
        except OSError:
            log.exception(
                "failed to persist the finalized result snapshot state after every retry; "
                f"to recover it, {recover_run_step(str(payload['run_id']))}"
            )
            return True
        except Exception as exc:  # preserve a serializable failed state
            log.exception("failed to finalize result snapshot state in status.json")
            terminal.pop("result_snapshot", None)
            terminal["result_snapshot_state"] = "failed"
            terminal["result_snapshot_error"] = type(exc).__name__
            try:
                _write_status_file_with_retry(status_path, terminal)
            except Exception:  # no further persistence fallback is available
                log.exception("failed to persist result snapshot finalization failure")
        return True


class _RunnerHeartbeat:
    """Refresh one run's heartbeat file's modification time from a daemon thread until stopped."""

    def __init__(self, path: Path, interval_seconds: float) -> None:
        """Create the private heartbeat file and start refreshing it.

        :param Path path: The run's heartbeat path in the MCP state directory.
        :param float interval_seconds: Seconds between refreshes.
        :raises OSError: If the heartbeat file cannot be created.
        :raises UnsafePrivatePathError: If the heartbeat path or its directory is unsafe.
        """
        self._handle = open_private_text(path, "w")
        self._interval_seconds = interval_seconds
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._refresh, name="phasesweep-runner-heartbeat", daemon=True
        )
        self._thread.start()

    def _refresh(self) -> None:
        """Advance the heartbeat's modification time once per interval until stopped."""
        failing = False
        while not self._stopped.wait(self._interval_seconds):
            try:
                os.utime(self._handle.fileno())
            except OSError:
                if not failing:
                    log.warning(
                        "could not refresh the runner heartbeat; a reader in another PID "
                        "namespace may report that this runner has probably stopped",
                        exc_info=True,
                    )
                failing = True
            else:
                failing = False

    def stop(self) -> None:
        """Stop refreshing and close the heartbeat file, which stays with the run's records."""
        self._stopped.set()
        self._thread.join()
        self._handle.close()


def _persist_spawned_handle(
    *,
    state_dir: Path,
    run_id: str,
    experiment_id: str,
    config_sha256: str,
    started_at: str,
    allow_cancel: bool,
) -> RunHandle:
    """Persist this runner's process identity before it launches any training work.

    :param Path state_dir: Server state dir whose ``runs/`` receives the handle.
    :param str run_id: Run id minted by the launching server.
    :param str experiment_id: Catalog id this run belongs to.
    :param str config_sha256: Hash of the config snapshot this runner executes.
    :param str started_at: ISO-8601 UTC launch timestamp recorded by the server.
    :param bool allow_cancel: Cancel permission frozen at launch time.
    :raises RuntimeError: The process start time, boot id or PID namespace is unreadable, or
        the server created no pending handle for ``run_id``.
    :return RunHandle: The spawned handle now on disk.
    """
    store = RunStore(state_dir)
    pid = os.getpid()
    pid_starttime = read_proc_starttime(pid)
    boot_id = read_boot_id()
    pid_namespace = read_pid_namespace()
    if pid_starttime is None or boot_id is None or pid_namespace is None:
        unreadable = [
            name
            for name, value in (
                ("process start time", pid_starttime),
                ("boot id", boot_id),
                ("PID namespace", pid_namespace),
            )
            if value is None
        ]
        raise RuntimeError(
            f"cannot persist a PID-reuse-safe MCP runner handle: {', '.join(unreadable)} "
            "unavailable"
        )
    pending = store.get(run_id)
    if pending is None:
        raise RuntimeError(f"cannot persist runner identity for unknown run {run_id!r}")
    handle = replace(
        pending,
        experiment_id=experiment_id,
        config_sha256=config_sha256,
        pid=pid,
        pgid=os.getpgrp(),
        pid_starttime=pid_starttime,
        started_at=started_at,
        launch_state="spawned",
        allow_cancel=allow_cancel,
        boot_id=boot_id,
        pid_namespace=pid_namespace,
    )
    store.update(handle)
    return handle


def _complete_launch_handshake(ready_fd: int, ack_fd: int, lease_fd: int) -> None:
    """Report a durable process receipt and block until the server acknowledges it.

    :param int ready_fd: Pipe descriptor receiving the runner-ready byte.
    :param int ack_fd: Pipe descriptor supplying the server acknowledgement.
    :param int lease_fd: Inherited lease proving a child exists before its receipt.
    :raises RuntimeError: If either half of the launch handshake is unavailable.
    """
    try:
        if os.write(ready_fd, LAUNCH_READY_BYTE) != len(LAUNCH_READY_BYTE):
            raise RuntimeError("could not report the durable MCP launch receipt")
    except OSError as exc:
        raise RuntimeError("could not report the durable MCP launch receipt") from exc
    finally:
        with contextlib.suppress(OSError):
            os.close(ready_fd)
        with contextlib.suppress(OSError):
            os.close(lease_fd)
    try:
        acknowledgement = os.read(ack_fd, len(LAUNCH_ACK_BYTE))
    except OSError as exc:
        raise RuntimeError("could not receive the MCP launch acknowledgement") from exc
    finally:
        with contextlib.suppress(OSError):
            os.close(ack_fd)
    if acknowledgement != LAUNCH_ACK_BYTE:
        raise RuntimeError("MCP server exited before acknowledging the runner launch")


def main(argv: list[str] | None = None) -> int:
    """Run one config to completion and record its terminal cause in status.json.

    :param list[str] | None argv: Argument vector; defaults to ``sys.argv``.
    :return int: Zero for a completed sweep with durable terminal evidence; one if the
        sweep completed but status.json could not be persisted.
    :raises RuntimeError: The config snapshot is unreadable or its hash mismatches.
    :raises PhaseSweepShutdown: Cancellation, after recording its cause. A signal absorbed
        during successful terminal capture preserves that successful status and exits
        with the POSIX signalled code.
    :raises ProcessCleanupUncertainError: Cleanup is unconfirmed, after recording uncertainty.
    :raises BaseException: Handle-write or engine failure, after recording its terminal cause.
    """
    parser = argparse.ArgumentParser(prog="phasesweep mcp runner")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", required=True, type=Path)  # snapshot, server-supplied
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--status-path", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--launch-ready-fd", type=int)
    parser.add_argument("--launch-ack-fd", type=int)
    parser.add_argument("--launch-lease-fd", type=int)
    parser.add_argument("--cwd", required=True, type=Path)
    parser.add_argument("--allow-cancel", action="store_true")
    parser.add_argument("--from-phase", default=None)
    args = parser.parse_args(argv)
    launch_fds = (args.launch_ready_fd, args.launch_ack_fd, args.launch_lease_fd)
    if any(fd is None for fd in launch_fds) and any(fd is not None for fd in launch_fds):
        parser.error(
            "--launch-ready-fd, --launch-ack-fd, and --launch-lease-fd must be supplied together"
        )

    project_cwd = args.cwd.expanduser()
    config_path = args.config
    status_path = args.status_path
    state_dir = args.state_dir

    # stderr is the server-captured run log; stdout stays free of runner diagnostics.
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format=LOG_FORMAT,
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Config loading and identity persistence must also produce cancellation status.
    install_signal_handlers()

    status: dict[str, object] = {
        "run_id": args.run_id,
        "from_phase": args.from_phase,
        "returncode": 0,
        "error_class": None,
        "cleanup_confirmed": True,
        "failure": None,
    }
    result_snapshot: JsonObject | None = None
    result_snapshot_error: str | None = None
    terminal_report: TerminalReport | None = None
    config: Experiment | None = None
    status_persisted = False
    publication_hook = _RunnerPublicationHook(status_path, status)
    heartbeat: _RunnerHeartbeat | None = None
    try:
        # The heartbeat starts before the identity is durable, so no reader finds a
        # spawned runner without one, and stops only once terminal status is durable.
        heartbeat = _RunnerHeartbeat(
            RunStore(state_dir).heartbeat_path(args.run_id), RUNNER_HEARTBEAT_INTERVAL_SECONDS
        )
        # Persist identity even if the spawning server has exited.
        handle = _persist_spawned_handle(
            state_dir=state_dir,
            run_id=args.run_id,
            experiment_id=args.experiment_id,
            config_sha256=args.config_sha256,
            started_at=args.started_at,
            allow_cancel=args.allow_cancel,
        )
        if (
            args.launch_ready_fd is not None
            and args.launch_ack_fd is not None
            and args.launch_lease_fd is not None
        ):
            try:
                _complete_launch_handshake(
                    args.launch_ready_fd,
                    args.launch_ack_fd,
                    args.launch_lease_fd,
                )
            finally:
                RunStore(state_dir).remove_launch_lease(args.run_id)
        os.chdir(project_cwd)
        try:
            # Resolve relative config paths against the recorded launch directory.
            config = load_experiment_snapshot(
                config_path,
                args.config_sha256,
                source=f"run snapshot {args.run_id}",
                config_dir=Path(handle.config_path).parent,
            )
        except (OSError, ValueError) as exc:
            raise RuntimeError(str(exc)) from exc

        def capture_terminal(report: TerminalReport) -> None:
            """Capture terminal cleanup facts and unpublished results under the experiment lock.

            :param TerminalReport report: Engine outcome and cleanup evidence.
            """
            nonlocal result_snapshot, result_snapshot_error, terminal_report
            with absorb_shutdown_signals() as absorbed:
                terminal_report = report
                status["cleanup_confirmed"] = report.cleanup_confirmed
                status["recovered_attempt_ids"] = sorted(report.recovered_attempt_ids)
                status["recovered_attempt_generations"] = dict(
                    sorted(report.recovered_attempt_generations.items())
                )
                status["uncertain_attempt_ids"] = sorted(report.uncertain_attempt_ids)
                if report.primary_error is not None:
                    status["failure"] = terminal_failure_payload(
                        report.primary_error,
                        run_id=args.run_id,
                        stage=report.failure_stage,
                        cleanup_confirmed=report.cleanup_confirmed,
                        cleanup_error=report.cleanup_error,
                    )
                if publication_hook.snapshot is not None:
                    result_snapshot = dict(publication_hook.snapshot)
                else:
                    try:
                        # A replay that wrote no generation represents the one it matched;
                        # a failure before the claim represents none.
                        result_snapshot = capture_result_snapshot(
                            config,
                            generation_id=report.replayed_generation_id or report.generation_id,
                            trial_generation_id=report.generation_id,
                            generation_claimed=report.failure_stage != "preflight",
                            engine_winners=report.winners,
                        )
                    except Exception as exc:  # preserve engine terminal cause
                        result_snapshot_error = type(exc).__name__
                        log.exception(
                            "failed to capture terminal result snapshot under the experiment lock"
                        )
            if absorbed.signum is not None:
                log.warning(
                    "shutdown signal %s arrived during result snapshot capture; it is held "
                    "until terminal status is durable",
                    signal_name(absorbed.signum),
                )

        run_experiment(
            config,
            from_phase=args.from_phase,
            dry_run=False,
            terminal_callback=capture_terminal,
            generation_id=args.run_id,
            publication_hook=publication_hook,
            config_file=Path(handle.config_path),
        )
    except PhaseSweepShutdown as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        cleanup_confirmed = (
            terminal_report.cleanup_confirmed
            if terminal_report is not None
            else exc.report.cleanup_confirmed
        )
        status["cleanup_confirmed"] = cleanup_confirmed
        if terminal_report is None or terminal_report.primary_error is not None:
            status["returncode"] = code
            status["error_class"] = "cancelled"
            primary, failure_stage, cleanup_error = _terminal_error(terminal_report, exc)
            status["failure"] = terminal_failure_payload(
                primary,
                run_id=args.run_id,
                stage=failure_stage,
                cleanup_confirmed=cleanup_confirmed,
                cleanup_error=cleanup_error,
            )
        raise
    except BaseException as exc:  # record every terminal cause, then re-raise
        status["returncode"] = 1
        primary, failure_stage, cleanup_error = _terminal_error(terminal_report, exc)
        cleanup_uncertain = isinstance(exc, ProcessCleanupUncertainError)
        status["error_class"] = type(exc if cleanup_uncertain else primary).__name__
        cleanup_confirmed = (
            terminal_report.cleanup_confirmed
            if terminal_report is not None
            else not cleanup_uncertain
        )
        status["cleanup_confirmed"] = cleanup_confirmed
        status["failure"] = terminal_failure_payload(
            primary,
            run_id=args.run_id,
            stage=failure_stage,
            cleanup_confirmed=False if cleanup_uncertain else cleanup_confirmed,
            cleanup_error=cleanup_error,
        )
        raise
    finally:
        try:
            if publication_hook.snapshot is not None and result_snapshot is None:
                result_snapshot = dict(publication_hook.snapshot)
            if publication_hook.state == "prepared" and status["returncode"] != 0:
                # Reported non-commit clears the marker; a hard exit leaves it for recovery.
                publication_hook.clear_uncommitted_marker()
            if result_snapshot is None and terminal_report is None and config is not None:
                try:
                    result_snapshot = capture_pre_generation_result_snapshot(config).model_dump(
                        mode="json"
                    )
                except Exception as exc:  # preserve the terminal engine failure
                    result_snapshot_error = type(exc).__name__
                else:
                    status["generation_unavailable_reason"] = "engine_generation_not_claimed"
            status_persisted = _write_status(
                status_path,
                status,
                result_snapshot=result_snapshot,
                result_snapshot_error=result_snapshot_error,
            )
        finally:
            if heartbeat is not None:
                heartbeat.stop()
    # Missing terminal evidence makes an otherwise successful run exit nonzero.
    return 0 if status_persisted else 1


if __name__ == "__main__":
    raise SystemExit(main())
