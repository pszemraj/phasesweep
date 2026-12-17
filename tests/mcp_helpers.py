"""Shared MCP test setup helpers."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import os
import subprocess
import sys
import threading
import time
import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import IO, Required, TypedDict, Unpack

import optuna
import pytest
import yaml

import phasesweep.engine.ledger as engine_ledger
from phasesweep.config.io import load_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.engine.paths import (
    _artifact_root_identity,
    _generation_dir,
    _generation_summary_path,
)
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.mcp import runner as mcp_runner
from phasesweep.mcp.registry import Registry, VisibleParamsPolicy
from phasesweep.mcp.runs import (
    LAUNCH_ACK_BYTE,
    RunHandle,
    RunLaunchState,
    RunStore,
    write_status_file,
)
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.files import open_lock_file, try_flock
from phasesweep.runtime.reaper import read_boot_id, read_pid_namespace, read_proc_starttime
from phasesweep.runtime.time import utc_now_iso
from tests.conftest import (
    REPO,
    make_experiment,
    mark_current_format,
    reaped_pid,
    restored_signal_ownership,
)
from tests.experiments import experiment_yaml, json_metric, phase_payload

if typing.TYPE_CHECKING:
    from mcp.types import CallToolResult

# Persistent storage rejects an unseeded stochastic sampler.
SEEDED_RANDOM = Sampler(type="random", seed=0)


def fail_prepared_snapshot_reads(monkeypatch: pytest.MonkeyPatch, generation_id: str) -> list[None]:
    """Fail journal reads during result capture once the generation summary exists.

    :param pytest.MonkeyPatch monkeypatch: Patch scope for the capture failure.
    :param str generation_id: Generation whose prepared result cannot read storage.
    :return list[None]: One entry for each capture that encountered the failure.
    """
    original_capture = engine_ledger.read_every_phase_study
    capture_reads: list[None] = []

    def transient_capture_failure(
        ledger: engine_ledger.ValidatedLedger,
        phase_names: Iterable[str],
        *,
        failures: dict[str, Exception] | None = None,
    ) -> dict[str, list[optuna.Study]]:
        if _generation_summary_path(ledger.experiment, generation_id).is_file():
            capture_reads.append(None)

            def locked_read(*_args: object, **_kwargs: object) -> None:
                raise StudyStorageUnavailableError("journal storage is locked")

            with monkeypatch.context() as capture_patch:
                capture_patch.setattr(engine_ledger, "_journal_snapshot", locked_read)
                return original_capture(ledger, phase_names, failures=failures)

        return original_capture(ledger, phase_names, failures=failures)

    monkeypatch.setattr("phasesweep.engine.read.read_every_phase_study", transient_capture_failure)
    return capture_reads


def write_mcp_catalog(
    tmp_path: Path,
    entries: Mapping[str, Path],
    *,
    allow: Mapping[str, bool] | None = None,
    cwd: Mapping[str, Path] | None = None,
    visible_params: Mapping[str, object] | None = None,
    filename: str = "catalog.yaml",
) -> Path:
    lines = [f"state_dir: {tmp_path}/state", "experiments:"]
    for entry_id, config in entries.items():
        lines += [f"  - id: {entry_id}", f"    config: {config}"]
        if cwd is not None and entry_id in cwd:
            lines.append(f"    cwd: {cwd[entry_id]}")
        if visible_params is not None and entry_id in visible_params:
            value = visible_params[entry_id]
            if isinstance(value, list) and value:
                lines.append("    visible_params:")
                lines.extend(f"      - {item}" for item in value)
            else:
                lines.append(f"    visible_params: {value}")
        if allow is not None:
            lines.append("    allow:")
            lines.extend(f"      {key}: {str(value).lower()}" for key, value in allow.items())
    catalog = tmp_path / filename
    catalog.write_text("\n".join(lines) + "\n")
    return catalog


def write_mcp_config_catalog(
    tmp_path: Path,
    configs: Mapping[str, str],
    *,
    allow: Mapping[str, bool] | None = None,
    filename: str = "catalog.yaml",
) -> Path:
    entries = {}
    for entry_id, body in configs.items():
        config = tmp_path / f"{entry_id}.yaml"
        config.write_text(body)
        entries[entry_id] = config
    return write_mcp_catalog(
        tmp_path,
        entries,
        allow=allow,
        filename=filename,
    )


def _mcp_phase() -> dict[str, object]:
    """Build the learning-rate phase shared by MCP experiment fixtures."""
    return phase_payload(
        search_space={"lr": {"type": "float", "low": 1.0e-5, "high": 1.0e-2, "log": True}}
    )


def mcp_experiment_config_text(
    tmp_path: Path,
    *,
    name: str = "srv",
    phases: str | None = None,
    with_storage: bool = True,
) -> str:
    fields: dict[str, object] = {
        "experiment": name,
        "workdir": str(tmp_path / "runs" / name),
        "trial_command": "python train.py --out {trial_dir}/r.json {overrides}",
        "metric": {"name": "loss", "goal": "minimize", **json_metric("loss", path="r.json")},
        "phases": [_mcp_phase()] if phases is None else yaml.safe_load(phases),
    }
    if with_storage:
        fields["storage"] = f"journal:///{tmp_path}/{name}.journal"
    return experiment_yaml(**fields)


def slow_mcp_config_text(
    tmp_path: Path,
    *,
    trainer: Path,
    name: str = "slow",
    sleep: float = 30.0,
) -> str:
    return experiment_yaml(
        experiment=name,
        storage=f"journal:///{tmp_path}/{name}.journal",
        workdir=str(tmp_path / "runs" / name),
        trial_command=f"{sys.executable} {trainer} --sleep {sleep} {{overrides}}",
        metric={
            "name": "eval_loss",
            "goal": "minimize",
            **json_metric("eval_loss", path="result.json", split="validation", policy="synthetic"),
        },
        phases=[_mcp_phase()],
    )


def write_slow_mcp_config(tmp_path: Path, *, sleep: float = 30.0) -> Path:
    """Write the slow ``cancel_me`` experiment, driven by the bundled fake trainer.

    :param Path tmp_path: Directory receiving the config, journal, and workdir.
    :param float sleep: Seconds each trial sleeps.
    :return Path: The written ``exp.yaml``.
    """
    config = tmp_path / "exp.yaml"
    config.write_text(
        slow_mcp_config_text(
            tmp_path,
            trainer=REPO / "src" / "phasesweep" / "examples" / "fake_train.py",
            name="cancel_me",
            sleep=sleep,
        )
    )
    return config


def make_mcp_app(catalog: Path) -> tuple[PhaseSweepMCP, Registry, RunStore]:
    registry = Registry.load(catalog)
    store = RunStore(registry.state_dir)
    return PhaseSweepMCP(registry, store), registry, store


def call_mcp_tool(
    app: PhaseSweepMCP, tool_name: str, arguments: dict[str, object]
) -> CallToolResult:
    """Dispatch raw arguments through the FastMCP request handler.

    :param PhaseSweepMCP app: Server whose tools the handler exposes.
    :param str tool_name: Registered tool to call.
    :param dict[str, object] arguments: Raw tool arguments, sent unvalidated.
    :return CallToolResult: Client-visible error, content and structured result.
    """
    from mcp import types

    from phasesweep.mcp.server import build_server

    handler = build_server(app)._mcp_server.request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(
        params=types.CallToolRequestParams(name=tool_name, arguments=arguments)
    )
    result = asyncio.run(handler(request)).root
    if not isinstance(result, types.CallToolResult):
        raise TypeError(f"A tool call answered with {type(result).__name__}, not CallToolResult.")
    return result


def _wait_for_mcp_run(
    app: PhaseSweepMCP, run_id: str, *, timeout: float, until_running_trial: bool
) -> str:
    """Poll ``status`` every 0.2 s until the run is terminal, or, if asked, until a trial runs.

    :param PhaseSweepMCP app: Server the run belongs to.
    :param str run_id: Run to watch.
    :param float timeout: Seconds to poll before giving up.
    :param bool until_running_trial: Also stop once the first phase has a running trial.
    :return str: The terminal state, ``"running"`` for a running trial, or ``"timeout"``.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = app.status(run_id=run_id)
        if status["run"]["state"] in {"succeeded", "failed", "cancelled"}:
            return status["run"]["state"]
        if until_running_trial and status["phases"][0]["trials"]["RUNNING"] >= 1:
            return "running"
        time.sleep(0.2)
    return "timeout"


def wait_for_mcp_running_trial(app: PhaseSweepMCP, run_id: str, *, timeout: float) -> str:
    """Wait until the run's first phase has a running trial, or the run ends.

    :param PhaseSweepMCP app: Server the run belongs to.
    :param str run_id: Run to watch.
    :param float timeout: Seconds to poll before giving up.
    :return str: ``"running"``, the terminal state, or ``"timeout"``.
    """
    return _wait_for_mcp_run(app, run_id, timeout=timeout, until_running_trial=True)


def wait_for_mcp_terminal(app: PhaseSweepMCP, run_id: str, *, timeout: float) -> str:
    """Wait on the run's observable state until it ends, so a following ``await_run`` reads a terminal run at once instead of sleeping out its recheck interval.

    :param PhaseSweepMCP app: Server the run belongs to.
    :param str run_id: Run to watch.
    :param float timeout: Seconds to poll before giving up.
    :return str: The terminal state, or ``"timeout"``.
    """
    return _wait_for_mcp_run(app, run_id, timeout=timeout, until_running_trial=False)


def cancel_mcp_run_quietly(app: PhaseSweepMCP, run_id: str) -> None:
    with contextlib.suppress(Exception):
        app.cancel(run_id)


def assert_no_sensitive(payload: object, sensitive: Iterable[str]) -> None:
    """Raise ``AssertionError`` if any string leaf contains a sensitive value."""
    needles = [s for s in sensitive if s]

    def walk(node: object) -> None:
        if isinstance(node, str):
            for needle in needles:
                assert needle not in node, f"sensitive value leaked into payload: {needle!r}"
        elif isinstance(node, dict):
            for key, value in node.items():
                walk(key)
                walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(payload)


def make_run_handle(
    *,
    run_id: str,
    experiment_id: str = "exp",
    config_sha256: str = "0" * 64,
    config_path: str | None = None,
    pid: int | None = None,
    starttime: int | None = None,
    launch_state: RunLaunchState = "spawned",
    allow_cancel: bool = False,
    visible_params_at_launch: VisibleParamsPolicy = "none",
    boot_id: str | None = None,
    pid_namespace: str | None = None,
    started_at: str | None = None,
) -> RunHandle:
    """Build a run handle; by default a spawned one owned by pytest itself.

    :param str run_id: Run identifier.
    :param str experiment_id: Catalog experiment identifier.
    :param str config_sha256: Configuration digest the handle pins.
    :param str | None config_path: Cataloged file naming the artifact root, or None for
        an isolated handle with no backing config.
    :param int | None pid: Runner PID, or this process when ``None``.
    :param int | None starttime: Runner start time, or the one read from ``/proc`` when ``None``.
    :param RunLaunchState launch_state: ``launching`` records no process identity at all.
    :param bool allow_cancel: Whether the launch snapshot permits cancellation.
    :param VisibleParamsPolicy visible_params_at_launch: Parameter visibility frozen at launch.
    :param str | None boot_id: Boot id to record, or this host's current one when ``None``.
    :param str | None pid_namespace: PID namespace to record, or this process's own when ``None``.
    :param str | None started_at: Launch timestamp, or the current time when ``None``.
    :return RunHandle: The handle, not yet persisted.
    """
    if launch_state == "launching":
        process_id = None
        process_group_id = None
        process_starttime = None
    else:
        process_id = os.getpid() if pid is None else pid
        # Default fixtures need a genuinely live PID so RunStore state checks
        # see a running handle, so the default runner is pytest itself. The
        # unused PGID keeps code that reads ``handle.pgid`` off real groups, but
        # it is no protection from ``kill_stale_group``: a live PID with a
        # matching start time makes it signal the process group read for ``pid``, pytest's real
        # group. The autouse ``guard_runner_signals`` fixture in conftest is
        # what fails a test that reaches it. Explicit PID fixtures keep their
        # matching PGID for process-lifecycle tests.
        process_group_id = UNUSED_RUNNER_PGID if pid is None else process_id
        process_starttime = read_proc_starttime(process_id) if starttime is None else starttime
    return RunHandle(
        run_id=run_id,
        experiment_id=experiment_id,
        config_sha256=config_sha256,
        config_path=config_path or "/exp.yaml",
        artifact_root=(
            _artifact_root_identity(load_experiment(config_path)) if config_path else "/runs/exp"
        ),
        pid=process_id,
        pgid=process_group_id,
        pid_starttime=process_starttime,
        started_at=utc_now_iso() if started_at is None else started_at,
        launch_state=launch_state,
        allow_cancel=allow_cancel,
        visible_params_at_launch=visible_params_at_launch,
        boot_id=(read_boot_id() if boot_id is None else boot_id)
        if launch_state == "spawned"
        else None,
        pid_namespace=(read_pid_namespace() if pid_namespace is None else pid_namespace)
        if launch_state == "spawned"
        else None,
    )


#: Process group recorded for the default runner, which is pytest itself; no real group has it.
UNUSED_RUNNER_PGID = 2_000_000_000

#: Start time recorded for a runner that is gone; no live process has it.
DEAD_RUNNER_STARTTIME = 111


class StagedRunOptions(TypedDict, total=False):
    """Arguments of :func:`make_run_handle` that identify a run, other than its configuration digest and directory."""

    run_id: Required[str]
    experiment_id: str
    launch_state: RunLaunchState
    allow_cancel: bool
    visible_params_at_launch: VisibleParamsPolicy
    boot_id: str | None
    pid_namespace: str | None
    started_at: str | None


class DeadRunOptions(StagedRunOptions, total=False):
    """Arguments of :func:`make_run_handle` other than ``pid`` and ``starttime``."""

    config_sha256: str
    config_path: str


def make_dead_run_handle(**kwargs: Unpack[DeadRunOptions]) -> RunHandle:
    """Build a spawned handle whose runner has already exited.

    :param kwargs: Arguments for :func:`make_run_handle` other than ``pid`` and ``starttime``.
    :return RunHandle: Handle naming a reaped PID and :data:`DEAD_RUNNER_STARTTIME`.
    """
    return make_run_handle(pid=reaped_pid(), starttime=DEAD_RUNNER_STARTTIME, **kwargs)


def earlier_boot_id() -> str:
    """Return a boot id that cannot be this host's current one, skipping when none is readable.

    :return str: Boot id differing from ``read_boot_id()``.
    """
    current = read_boot_id()
    if current is None:
        pytest.skip("boot id unavailable on this platform")
    other = "00000000-0000-0000-0000-000000000000"
    return other if other != current else "11111111-1111-1111-1111-111111111111"


def live_runs(store: RunStore) -> list[RunHandle]:
    """Every currently-running handle across all experiments.

    Each handle's state is read without changing its durable records.

    :param RunStore store: Store whose handles are scanned.
    :return list[RunHandle]: All handles whose derived state is currently ``running``.
    """
    return [
        handle for handle in store.launch_inventory()[0] if store.observe(handle).state == "running"
    ]


def claim_runner_handle(
    store: RunStore,
    *,
    run_id: str,
    config_sha256: str,
    config_path: Path,
    started_at: str,
    experiment_id: str = "srv",
    visible_params_at_launch: VisibleParamsPolicy = "none",
) -> None:
    """Create the launch reservation a real MCP server owns before spawning.

    ``config_path`` is the cataloged config file, whose directory the runner
    resolves the snapshot's relative paths against.
    """
    store.create(
        make_run_handle(
            run_id=run_id,
            experiment_id=experiment_id,
            config_sha256=config_sha256,
            config_path=str(config_path),
            started_at=started_at,
            launch_state="launching",
            visible_params_at_launch=visible_params_at_launch,
        )
    )


def runner_main(argv: list[str], *, cwd: Path | None = None) -> int:
    """Invoke the detached runner in-process without stealing pytest's process state.

    The real runner is a process entry point and therefore owns shutdown
    signals for its lifetime. Tests call it in pytest's process, where that
    ownership must end with this helper just like the temporary cwd does.

    :param list[str] argv: Detached runner arguments.
    :param Path | None cwd: Runner working directory, or the current directory.
    :return int: Runner process exit code.
    """
    original = Path.cwd()
    # Launch descriptors given in ``argv`` come later, so they override these.
    launch, (_ready, _ack, lease) = acknowledged_launch()
    with restored_signal_ownership():
        try:
            return mcp_runner.main([*launch, *argv, "--cwd", str(original if cwd is None else cwd)])
        finally:
            os.chdir(original)
            # A runner process holds its lease until it exits; this one returns instead.
            with contextlib.suppress(OSError):
                os.close(lease)


def acknowledged_launch() -> tuple[list[str], tuple[int, int, int]]:
    """Open the launch descriptors of a runner no server spawned.

    Readiness goes to ``/dev/null`` and the acknowledgement is already written, so the
    runner's launch handshake returns at once and closes both pipes; the runner keeps the
    lease, a ``/dev/null`` descriptor here, until it exits.

    :return tuple[list[str], tuple[int, int, int]]: The runner arguments naming the
        descriptors, and the descriptors for a spawn's ``pass_fds``.
    """
    ack_read, ack_write = os.pipe()
    os.write(ack_write, LAUNCH_ACK_BYTE)
    os.close(ack_write)
    fds = (os.open(os.devnull, os.O_WRONLY), ack_read, os.open(os.devnull, os.O_RDONLY))
    names = ("--launch-ready-fd", "--launch-ack-fd", "--launch-lease-fd")
    return [arg for name, fd in zip(names, fds, strict=True) for arg in (name, str(fd))], fds


def runner_argv(store: RunStore, run_id: str) -> list[str]:
    """Build the detached-runner arguments that name a claimed run, as the server passes them.

    :param RunStore store: Run store holding the claimed handle and its config snapshot.
    :param str run_id: Claimed run identifier.
    :return list[str]: Runner arguments without the interpreter, launch pipes or cwd.
    """
    return ["--run-id", run_id, "--state-dir", str(store.log_path(run_id).parent.parent)]


def run_claimed_runner(
    store: RunStore,
    run_id: str,
    config: Path,
    *,
    experiment_id: str = "srv",
    config_sha256: str | None = None,
    started_at: str | None = None,
    cwd: Path | None = None,
) -> int:
    """Claim a launch reservation for ``config`` and run the detached runner on it in-process.

    :param RunStore store: Run store receiving the reservation, config snapshot and terminal
        status.
    :param str run_id: Run identifier to claim.
    :param Path config: Configuration copied to the run's snapshot; its directory is the
        recorded config directory.
    :param str experiment_id: Catalog experiment identifier.
    :param str | None config_sha256: Digest the runner must see, or the digest of ``config`` when ``None``.
    :param str | None started_at: Claimed launch timestamp, or the current time when ``None``.
    :param Path | None cwd: Runner working directory, or the current directory.
    :return int: Runner process exit code.
    """
    if config_sha256 is None:
        config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()
    if started_at is None:
        started_at = utc_now_iso()
    claim_runner_handle(
        store,
        run_id=run_id,
        config_sha256=config_sha256,
        config_path=config.resolve(),
        started_at=started_at,
        experiment_id=experiment_id,
    )
    store.config_snapshot_path(run_id).write_bytes(config.read_bytes())
    return runner_main(runner_argv(store, run_id), cwd=cwd)


def write_run_status(store: RunStore, run_id: str, **payload: object) -> None:
    full_payload = {"run_id": run_id, "cleanup_confirmed": True, **payload}
    write_status_file(store.status_path(run_id), full_payload)


def hold_runner_lease(store: RunStore, run_id: str) -> IO[str]:
    """Create a run's lease and hold it as its live runner does, until the handle is closed.

    :param RunStore store: Store owning the run.
    :param str run_id: Run whose lease is held.
    :return IO[str]: The open lease; closing it is the runner's exit.
    """
    lease = open_lock_file(store.launch_lease_path(run_id))
    assert try_flock(lease)
    return lease


def _stage_run(
    store: RunStore,
    config: Path,
    new_handle: Callable[..., RunHandle],
    **handle_kwargs: Unpack[StagedRunOptions],
) -> RunHandle:
    """Persist a run handle pinned to ``config`` together with ``config`` as its launch snapshot.

    :param RunStore store: Store receiving the handle and the snapshot.
    :param Path config: Configuration whose bytes become the snapshot and the pinned
        digest, and whose directory the handle records as its config directory.
    :param Callable new_handle: Builder such as :func:`make_run_handle` for the handle.
    :param handle_kwargs: Remaining arguments for ``new_handle``.
    :return RunHandle: The persisted handle.
    """
    snapshot = config.read_bytes()
    handle = new_handle(
        config_sha256=hashlib.sha256(snapshot).hexdigest(),
        config_path=str(config.resolve()),
        **handle_kwargs,
    )
    store.create(handle)
    store.config_snapshot_path(handle.run_id).write_bytes(snapshot)
    return handle


def stage_dead_run(
    store: RunStore,
    run_id: str,
    config: Path,
    experiment_id: str,
    *,
    cleanup_uncertain: bool,
    allow_cancel: bool = False,
    pid_namespace: str | None = None,
    boot_id: str | None = None,
    claimed: bool = False,
) -> RunHandle:
    """Persist a spawned run of ``config`` whose runner has exited, as recover-run finds it.

    ``claimed`` binds the tree and creates the run's generation directory, as a runner that
    died after its claim leaves them, for recovery that opens the tree where the run launched.
    ``pid_namespace`` records another PID namespace, or this process's own when ``None``;
    ``boot_id`` records another host boot, or the current one when ``None``.
    """
    handle = _stage_run(
        store,
        config,
        make_dead_run_handle,
        run_id=run_id,
        experiment_id=experiment_id,
        allow_cancel=allow_cancel,
        pid_namespace=pid_namespace,
        boot_id=boot_id,
    )
    if claimed:
        claim_run_generation(handle)
    if cleanup_uncertain:
        store.mark_cleanup_uncertain(handle)
    return handle


def claim_run_generation(handle: RunHandle) -> None:
    """Bind the run's tree and create its generation directory, as the runner's claim does.

    :param RunHandle handle: The run whose generation is claimed.
    """
    experiment = load_experiment(Path(handle.config_path))
    assert isinstance(experiment, Experiment)
    mark_current_format(experiment)
    _generation_dir(Path(handle.artifact_root), handle.run_id).mkdir(parents=True, exist_ok=True)


def stage_live_run(
    store: RunStore,
    run_id: str,
    config: Path,
    experiment_id: str,
    *,
    visible_params_at_launch: VisibleParamsPolicy = "none",
) -> RunHandle:
    """Persist a spawned run of ``config`` whose runner is this live process, as a server finds it mid-run."""
    return _stage_run(
        store,
        config,
        make_run_handle,
        run_id=run_id,
        experiment_id=experiment_id,
        visible_params_at_launch=visible_params_at_launch,
    )


def write_unsafe_cleanup_status(store: RunStore, run_id: str, **extra: object) -> None:
    """Record the terminal status of a run whose process-group cleanup was never confirmed."""
    write_run_status(
        store,
        run_id,
        returncode=1,
        error_class="UnsafeProcessCleanupError",
        cleanup_confirmed=False,
        **extra,
    )


class PopenCapture(TypedDict, total=False):
    """The runner spawn ``patch_popen_capture`` records: argv, working directory and environment."""

    cmd: list[str]
    cwd: str
    env: dict[str, str]


def patch_popen_capture(monkeypatch: pytest.MonkeyPatch) -> PopenCapture:
    # The MCP SDK subscripts subprocess.Popen in annotations it evaluates at import, so a later
    # call_mcp_tool must not be its first import while Popen is patched.
    with contextlib.suppress(ImportError):
        importlib.import_module("mcp")
    captured: PopenCapture = {}

    class DummyProc:
        pid = os.getppid()

    def fake_popen(cmd: list[str], **kwargs: object) -> DummyProc:
        stdout = kwargs.get("stdout")
        assert kwargs.get("stdin") is subprocess.DEVNULL
        assert kwargs.get("stderr") is subprocess.STDOUT
        assert kwargs.get("start_new_session") is True
        assert stdout is not None and not getattr(stdout, "closed", True)
        ready_fd = int(cmd[cmd.index("--launch-ready-fd") + 1])
        ack_fd = int(cmd[cmd.index("--launch-ack-fd") + 1])
        lease_fd = int(cmd[cmd.index("--launch-lease-fd") + 1])
        inherited = kwargs.get("pass_fds")
        assert isinstance(inherited, tuple)
        assert ready_fd in inherited
        assert ack_fd in inherited
        assert lease_fd in inherited
        ack_reader = os.dup(ack_fd)
        pending_store = RunStore(Path(cmd[cmd.index("--state-dir") + 1]))
        run_id = cmd[cmd.index("--run-id") + 1]
        pending = pending_store.get(run_id)
        assert pending is not None
        pending_store.update(
            replace(
                pending,
                pid=DummyProc.pid,
                pgid=DummyProc.pid,
                pid_starttime=read_proc_starttime(DummyProc.pid),
                launch_state="spawned",
                boot_id=read_boot_id(),
                pid_namespace=read_pid_namespace(),
            )
        )
        os.write(ready_fd, b"R")

        def consume_ack() -> None:
            try:
                os.read(ack_reader, 1)
            finally:
                os.close(ack_reader)

        threading.Thread(target=consume_ack, daemon=True).start()
        cwd = kwargs.get("cwd")
        env = kwargs.get("env")
        assert isinstance(cwd, str) and isinstance(env, dict)
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        return DummyProc()

    monkeypatch.setattr("phasesweep.mcp.tools.subprocess.Popen", fake_popen)
    return captured


def record_runner_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    *,
    confirmed: bool = True,
    module: str = "phasesweep.mcp.tools",
) -> list[tuple[int | None, int | None, int | None]]:
    """Replace ``kill_stale_group`` with a stub that records the identity it is asked to clean up.

    :param pytest.MonkeyPatch monkeypatch: Fixture that undoes the replacement at teardown.
    :param bool confirmed: Cleanup outcome the stub reports.
    :param str module: Dotted path of the module whose ``kill_stale_group`` is replaced.
    :return list[tuple[int | None, int | None, int | None]]: ``(pid, starttime, pgid)`` per call, in call order.
    """
    calls: list[tuple[int | None, int | None, int | None]] = []

    def fake_kill_stale_group(
        pid: int | None,
        saved_starttime: int | None,
        *,
        pgid: int | None = None,
        grace_seconds: float | None = None,
    ) -> bool:
        calls.append((pid, saved_starttime, pgid))
        return confirmed

    monkeypatch.setattr(f"{module}.kill_stale_group", fake_kill_stale_group)
    return calls


ALLOW_SIDE_EFFECTS = {"launch": True, "cancel": True, "from_phase": True}


def write_srv_config(tmp_path: Path, *, name: str = "srv", phases: str | None = None) -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(mcp_experiment_config_text(tmp_path, name=name, phases=phases))
    return path


def write_srv_catalog(
    tmp_path: Path,
    config: Path,
    allow: dict[str, bool] | None = None,
    *,
    visible_params: object | None = None,
) -> Path:
    return write_mcp_catalog(
        tmp_path,
        {"srv": config},
        allow=allow,
        visible_params=None if visible_params is None else {"srv": visible_params},
        filename="srv.catalog.yaml",
    )


def side_effect_app(
    tmp_path: Path, *, phases: str | None = None
) -> tuple[Path, PhaseSweepMCP, Registry, RunStore]:
    """Write the standard ``srv`` experiment and serve it with launch, cancel, and from-phase allowed.

    :param Path tmp_path: Directory receiving the config, catalog, and state.
    :param str | None phases: Phases block for the config, or the default one-phase search.
    :return tuple[Path, PhaseSweepMCP, Registry, RunStore]: Config path, server, registry, and run store.
    """
    config = write_srv_config(tmp_path, phases=phases)
    app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    return config, app, registry, store


def drift_experiment(
    tmp_path: Path,
    trainer: Path,
    *,
    name: str = "srv",
    metric_name: str = "x",
    goal: str = "minimize",
    extractor: object | None = None,
    phase_name: str = "p",
    phases: list[Phase] | None = None,
) -> Experiment:
    """Build the runnable experiment the tests publish and then edit: one phase unless ``phases``."""
    return make_experiment(
        experiment=name,
        storage=f"journal:///{tmp_path / 'drift.journal'}",
        workdir=str(tmp_path / "runs"),
        execution=ExecutionContext(cwd=str(tmp_path)),
        trainer=trainer,
        metric=Metric(
            name=metric_name,
            goal=goal,
            extractor=extractor
            or LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.eE+-]+)"),
        ),
        phases=phases
        or [
            Phase(
                name=phase_name,
                n_trials=1,
                sampler=Sampler(type="random", seed=0),
                search_space={"lr": IntParam(type="int", low=1, high=2)},
            )
        ],
    )
