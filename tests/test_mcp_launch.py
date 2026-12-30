"""MCP server launch, preflight, and concurrency behavior. Logic that does not need a real detached runner."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
from click.testing import CliRunner

import phasesweep.mcp.tools as mcp_tools
from phasesweep.cli import cli as cli_main
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import FloatParam, IntParam, Repeats, Sampler
from phasesweep.engine.locking import _experiment_lock, sweep_marker
from phasesweep.engine.paths import _artifact_root_identity, _attempt_dir, _experiment_dir
from phasesweep.engine.run import run_experiment
from phasesweep.mcp.errors import (
    ExperimentBusyError,
    McpToolError,
    PermissionDeniedError,
    ResumeNotReadyError,
    RunnerExitedBeforeReceiptError,
    RunStateUnknownError,
    SweepsRunningError,
    recover_run_step,
)
from phasesweep.mcp.runner import RUNNER_SCRIPT_PATH
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.tool_names import TOOL_LAUNCH_RUN
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.files import open_private_text, try_lock_file
from phasesweep.runtime.reaper import read_proc_starttime
from tests.conftest import (
    requires_nonroot,
    write_constant_trainer,
    write_experiment_config,
)
from tests.mcp_helpers import (
    call_mcp_tool,
    drift_experiment,
    live_runs,
    make_mcp_app,
    make_run_handle,
    patch_popen_capture,
    side_effect_app,
    stage_dead_run,
    write_srv_catalog,
    write_srv_config,
)


def _fail_popen(*args: object, **kwargs: object) -> None:
    raise OSError("runner executable is unavailable")


def test_from_phase_needs_its_own_permission(tmp_path: Path) -> None:
    """A launch that skips a phase is refused when the catalog permits only whole launches."""
    allow = {"launch": True, "cancel": True, "from_phase": False}
    app, _registry, _store = make_mcp_app(
        write_srv_catalog(tmp_path, write_srv_config(tmp_path), allow=allow)
    )

    with pytest.raises(PermissionDeniedError, match="from_phase"):
        app.launch("srv", from_phase="p")


@pytest.mark.parametrize(
    "blocker", ["held_lock", pytest.param("unwritable_root", marks=requires_nonroot)]
)
def test_launch_refuses_before_spawn_what_the_runner_preflight_would_fail_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocker: str
) -> None:
    """A lock another process holds or an artifact root the runner cannot write refuses the launch, which would otherwise be reported ``running``, without a path."""
    _config, app, registry, store = side_effect_app(tmp_path)
    monkeypatch.setattr(mcp_tools.subprocess, "Popen", _fail_popen)
    with contextlib.ExitStack() as stack:
        if blocker == "held_lock":
            stack.enter_context(_experiment_lock(registry.get("srv").experiment))
            expected: type[McpToolError] = ExperimentBusyError
        else:
            root = Path(_artifact_root_identity(registry.get("srv").experiment))
            root.mkdir(parents=True, mode=0o500)
            stack.callback(root.chmod, 0o700)
            expected = McpToolError
        with pytest.raises(expected) as refusal:
            app.launch("srv")

    assert str(tmp_path) not in str(refusal.value)
    assert store.launch_inventory()[0] == []


@pytest.mark.parametrize("left", ["nothing", "trainer", "runner"])
def test_a_run_of_another_experiment_blocks_a_launch_only_while_its_processes_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: str
) -> None:
    """A dead run that awaits recovery refuses no other experiment, as a killed CLI sweep refuses none; one whose trainer still holds the marker does, naming the recovery, and so does a runner that has not taken its marker yet."""
    config, app, registry, store = side_effect_app(tmp_path)
    run_id = "other-dead"
    stage_dead_run(store, run_id, config, "other", cleanup_uncertain=True)
    other = registry.get("srv").experiment.model_copy(
        update={"experiment": "other", "workdir": str(tmp_path / "other")}
    )
    assert store.observe(live_runs(store)[0]).recovery_required
    if left == "nothing":
        patch_popen_capture(monkeypatch)
        assert app.launch("srv")["state"] == "running"
        return

    monkeypatch.setattr(mcp_tools.subprocess, "Popen", _fail_popen)
    with contextlib.ExitStack() as stack:
        if left == "trainer":
            stack.enter_context(sweep_marker(other, generation_id=run_id))
        else:
            lease = try_lock_file(store.launch_lease_path(run_id))
            assert lease is not None
            stack.enter_context(lease)
        with pytest.raises(SweepsRunningError) as refusal:
            app.launch("srv")

    assert repr(run_id) in str(refusal.value)
    assert (recover_run_step(run_id) in str(refusal.value)) is (left == "trainer")


def test_launch_result_warns_that_a_sandboxed_run_ends_with_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A served launch from outside the host's initial PID namespace carries the warning in its result."""
    _config, app, _registry, _store = side_effect_app(tmp_path)
    monkeypatch.setattr(mcp_tools, "in_initial_pid_namespace", lambda: False)
    patch_popen_capture(monkeypatch)

    result = call_mcp_tool(app, TOOL_LAUNCH_RUN, {"experiment_id": "srv"})

    assert not result.isError
    assert result.structuredContent is not None
    assert "sandbox" in result.structuredContent["warning"]


@pytest.mark.integration
def test_resume_gate_refuses_a_skipped_winner_whose_directory_lost_a_record(tmp_path: Path) -> None:
    """A phase appended after a record went missing from the winning attempt cannot start from that winner."""
    trainer = write_constant_trainer(tmp_path)
    p = Phase(
        name="p",
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
        search_space={"lr": IntParam(type="int", low=1, high=2)},
    )
    q = Phase(
        name="q",
        inherits=["p"],
        n_trials=1,
        sampler=Sampler(type="random", seed=1),
        search_space={"wd": FloatParam(type="float", low=0.0, high=0.1)},
    )
    published = drift_experiment(tmp_path, trainer, phases=[p, q])
    winner = run_experiment(published)["q"]
    r = Phase(
        name="r",
        inherits=["q"],
        n_trials=1,
        sampler=Sampler(type="random", seed=2),
        search_space={"bs": IntParam(type="int", low=1, high=2)},
    )
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, drift_experiment(tmp_path, trainer, phases=[p, q, r]))
    assert winner.attempt_id is not None and winner.trial_dir is not None
    trial_dir = _experiment_dir(published) / winner.trial_dir
    (_attempt_dir(trial_dir.parent, winner.attempt_id) / "command.txt").unlink()
    _, app, _registry, store = side_effect_app(tmp_path, config=config)

    with pytest.raises(ResumeNotReadyError, match="phase 'q'"):
        app.launch("srv", from_phase="r")

    assert store.launch_inventory()[0] == []


@pytest.mark.integration
@pytest.mark.parametrize("problem", ["unpublished", "reducer", "training"])
def test_resume_refusal_names_the_phase_to_start_at_unless_the_training_changed(
    tmp_path: Path, problem: str
) -> None:
    """A skipped phase with no winner, or one selected under another reducer, is refused with the ``from_phase`` that repairs it; after a training change no ``from_phase`` does."""
    trainer = write_constant_trainer(tmp_path)

    def experiment(reduce: Literal["mean", "median"], wd: float) -> Experiment:
        p = Phase(
            name="p",
            n_trials=2,
            sampler=Sampler(type="grid"),
            repeats=Repeats(key="seed", values=[1, 2], reduce=reduce),
            fixed_overrides={"wd": wd},
        )
        q = Phase(
            name="q",
            inherits=["p"],
            n_trials=1,
            sampler=Sampler(type="grid"),
            fixed_overrides={"lr": 0.1},
        )
        return drift_experiment(tmp_path, trainer, phases=[p, q])

    if problem != "unpublished":
        run_experiment(experiment("mean", 0.1))
    changed = experiment("median", 0.1) if problem == "reducer" else experiment("mean", 0.2)
    config = write_experiment_config(tmp_path / "srv.yaml", changed)
    _, app, _registry, store = side_effect_app(tmp_path, config=config)

    with pytest.raises(ResumeNotReadyError) as gate:
        app.launch("srv", from_phase="q")

    assert ("from_phase='p'" in str(gate.value)) is (problem != "training")
    assert store.launch_inventory()[0] == []


def test_launch_names_an_unreadable_run_record_and_passes_once_it_is_moved_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run record that cannot be read blocks launches and fails ``mcp check``, both naming it, until the operator moves it away."""
    _config, app, _registry, store = side_effect_app(tmp_path)
    captured = patch_popen_capture(monkeypatch)
    broken = tmp_path / "state" / "runs" / "srv-broken.json"
    with open_private_text(broken, "x") as output:
        output.write("{not valid json")

    with pytest.raises(RunStateUnknownError, match="`srv-broken`") as refused:
        app.launch("srv")
    assert "cmd" not in captured
    check_args = ["mcp", "check", "--catalog", str(tmp_path / "srv.catalog.yaml")]
    check = CliRunner().invoke(cli_main, check_args)
    assert check.exit_code == 2, check.output
    assert str(refused.value) in check.output
    for lookup in (app.status, app.cancel):
        with pytest.raises(McpToolError, match="unreadable or orphaned"):
            lookup("srv-broken")

    broken.rename(tmp_path / broken.name)

    result = app.launch("srv")
    assert [handle.run_id for handle in store.launch_inventory()[0]] == [result["run_id"]]


@pytest.mark.integration
def test_a_launch_interrupted_before_its_runner_is_identified_stops_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C between the spawn and the runner's recorded identity stops the runner and records its cleanup."""
    _config, app, _registry, store = side_effect_app(tmp_path)
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []
    reads: list[int] = []

    def sleeping_runner(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        spawned.append(proc)
        return proc

    def interrupted_starttime(pid: int) -> int | None:
        reads.append(pid)
        if len(reads) == 1:
            raise KeyboardInterrupt
        return read_proc_starttime(pid)

    monkeypatch.setattr(mcp_tools.subprocess, "Popen", sleeping_runner)
    monkeypatch.setattr(mcp_tools, "read_proc_starttime", interrupted_starttime)
    try:
        with pytest.raises(KeyboardInterrupt):
            app.launch("srv")

        (proc,) = spawned
        proc.wait(timeout=5)
        (pending,) = store.launch_inventory()[0]
        terminal = store.recorded_terminal_status(pending)
        assert terminal is not None
        assert terminal["cleanup_confirmed"] is True
        assert not store.observe(pending).recovery_required
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


def test_restarted_server_reaps_abandoned_transaction_before_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a server died during a launch, the next launch removes its preparation and keeps its log."""
    config, _first, registry, store = side_effect_app(tmp_path)
    reg = registry.get("srv")
    abandoned_id = "srv-abandoned-preparation"
    pending = make_run_handle(
        run_id=abandoned_id,
        experiment_id=reg.id,
        config_sha256=reg.config_sha256,
        launch_state="launching",
    )
    preparation = store.prepare_launch(pending, config.read_bytes())
    abandoned_log = store.log_path(abandoned_id)
    log_bytes = b"runner import failed before the launch receipt\n"
    abandoned_log.write_bytes(log_bytes)
    preparation.close()  # Simulate both server and child disappearing before a receipt.

    restarted_store = RunStore(registry.state_dir)
    patch_popen_capture(monkeypatch)
    result = PhaseSweepMCP(registry, restarted_store).launch("srv")

    handles, unreadable = restarted_store.launch_inventory()
    assert [handle.run_id for handle in handles] == [result["run_id"]]
    assert unreadable == set()
    assert not abandoned_log.exists()
    assert abandoned_log.with_suffix(".log.recovered").read_bytes() == log_bytes


def test_launch_hardens_runner_interpreter_flags_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner keeps the server's user-site setting and ignores the trainer's import path."""
    # Only the module that builds the command sees the server's flags; sys itself stays real.
    server_sys = SimpleNamespace(executable=sys.executable, flags=SimpleNamespace(no_user_site=1))
    monkeypatch.setattr(mcp_tools, "sys", server_sys)
    dropped = ("PYTHONHOME", "PYTHONSTARTUP", "PYTHONEXECUTABLE")
    for name in dropped:
        monkeypatch.setenv(name, str(tmp_path / "project"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "packages"))
    monkeypatch.setenv("PHASESWEEP_KEEP_ME", "kept")
    _config, app, _registry, _store = side_effect_app(tmp_path)
    captured = patch_popen_capture(monkeypatch)

    app.launch("srv")

    # The flags must precede the script, or the interpreter passes them to the script.
    assert captured["cmd"][:5] == [sys.executable, "-s", "-E", "-P", str(RUNNER_SCRIPT_PATH)]
    assert not set(dropped) & set(captured["env"])
    assert captured["env"]["PYTHONPATH"] == str(tmp_path / "packages")
    assert captured["env"]["PHASESWEEP_KEEP_ME"] == "kept"


def test_runner_that_exits_before_its_receipt_names_its_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A runner that dies at startup, as one that cannot import PhaseSweep does, fails the launch with its exit code and the log to read."""
    _config, app, _registry, store = side_effect_app(tmp_path)
    real_popen = subprocess.Popen
    run_ids: list[str] = []

    def exiting_runner(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        run_ids.append(cmd[cmd.index("--run-id") + 1])
        return real_popen([sys.executable, "-c", "raise SystemExit(3)"], **kwargs)

    monkeypatch.setattr("phasesweep.mcp.tools.subprocess.Popen", exiting_runner)

    with pytest.raises(RunnerExitedBeforeReceiptError, match="exited with code 3") as caught:
        app.launch("srv")

    (run_id,) = run_ids
    assert f"logs/{run_id}.log" in str(caught.value)
    assert str(tmp_path) not in str(caught.value)
    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["returncode"] == 1
    assert terminal["cleanup_confirmed"] is True
