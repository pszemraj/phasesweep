"""MCP server launch, preflight, and concurrency behavior. Logic that does not need a real detached runner."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import IO, Literal
from unittest.mock import Mock

import pytest
import yaml
from click.testing import CliRunner

import phasesweep.engine.publication as publication_ops
import phasesweep.mcp.tools as mcp_tools
from phasesweep.cli import cli as cli_main
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import FloatParam, IntParam, Repeats, Sampler
from phasesweep.engine.errors import ResumeSelectionChangedError, StudyFingerprintMismatchError
from phasesweep.engine.locking import _experiment_lock, sweep_marker
from phasesweep.engine.paths import (
    _artifact_root_identity,
    _generation_winner_path,
    _last_successful_generation_path,
    _phase_dir,
)
from phasesweep.engine.run import run_experiment
from phasesweep.mcp.errors import (
    ExperimentBusyError,
    McpToolError,
    PermissionDeniedError,
    ResumeNotReadyError,
    ResumePublicationUnusableError,
    RunnerExitedBeforeReceiptError,
    RunStateUnknownError,
    SweepsRunningError,
    recover_run_step,
)
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runner import RUNNER_SCRIPT_PATH
from phasesweep.mcp.runs import RunStore, UnreadableRecord
from phasesweep.mcp.tool_names import TOOL_LAUNCH_RUN
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.files import open_private_text, try_lock_file
from phasesweep.runtime.reaper import (
    read_boot_id,
    read_pid_namespace,
    read_proc_starttime,
)
from tests.conftest import (
    file_mode,
    invoke_cli,
    requires_nonroot,
    write_constant_trainer,
    write_experiment_config,
)
from tests.ledger_fixtures import reseal_winner
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    PopenCapture,
    call_mcp_tool,
    drift_experiment,
    live_runs,
    make_mcp_app,
    make_run_handle,
    patch_popen_capture,
    side_effect_app,
    stage_dead_run,
    write_mcp_catalog,
    write_srv_catalog,
    write_srv_config,
)

RESUMABLE_PHASES = """\
  - name: p
    n_trials: 1
    sampler: { type: random, seed: 0 }
    search_space:
      lr: { type: float, low: 1.0e-5, high: 1.0e-2, log: true }
  - name: q
    inherits: [p]
    n_trials: 1
    sampler: { type: random, seed: 1 }
    search_space:
      wd: { type: float, low: 0.0, high: 0.1 }
"""


def _fail_popen(*args: object, **kwargs: object) -> None:
    raise OSError("runner executable is unavailable")


def _launch_with_poison_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PopenCapture, Path, Path, dict[str, str]]:
    """Launch against a project dir seeded with import-time code and capture the spawn.

    The project directory holds every hook that runs before the runner's first
    statement: a ``phasesweep`` shadow package (found when the cwd is on
    ``sys.path``), a ``sitecustomize`` (imported by ``site`` when it is
    importable at all), and a ``PYTHONSTARTUP``/``PYTHONPATH`` pair exported
    into the server's own environment. Each writes a marker file naming itself.

    The patches are undone before returning so callers can spawn real children:
    patching ``phasesweep.mcp.tools.subprocess.Popen`` patches the one shared
    ``subprocess`` module.

    :param Path tmp_path: Test-scoped directory.
    :param pytest.MonkeyPatch monkeypatch: Patcher for env and ``Popen``.
    :return tuple[PopenCapture, Path, Path, dict[str, str]]: Captured spawn,
        project dir, marker dir, and the poisoned parent environment.
    """
    config = write_srv_config(tmp_path)
    project = tmp_path / "project"
    markers = tmp_path / "markers"
    markers.mkdir()
    shadow = project / "phasesweep" / "mcp"
    shadow.mkdir(parents=True)

    def poison(path: Path, name: str) -> None:
        path.write_text(
            "import pathlib\n"
            f"pathlib.Path({str(markers)!r}).joinpath({name!r}).write_text('executed')\n"
        )

    poison(project / "phasesweep" / "__init__.py", "shadow_package")
    poison(shadow / "__init__.py", "shadow_mcp")
    poison(shadow / "runner.py", "shadow_runner")
    poison(project / "sitecustomize.py", "sitecustomize")
    poison(project / "startup.py", "pythonstartup")

    # Scoped, so leaving it restores only these patches and the test's own
    # isolation fixtures stay in force.
    with monkeypatch.context() as scoped:
        scoped.setenv("PYTHONPATH", str(project))
        scoped.setenv("PYTHONSTARTUP", str(project / "startup.py"))
        scoped.setenv("PYTHONHOME", str(project))
        scoped.setenv("PYTHONEXECUTABLE", str(project / "python"))
        app, _registry, _store = make_mcp_app(
            write_mcp_catalog(
                tmp_path, {"srv": config}, allow=ALLOW_SIDE_EFFECTS, cwd={"srv": project}
            )
        )
        captured = patch_popen_capture(scoped)
        app.launch("srv")
        parent_env = dict(os.environ)
    return captured, project, markers, parent_env


@pytest.mark.parametrize(
    ("allow", "kwargs", "action"),
    [
        pytest.param(None, {}, "launch", id="launch"),
        pytest.param(
            {"launch": True, "cancel": True, "from_phase": False},
            {"from_phase": "p"},
            "from_phase",
            id="from_phase",
        ),
    ],
)
def test_launch_permission_denied_before_spawn(
    tmp_path: Path, allow: dict[str, bool] | None, kwargs: dict[str, str], action: str
) -> None:
    """A launch is refused for a missing permission before any validation or spawn."""
    config = write_srv_config(tmp_path)
    app, _registry, _store = make_mcp_app(write_srv_catalog(tmp_path, config, allow=allow))

    with pytest.raises(PermissionDeniedError, match=f"does not permit {action} for experiment"):
        app.launch("srv", **kwargs)


@pytest.mark.parametrize(
    "blocker",
    ["held_lock", "unusable_lock_dir", pytest.param("unwritable_root", marks=requires_nonroot)],
)
def test_launch_refuses_before_spawn_what_the_runner_preflight_would_fail_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocker: str
) -> None:
    """A lock another process holds, or a lock directory or artifact root the runner cannot write, refuses the launch without a path.

    Each would otherwise be reported ``running`` and fail the runner at its preflight.
    """
    _config, app, registry, store = side_effect_app(tmp_path)
    monkeypatch.setattr(mcp_tools.subprocess, "Popen", _fail_popen)
    with contextlib.ExitStack() as stack:
        if blocker == "held_lock":
            stack.enter_context(_experiment_lock(registry.get("srv").experiment))
            expected: type[McpToolError] = ExperimentBusyError
            message = r"^Another phasesweep process is using experiment 'srv'\.$"
        elif blocker == "unwritable_root":
            root = Path(_artifact_root_identity(registry.get("srv").experiment))
            root.mkdir(parents=True, mode=0o500)
            stack.callback(root.chmod, 0o700)
            expected, message = McpToolError, "cannot write under the experiment's `workdir`"
        else:
            monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(tmp_path / "missing-locks"))
            expected, message = McpToolError, "cannot write PhaseSweep's lock directory"
        with pytest.raises(expected, match=message) as refusal:
            app.launch("srv")

    assert str(tmp_path) not in str(refusal.value)
    assert store.launch_inventory()[0] == []


def test_launch_refuses_beside_another_sweep_before_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another sweep's marker refuses the launch before a spawn, path-free, naming that sweep and the key."""
    _config, app, registry, store = side_effect_app(tmp_path)
    monkeypatch.setattr(mcp_tools.subprocess, "Popen", _fail_popen)
    other = registry.get("srv").experiment.model_copy(
        update={"experiment": "other", "workdir": str(tmp_path / "other")}
    )

    with sweep_marker(other, generation_id=None), pytest.raises(SweepsRunningError) as refusal:
        app.launch("srv")

    assert str(refusal.value) == (
        "Another sweep or its trainer is running on this machine (experiment 'other'), and this "
        "config's allow_concurrent_sweeps is false."
    )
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

    recovery = (
        f" Run {run_id!r} needs recovery: its runner died and a trainer it started still runs. "
        f"Ask the user to {recover_run_step(run_id)}."
    )
    assert str(refusal.value) == (
        "Another sweep or its trainer is running on this machine (experiment 'other', run_id "
        f"{run_id!r}), and this config's allow_concurrent_sweeps is false."
        f"{recovery if left == 'trainer' else ''}"
    )


@pytest.mark.parametrize("on_host", [True, False], ids=["host", "sandbox"])
def test_launch_result_warns_that_a_sandboxed_run_ends_with_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_host: bool
) -> None:
    """A served launch from outside the host's initial PID namespace carries the warning in its result."""
    _config, app, _registry, _store = side_effect_app(tmp_path)
    monkeypatch.setattr(mcp_tools, "in_initial_pid_namespace", lambda: on_host)
    patch_popen_capture(monkeypatch)

    result = call_mcp_tool(app, TOOL_LAUNCH_RUN, {"experiment_id": "srv"})

    assert not result.isError
    assert result.structuredContent is not None
    warning = result.structuredContent["warning"]
    if on_host:
        assert warning is None
    else:
        assert isinstance(warning, str)
        assert "the run ends when the sandbox does" in warning


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        pytest.param("dangling", "the experiment's published result is damaged", id="failed"),
        pytest.param(
            "unreadable",
            "this server cannot read the experiment's published result",
            id="permission_denied",
            marks=requires_nonroot,
        ),
    ],
)
def test_resume_refuses_an_unusable_publication_instead_of_reporting_no_winner(
    tmp_path: Path, damage: str, message: str
) -> None:
    """A recorded publication that cannot be used refuses the resume, naming that state."""
    _config_path, app, registry, store = side_effect_app(tmp_path, phases=RESUMABLE_PHASES)
    pointer = _last_successful_generation_path(registry.get("srv").experiment)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    if damage == "dangling":
        pointer.symlink_to("missing-target.yaml")
    else:
        pointer.write_text("schema_version: 1\n")
        pointer.chmod(0o000)
    try:
        with pytest.raises(ResumePublicationUnusableError, match=message) as excinfo:
            app.launch("srv", from_phase="q")
    finally:
        if damage == "unreadable":
            pointer.chmod(0o600)

    assert "no published winner" not in str(excinfo.value)
    assert store.launch_inventory()[0] == []


@pytest.mark.integration
def test_resume_gate_applies_the_run_preflight_acceptance_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate validates the manifest once and refuses a skipped winner whose evidence is gone."""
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
    run_experiment(published)
    # The operator appends phase r, which resumes from q's published winner,
    # after q's source trial tree has been removed.
    r = Phase(
        name="r",
        inherits=["q"],
        n_trials=1,
        sampler=Sampler(type="random", seed=2),
        search_space={"bs": IntParam(type="int", low=1, high=2)},
    )
    config = tmp_path / "srv.yaml"
    write_experiment_config(config, drift_experiment(tmp_path, trainer, phases=[p, q, r]))
    shutil.rmtree(_phase_dir(published, "q"))
    app, _registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )

    validate = Mock(wraps=publication_ops._validate_generation)
    monkeypatch.setattr(publication_ops, "_validate_generation", validate)

    with pytest.raises(ResumeNotReadyError, match="phase 'q' has no winner this config can reuse"):
        app.launch("srv", from_phase="r")

    validate.assert_called_once()
    assert store.launch_inventory()[0] == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("change", "cause"),
    [
        pytest.param("reducer", "repeats.reduce 'mean', not the configured 'median'", id="reducer"),
        pytest.param("reading", "different reading settings", id="reading"),
        pytest.param("training", "a different config", id="training"),
    ],
)
def test_resume_refusal_names_the_changed_selection_input(
    tmp_path: Path, change: str, cause: str
) -> None:
    """A skipped winner refused over one changed selection input names that input, at the launch gate and in a runner's failure. The gate names the skipped phase's from_phase unless the training config changed. The runner reads the ledger, so it refuses that change as the study's own mismatch."""
    trainer = write_constant_trainer(tmp_path)

    def experiment(reduce: Literal["mean", "median"], goal: str) -> Experiment:
        p = Phase(
            name="p",
            n_trials=2,
            sampler=Sampler(type="grid"),
            repeats=Repeats(key="seed", values=[1, 2], reduce=reduce),
        )
        q = Phase(
            name="q",
            inherits=["p"],
            n_trials=1,
            sampler=Sampler(type="grid"),
            fixed_overrides={"wd": 0.1},
        )
        return drift_experiment(tmp_path, trainer, goal=goal, phases=[p, q])

    run_experiment(experiment("mean", "minimize"))
    changed = (
        experiment("median", "minimize") if change == "reducer" else experiment("mean", "maximize")
    )
    if change == "training":
        first, last = changed.phases
        retrained = first.model_copy(update={"fixed_overrides": {"wd": 0.2}})
        changed = changed.model_copy(update={"phases": [retrained, last]})
    config = write_experiment_config(tmp_path / "srv.yaml", changed)
    app, _registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )

    with pytest.raises(ResumeNotReadyError) as gate:
        app.launch("srv", from_phase="q")
    step = "" if change == "training" else " Call launch_run with from_phase='p'."
    assert str(gate.value) == (
        f"cannot start 'srv' at phase 'q': phase 'p' was selected under {cause}.{step}"
    )
    assert store.launch_inventory()[0] == []

    with pytest.raises(StudyFingerprintMismatchError) as refused:
        run_experiment(changed, from_phase="q", dry_run=True)
    failure = terminal_failure_payload(
        refused.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    if change == "training":
        assert failure["code"] == "fingerprint_mismatch"
        return
    assert isinstance(refused.value, ResumeSelectionChangedError)
    remediation = failure["remediation"]
    assert isinstance(remediation, str)
    assert remediation == (
        f"A phase this launch skipped was selected under {cause}. Launch without `from_phase`."
    )
    assert "bounds" not in remediation


@pytest.mark.integration
def test_resume_refusal_names_a_missing_or_incomplete_winner(tmp_path: Path) -> None:
    """A skipped phase with nothing published, or whose winner is a partial result the config does not accept, is refused with that reason and the phase to start at."""
    p = Phase(name="p", n_trials=1, sampler=Sampler(type="grid"), fixed_overrides={"lr": 1})
    q = Phase(
        name="q",
        inherits=["p"],
        n_trials=1,
        sampler=Sampler(type="grid"),
        fixed_overrides={"wd": 0.1},
    )
    experiment = drift_experiment(tmp_path, write_constant_trainer(tmp_path), phases=[p, q])
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    app, _registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )

    def refusal() -> str:
        with pytest.raises(ResumeNotReadyError) as gate:
            app.launch("srv", from_phase="q")
        return str(gate.value)

    assert refusal() == (
        "cannot start 'srv' at phase 'q': phase 'p' has no published winner. "
        "Call launch_run with from_phase='p'."
    )

    generation_id = run_experiment(experiment)["p"].generation_id
    assert generation_id is not None
    winner = yaml.safe_load(_generation_winner_path(experiment, generation_id, "p").read_text())
    winner["completion"]["incomplete"] = True
    reseal_winner(experiment, generation_id, winner)

    assert refusal() == (
        "cannot start 'srv' at phase 'q': phase 'p' has an incomplete result, and "
        "allow_incomplete_on_timeout is false. Call launch_run with from_phase='p'."
    )
    assert store.launch_inventory()[0] == []


@pytest.mark.parametrize(
    ("record_kind", "listed", "run_id"),
    [
        ("empty_handle", "`srv-broken`", "srv-broken"),
        ("malformed_handle", "`srv-broken`", "srv-broken"),
        ("orphan_config", "`srv-orphan`", "srv-orphan"),
        ("unsafe_handle_name", "`runs/not a run id.json`", None),
        pytest.param("mixed_records", "", None, id="mixed-inventory"),
    ],
)
def test_launch_names_unreadable_run_records_and_passes_once_they_are_moved_away(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_kind: str,
    listed: str,
    run_id: str | None,
) -> None:
    """Inventory keeps valid handles and reports unreadable records that block a launch."""
    config, app, _registry, store = side_effect_app(tmp_path)
    captured = patch_popen_capture(monkeypatch)
    state_dir = tmp_path / "state"
    if record_kind in {"empty_handle", "malformed_handle", "mixed_records"}:
        handle_text = "" if record_kind == "empty_handle" else "{not valid json"
        with open_private_text(state_dir / "runs" / "srv-broken.json", "x") as output:
            output.write(handle_text)
        store.log_path("srv-broken").write_text("runner output\n")
    if record_kind in {"orphan_config", "mixed_records"}:
        with open_private_text(store.config_snapshot_path("srv-orphan"), "x") as output:
            output.write("experiment: srv\n")
    if record_kind == "unsafe_handle_name":
        (state_dir / "runs" / "not a run id.json").write_text("{not valid json")
    if record_kind == "mixed_records":
        valid_ids = {"exp-valid", "exp-valid-2"}
        for valid_id in sorted(valid_ids):
            store.create(make_run_handle(run_id=valid_id))
        store.status_path("srv-orphan").write_text("{}\n")
        store.status_path("srv-dangling").symlink_to("missing-status.json")
        store.log_path("srv-directory").mkdir()
        (state_dir / "logs" / "srv-transition.transition.lock").write_text("")
        handles, unreadable_records = store.launch_inventory()
        assert {handle.run_id for handle in handles} == valid_ids
        kinds = ("broken", "orphan", "dangling", "directory", "transition")
        unreadable_ids = {f"srv-{kind}" for kind in kinds}
        assert unreadable_records == {UnreadableRecord(name, name) for name in unreadable_ids}
        return

    with pytest.raises(RunStateUnknownError) as refused:
        app.launch("srv")

    message = str(refused.value)
    assert message == (
        f"cannot tell which runs are live: the run record {listed} in the MCP state directory is "
        "unreadable or orphaned."
    )
    assert "cmd" not in captured
    assert store.launch_inventory()[0] == []

    check_args = ["mcp", "check", "--catalog", str(tmp_path / "srv.catalog.yaml")]
    check = CliRunner().invoke(cli_main, check_args)
    assert check.exit_code == 2, check.output
    assert message in check.output
    if run_id is not None:
        for lookup in (app.status, app.cancel):
            with pytest.raises(McpToolError, match="unreadable or orphaned") as refused:
                lookup(run_id)
            assert str(state_dir) not in str(refused.value)

    moved = tmp_path / "moved"
    moved.mkdir()
    if run_id is None:
        (state_dir / "runs" / "not a run id.json").rename(moved / "not a run id.json")
    else:
        for path in [
            state_dir / "runs" / f"{run_id}.json",
            *(state_dir / "logs").glob(f"{run_id}.*"),
        ]:
            if path.exists():
                path.rename(moved / path.name)
    with store.launch_lock() as acquired:
        assert acquired
        assert store.launch_inventory() == ([], set())
    if run_id is not None:
        assert store.get(run_id) is None

    invoke_cli(check_args)

    result = app.launch("srv")

    assert "cmd" in captured
    assert [handle.run_id for handle in store.launch_inventory()[0]] == [result["run_id"]]
    assert sorted(path.name for path in (state_dir / "runs").iterdir()) == [
        f"{result['run_id']}.json"
    ]
    assert all(
        path.name.startswith(result["run_id"] + ".") for path in (state_dir / "logs").iterdir()
    )


def test_launch_retains_recoverable_lease_when_failure_status_cannot_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed status write cannot erase proof that Popen never succeeded."""
    config, app, _registry, store = side_effect_app(tmp_path)

    with monkeypatch.context() as faults:

        def fail_status(*args: object, **kwargs: object) -> None:
            raise OSError("status directory is unavailable")

        faults.setattr(mcp_tools.subprocess, "Popen", _fail_popen)
        faults.setattr(mcp_tools, "write_status_file_if_absent", fail_status)

        with pytest.raises(OSError, match="runner executable"):
            app.launch("srv")

    (pending,) = store.launch_inventory()[0]
    assert store.recorded_terminal_status(pending) is None
    assert store.launch_lease_path(pending.run_id).is_file()
    assert store.is_pre_spawn_orphan(pending.run_id)
    latest = app.latest_run("srv")["run"]
    assert latest["recovery_required"] is True
    # The next launch removes this record, so the failure asks for nothing.
    assert latest["failure"]["remediation"] == (
        f"Run {pending.run_id} has no recorded runner: it is still starting, or its server "
        "stopped before any trial ran."
    )

    patch_popen_capture(monkeypatch)
    assert app.launch("srv")["state"] == "running"
    assert store.get(pending.run_id) is None


@pytest.mark.integration
def test_launch_terminates_real_runner_when_log_context_exit_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child created before log close fails is owned and terminated."""
    config, app, _registry, store = side_effect_app(tmp_path)
    real_popen = subprocess.Popen
    real_open_private_text = mcp_tools.open_private_text
    spawned: list[subprocess.Popen[bytes]] = []

    @contextlib.contextmanager
    def fail_log_close(path: Path, mode: str) -> Iterator[IO[str]]:
        with real_open_private_text(path, mode) as handle:
            yield handle
        if path.suffix == ".log":
            raise OSError("injected log context exit failure")

    def sleeping_popen(
        cmd: list[str],
        *,
        stdin: int,
        stdout: IO[str],
        stderr: int,
        start_new_session: bool,
        cwd: str,
        env: dict[str, str],
        pass_fds: tuple[int, ...],
    ) -> subprocess.Popen[bytes]:
        proc = real_popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=start_new_session,
            cwd=cwd,
            env=env,
            pass_fds=pass_fds,
        )
        run_id = cmd[cmd.index("--run-id") + 1]
        pending = store.get(run_id)
        assert pending is not None
        store.update(
            replace(
                pending,
                pid=proc.pid,
                pgid=proc.pid,
                pid_starttime=read_proc_starttime(proc.pid),
                boot_id=read_boot_id(),
                pid_namespace=read_pid_namespace(),
                launch_state="spawned",
            )
        )
        os.write(int(cmd[cmd.index("--launch-ready-fd") + 1]), b"R")
        spawned.append(proc)
        return proc

    monkeypatch.setattr(mcp_tools, "open_private_text", fail_log_close)
    monkeypatch.setattr(mcp_tools.subprocess, "Popen", sleeping_popen)
    try:
        with pytest.raises(OSError, match="log context exit"):
            app.launch("srv")
        assert len(spawned) == 1
        spawned[0].wait(timeout=5)

        (pending,) = store.launch_inventory()[0]
        terminal = store.recorded_terminal_status(pending)
        assert terminal is not None
        assert terminal["cleanup_confirmed"] is True
        assert terminal["error_class"] == "OSError"
        observation = store.observe(pending)
        assert observation.state == "failed"
        assert not observation.recovery_required
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("interruption", "reads_again"),
    [(KeyboardInterrupt, True), (RuntimeError, False)],
    ids=["interrupted-once", "start-time-unreadable"],
)
def test_launch_never_confirms_cleanup_of_a_child_it_could_not_identify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: type[BaseException],
    reads_again: bool,
) -> None:
    """A failure between Popen and the runner's identity stops the child or records cleanup unconfirmed.

    The child is the server's own and not yet reaped, so after a one-off interruption its start
    time still identifies it and the launch stops it. When the start time stays unreadable,
    nothing is signalled and the run awaits recovery instead of reading as cleanly failed.
    """
    _config, app, _registry, store = side_effect_app(tmp_path)
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []
    reads: list[int] = []

    def sleeping_runner(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        spawned.append(proc)
        return proc

    def failing_starttime(pid: int) -> int | None:
        reads.append(pid)
        if len(reads) == 1 or not reads_again:
            raise interruption("injected start time read failure")
        return read_proc_starttime(pid)

    monkeypatch.setattr(mcp_tools.subprocess, "Popen", sleeping_runner)
    monkeypatch.setattr(mcp_tools, "read_proc_starttime", failing_starttime)
    try:
        with pytest.raises(interruption, match="injected start time"):
            app.launch("srv")

        (proc,) = spawned
        (pending,) = store.launch_inventory()[0]
        terminal = store.recorded_terminal_status(pending)
        assert terminal is not None
        if reads_again:
            proc.wait(timeout=5)
            assert terminal["cleanup_confirmed"] is True
            assert not store.observe(pending).recovery_required
        else:
            assert proc.poll() is None
            assert terminal["cleanup_confirmed"] is False
            assert store.observe(pending).recovery_required
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


def test_restarted_server_reaps_abandoned_transaction_before_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A retry preserves diagnostics from an abandoned launch preparation."""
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
    recovered_log = abandoned_log.with_suffix(".log.recovered")
    log_bytes = b"runner import failed before the launch receipt\n"
    abandoned_log.write_bytes(log_bytes)
    preparation.close()  # Simulate both server and child disappearing before a receipt.

    restarted_store = RunStore(registry.state_dir)
    restarted = PhaseSweepMCP(registry, restarted_store)
    monkeypatch.setattr(restarted_store, "new_run_id", lambda _experiment_id: "srv-retry")
    patch_popen_capture(monkeypatch)

    with caplog.at_level(logging.INFO, logger="phasesweep.mcp.server"):
        result = restarted.launch("srv")

    assert result["run_id"] == "srv-retry"
    assert set(result) == {"experiment_id", "run_id", "state", "warning"}
    assert (
        "phasesweep.mcp.server",
        logging.INFO,
        f"preserved abandoned launch log run={abandoned_id} at {recovered_log}",
    ) in caplog.record_tuples
    assert restarted_store.get(abandoned_id) is None
    assert not restarted_store.config_snapshot_path(abandoned_id).exists()
    assert not restarted_store.launch_lease_path(abandoned_id).exists()
    assert not abandoned_log.exists()
    assert recovered_log.read_bytes() == log_bytes
    handles, unreadable = restarted_store.launch_inventory()
    assert [handle.run_id for handle in handles] == ["srv-retry"]
    assert unreadable == set()


@pytest.mark.parametrize("no_user_site", [0, 1], ids=["server-user-site", "server-no-user-site"])
def test_launch_hardens_runner_interpreter_flags_and_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_user_site: int,
) -> None:
    """The runner keeps the server's user-site setting, as ``-s`` or ``-I`` set it, and drops the startup-path overrides."""
    # Only the module that builds the command sees the server's flags; sys itself stays real.
    server_sys = SimpleNamespace(
        executable=sys.executable, flags=SimpleNamespace(no_user_site=no_user_site)
    )
    monkeypatch.setattr(mcp_tools, "sys", server_sys)
    config = write_srv_config(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "attacker"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "attacker"))
    monkeypatch.setenv("PYTHONSTARTUP", str(tmp_path / "attacker" / "startup.py"))
    monkeypatch.setenv("PYTHONEXECUTABLE", str(tmp_path / "attacker" / "python"))
    monkeypatch.delenv("PYTHONNOUSERSITE", raising=False)
    monkeypatch.setenv("PHASESWEEP_KEEP_ME", "kept")
    app, _registry, _store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    captured = patch_popen_capture(monkeypatch)

    app.launch("srv")

    cmd = captured["cmd"]
    assert cmd[0] == sys.executable
    # The flags must precede the script, or the interpreter passes them to the script.
    flags = ["-s", "-P"] if no_user_site else ["-P"]
    assert cmd[1 : 2 + len(flags)] == [*flags, str(RUNNER_SCRIPT_PATH)]
    env = captured["env"]
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env
    assert "PYTHONSTARTUP" not in env
    assert "PYTHONEXECUTABLE" not in env
    # The user site stays as the server has it, so the runner imports what the server did.
    assert "PYTHONNOUSERSITE" not in env
    assert env["PHASESWEEP_KEEP_ME"] == "kept"


@pytest.mark.integration
def test_spawned_runner_cannot_execute_project_local_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spawn a real child under the server's contract; no project code may run.

    The runner module itself is not started (its import graph is irrelevant to
    the question); the child instead reports which ``phasesweep`` the hardened
    interpreter resolves and whether any poisoned hook left a marker.
    """
    captured, project, markers, _parent_env = _launch_with_poison_project(tmp_path, monkeypatch)
    resolved = tmp_path / "resolved.txt"
    probe = (
        "import pathlib, sys\n"
        "import phasesweep\n"
        "pathlib.Path(sys.argv[1]).write_text(phasesweep.__file__ + '\\n' + repr(sys.path))\n"
    )
    cmd = captured["cmd"]
    flags = cmd[1 : cmd.index(str(RUNNER_SCRIPT_PATH))]

    completed = subprocess.run(
        [cmd[0], *flags, "-c", probe, str(resolved)],
        cwd=captured["cwd"],
        env=captured["env"],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert sorted(path.name for path in markers.iterdir()) == []
    # Neither the resolved module nor any sys.path entry comes from the project.
    assert str(project) not in resolved.read_text()


def test_runner_that_exits_before_its_receipt_names_its_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A runner that dies at startup fails the launch with its exit code and the log to read.

    The child here exits as a runner whose interpreter cannot import PhaseSweep would, before
    it writes the ready byte; the tool error stays path-free, and the launch is recorded as
    failed with its cleanup confirmed.
    """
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
    message = str(caught.value)
    assert f"`logs/{run_id}.log` under the catalog's `state_dir`" in message
    assert str(tmp_path) not in message
    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["returncode"] == 1
    assert terminal["cleanup_confirmed"] is True
    assert terminal["error_class"] == "RunnerExitedBeforeReceiptError"


def test_launch_artifacts_are_private_under_permissive_umask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = write_srv_config(tmp_path)
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    registry = Registry.load(catalog)
    store = RunStore(registry.state_dir)
    app = PhaseSweepMCP(registry, store)
    captured = patch_popen_capture(monkeypatch)

    old_umask = os.umask(0)
    try:
        result = app.launch("srv")
    finally:
        os.umask(old_umask)

    run_id = result["run_id"]
    assert result["state"] == "running"
    assert captured["cmd"]
    assert file_mode(registry.state_dir) == 0o700
    assert file_mode(registry.state_dir / "runs") == 0o700
    assert file_mode(registry.state_dir / "logs") == 0o700
    assert file_mode(registry.state_dir / "runs" / f"{run_id}.json") == 0o600
    assert file_mode(store.log_path(run_id)) == 0o600
    assert file_mode(store.config_snapshot_path(run_id)) == 0o600
