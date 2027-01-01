"""Detached runner: process identity, terminal status and failure routing, and cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from phasesweep.config.io import load_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import Winner
from phasesweep.errors import FRESH_STUDY
from phasesweep.mcp import runner as mcp_runner
from phasesweep.mcp.errors import ExperimentBusyError
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.files import open_private_text
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from tests.conftest import (
    REPO,
    bounded_metric,
    invoke_cli_boundary,
    make_experiment,
    write_constant_trainer,
    write_experiment_config,
)
from tests.ledger_fixtures import published_generation_id
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    SEEDED_RANDOM,
    acknowledged_launch,
    call_mcp_tool,
    fail_prepared_snapshot_reads,
    make_mcp_app,
    run_claimed_runner,
    runner_argv,
    slow_mcp_config_text,
    stage_run,
    wait_for_mcp_run,
    write_mcp_catalog,
    write_srv_catalog,
    write_srv_config,
)
from tests.recovery_helpers import recover_run_cli


def _constant_trial_config(tmp_path: Path, name: str) -> Path:
    """Write a one-trial experiment the detached runner can complete in-process.

    :param Path tmp_path: Directory receiving the trainer, config, and workdir.
    :param str name: Experiment name, also the catalog id used by the runner.
    :return Path: Config file.
    """
    trainer = write_constant_trainer(tmp_path)
    return write_srv_config(
        tmp_path,
        name=name,
        with_storage=False,
        workdir=str(tmp_path / "runs"),
        trial_command=f"python {trainer} --out {{trial_dir}}/r.json {{overrides}}",
        metric=bounded_metric().model_dump(mode="json"),
        phases=[{"name": "p", "n_trials": 1}],
    )


def _runner_command(
    store: RunStore, run_id: str, *, cwd: Path
) -> tuple[list[str], tuple[int, ...]]:
    """Build the command that runs a claimed run in a real process, and the descriptors it inherits."""
    launch, launch_fds = acknowledged_launch()
    command = [
        sys.executable,
        "-P",
        str(mcp_runner.RUNNER_SCRIPT_PATH),
        *runner_argv(store, run_id),
        *launch,
        "--cwd",
        str(cwd),
    ]
    return command, launch_fds


@pytest.mark.integration
def test_damaged_storage_recovery_unblocks_launches(tmp_path: Path) -> None:
    """A run that met a damaged ledger holds only its own experiment until the ledger is restored and recovery settles it."""
    ledger = tmp_path / "study.journal"
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{ledger}",
        n_trials=1,
        trial_command="echo x=0.5 {overrides}",
        execution=ExecutionContext(cwd=str(tmp_path), inherit_env="none"),
    )
    run_experiment(experiment)
    # A later configured phase legitimately has no study to restore yet.
    later = experiment.phases[0].model_copy(update={"name": "later"})
    experiment = experiment.model_copy(update={"phases": [*experiment.phases, later]})
    config_path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    other = experiment.model_copy(update={"experiment": "other", "storage": "auto"})
    other_path = write_experiment_config(tmp_path / "other.yaml", other)
    app, registry, store = make_mcp_app(
        write_mcp_catalog(tmp_path, {"t": config_path, "other": other_path}, allow={"launch": True})
    )
    healthy = ledger.read_bytes()
    # A valid record follows the malformed one, so no repair may ever cut it.
    damaged = healthy + b"garbage\n" + healthy.rstrip(b"\n").split(b"\n")[-1] + b"\n"
    ledger.write_bytes(damaged)

    run_id = "damaged-storage"
    stage_run(store, run_id, config_path, "t", launch_state="launching")
    command, launch_fds = _runner_command(store, run_id, cwd=tmp_path)
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=30,
        pass_fds=launch_fds,
    )
    assert result.returncode == 1, result.stderr
    terminal_before = store.status_path(run_id).read_bytes()
    failure = json.loads(terminal_before)["failure"]
    assert (failure["code"], failure["retryable"]) == ("cleanup_uncertain", False)
    assert (failure["cause"]["code"], failure["cause"]["stage"]) == (
        "storage_unavailable",
        "preflight",
    )
    assert str(ledger) not in json.dumps(failure)
    with pytest.raises(ExperimentBusyError):
        app.launch("t")
    # Nothing of the dead run is left running, so it holds up no other experiment.
    other_id = app.launch("other")["run_id"]
    assert isinstance(other_id, str)
    assert wait_for_mcp_run(app, other_id, timeout=30, until_running_trial=False) == "succeeded"

    for confirm in (False, True):
        blocked = recover_run_cli(registry.state_dir, run_id, confirm=confirm)
        assert blocked.exit_code != 0
        assert "is damaged at line" in " ".join(blocked.output.split())
    assert ledger.read_bytes() == damaged
    assert store.status_path(run_id).read_bytes() == terminal_before

    ledger.write_bytes(healthy)
    confirmed = recover_run_cli(registry.state_dir, run_id, confirm=True)
    assert confirmed.exit_code == 0, confirmed.output
    recovered = app.status(run_id=run_id)["run"]
    assert (recovered["state"], recovered["recovery_required"]) == ("failed", False)
    assert recovered["failure"]["retryable"] is True
    relaunch_id = app.launch("t")["run_id"]
    assert isinstance(relaunch_id, str)
    assert wait_for_mcp_run(app, relaunch_id, timeout=30, until_running_trial=False) == "succeeded"


@pytest.mark.integration
def test_trainer_can_inherit_pythonpath_without_changing_runner_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detached runner imports its installation and the trainer imports its ambient package."""
    packages = tmp_path / "packages"
    packages.mkdir()
    (packages / "trainer_package.py").write_text("value = 42\n", encoding="utf-8")
    (packages / "phasesweep.py").write_text(
        'raise RuntimeError("the runner imported a trainer module")\n', encoding="utf-8"
    )
    monkeypatch.setenv("PYTHONPATH", str(packages))
    trainer = write_constant_trainer(tmp_path)
    trainer.write_text(
        "import trainer_package\nassert trainer_package.value == 42\n"
        + trainer.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    experiment = make_experiment(
        experiment="srv",
        persistent=tmp_path,
        trainer=trainer,
        phases=[Phase(name="p", n_trials=1, sampler=SEEDED_RANDOM, search_space={})],
    ).model_copy(update={"execution": ExecutionContext(inherit_env="all")})
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    catalog = write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    app, _registry, store = make_mcp_app(catalog)

    run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    finished = wait_for_mcp_run(app, run_id, timeout=15, until_running_trial=False)
    assert finished == "succeeded", store.log_path(run_id).read_text(encoding="utf-8")
    assert app.winners(run_id)["winner_count"] == 1


@pytest.mark.integration
def test_preflight_failure_is_actionable_through_run_reads(tmp_path: Path) -> None:
    """A run refused over a changed config reports the same path-free failure through every run read."""
    config = tmp_path / "srv.yaml"
    experiment = make_experiment(
        experiment="srv",
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=[
            Phase(
                name="p",
                n_trials=1,
                fixed_overrides={"k": 1},
                sampler=SEEDED_RANDOM,
                search_space={},
            )
        ],
    )
    run_experiment(experiment)
    changed = experiment.model_copy(
        update={"trial_command": f"{experiment.trial_command} --verbose"}
    )
    write_experiment_config(config, changed)
    registry = Registry.load(write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS))
    store = RunStore(registry.state_dir)
    run_id = "srv-preflight-failure"
    snapshot_path = store.config_snapshot_path(run_id)
    snapshot_path.write_bytes(config.read_bytes())

    with pytest.raises(StudyFingerprintMismatchError):
        run_claimed_runner(store, run_id, snapshot_path)

    app = PhaseSweepMCP(registry, store)
    status = app.status(run_id=run_id)
    awaited = asyncio.run(app.await_run(run_id))
    winners = app.winners(run_id=run_id)

    for failure in (
        app.latest_run("srv")["run"]["failure"],
        status["run"]["failure"],
        awaited["run"]["failure"],
        winners["failure"],
    ):
        assert (failure["code"], failure["stage"], failure["retryable"]) == (
            "fingerprint_mismatch",
            "preflight",
            False,
        )
        assert FRESH_STUDY in failure["remediation"]
        assert "`trial_command`" in failure["remediation"]
        assert "--verbose" not in failure["remediation"]
        assert str(tmp_path) not in failure["remediation"]
    assert status["phases"][0]["attempts_this_run"] == 0
    assert winners["winner_count"] == 0
    published = winners["published_generation_id"]
    assert isinstance(published, str)
    assert winners["represented_generation_id"] is None
    result = call_mcp_tool(
        app, "get_run_results", {"run_id": run_id, "published_generation_id": published}
    )
    assert not result.isError
    assert result.structuredContent is not None
    assert result.structuredContent["represented_generation_id"] == published
    assert result.structuredContent["winner_count"] == 1
    assert result.structuredContent["failure"] is None
    assert result.structuredContent["published_config_matches_current"] is False


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_shutdown_during_terminal_snapshot_capture_keeps_the_published_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel arriving while the published result is being frozen takes effect only after the result is saved."""
    import phasesweep.runtime.shutdown as runtime_shutdown

    # Resets the pending-shutdown marker at teardown, so a failure before the
    # runner services the signal cannot leak the absorbed shutdown into a later test.
    monkeypatch.setattr(runtime_shutdown, "_deferred_shutdown_signum", None)
    config_path = _constant_trial_config(tmp_path, "cancel_at_capture")
    real_capture = mcp_runner.capture_result_snapshot

    def capture_under_shutdown(*args: object, **kwargs: object) -> dict:
        os.kill(os.getpid(), signal.SIGTERM)
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(mcp_runner, "capture_result_snapshot", capture_under_shutdown)
    store = RunStore(tmp_path / "state")
    run_id = "capture-cancel"

    with pytest.raises(PhaseSweepShutdown) as exc_info:
        run_claimed_runner(
            store,
            run_id,
            config_path,
            experiment_id="cancel_at_capture",
            cwd=tmp_path,
        )

    assert exc_info.value.code == 128 + signal.SIGTERM
    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["result_snapshot_state"] == "complete"
    assert [w["phase"] for w in terminal["result_snapshot"]["winners"]] == ["p"]
    # The engine published before the signal arrived, so its outcome stays a success.
    assert (terminal["returncode"], terminal["failure"]) == (0, None)
    assert published_generation_id(load_experiment(config_path)) == run_id


@pytest.mark.parametrize("crash_boundary", ["before_pointer", "after_pointer"])
@pytest.mark.integration
def test_recover_run_reconciles_hard_exit_around_publication_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_boundary: str
) -> None:
    """A hard exit cannot separate a publication from its frozen MCP result."""
    config_path = _constant_trial_config(tmp_path, crash_boundary)
    raw_config = yaml.safe_load(config_path.read_text())
    raw_config["storage"] = "auto"
    raw_config["provenance"] = {"revision": "test-fixture-v1"}
    raw_config["phases"][0]["sampler"] = {"type": "random", "seed": 0}
    config_path.write_text(yaml.safe_dump(raw_config))
    store = RunStore(tmp_path / "state")
    run_id = f"hard-exit-{crash_boundary.replace('_', '-')}"
    stage_run(store, run_id, config_path, crash_boundary, launch_state="launching")
    experiment = load_experiment(config_path)
    fail_prepared_snapshot_reads(monkeypatch, run_id)
    killed = 72
    hook = mcp_runner._RunnerPublicationHook

    if crash_boundary == "before_pointer":
        original_prepare = hook.prepare

        def exit_after_prepare(
            self: mcp_runner._RunnerPublicationHook,
            *,
            experiment: Experiment,
            generation_id: str,
            winners: dict[str, Winner],
            summary: Mapping[str, object],
        ) -> None:
            original_prepare(
                self,
                experiment=experiment,
                generation_id=generation_id,
                winners=winners,
                summary=summary,
            )
            os._exit(killed)

        monkeypatch.setattr(hook, "prepare", exit_after_prepare)
    else:

        def exit_before_commit_receipt(
            _self: mcp_runner._RunnerPublicationHook, *, generation_id: str
        ) -> None:
            os._exit(killed)

        monkeypatch.setattr(hook, "committed", exit_before_commit_receipt)

    child = os.fork()
    if child == 0:
        try:
            launch = acknowledged_launch()[0]
            os._exit(
                mcp_runner.main([*runner_argv(store, run_id), *launch, "--cwd", str(tmp_path)])
            )
        finally:
            # Runner exceptions belong to this child process.
            os._exit(1)
    _pid, wait_status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(wait_status) == killed

    prepared_bytes = store.status_path(run_id).read_bytes()
    assert json.loads(prepared_bytes)["result_publication_state"] == "prepared"
    published = crash_boundary == "after_pointer"
    assert published_generation_id(experiment) == (run_id if published else None)

    dry_run = recover_run_cli(tmp_path / "state", run_id)
    assert dry_run.exit_code == 0, dry_run.output
    assert store.status_path(run_id).read_bytes() == prepared_bytes
    recovered = recover_run_cli(tmp_path / "state", run_id, confirm=True)
    assert recovered.exit_code == 0, recovered.output

    terminal = json.loads(store.status_path(run_id).read_text())
    assert terminal["returncode"] == (0 if published else 1)
    snapshot = terminal["result_snapshot"]
    assert snapshot["winners"][0]["metric"] == 0.5
    assert snapshot["status"]["is_published"] is published
    assert published_generation_id(experiment) == (run_id if published else None)
    app, _registry, _store = make_mcp_app(
        write_mcp_catalog(tmp_path, {crash_boundary: config_path})
    )
    failure = app.status(run_id=run_id)["run"]["failure"]
    if published:
        assert failure is None
    else:
        assert (failure["code"], failure["retryable"]) == ("publication_not_committed", True)


@pytest.mark.integration
def test_runner_cancelled_before_first_trial_still_records_cancelled(tmp_path: Path) -> None:
    """A cancel arriving while the runner still loads its config is recorded as a confirmed cancellation."""
    config = tmp_path / "exp.yaml"
    config.write_text(
        slow_mcp_config_text(
            tmp_path,
            trainer=REPO / "src" / "phasesweep" / "examples" / "fake_train.py",
            name="cancel_me",
        )
    )
    store = RunStore(tmp_path / "state")
    run_id = "r2"
    log_path = store.log_path(run_id)
    stage_run(store, run_id, config, "cancel_me", launch_state="launching")
    command, launch_fds = _runner_command(store, run_id, cwd=tmp_path)
    with open_private_text(log_path, "w") as log_file:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=launch_fds,
        )
    try:
        # The runner installs its shutdown handlers before it marks its handle spawned.
        deadline = time.monotonic() + 25
        while (handle := store.get(run_id)) is None or handle.launch_state != "spawned":
            assert proc.poll() is None, log_path.read_text()
            assert time.monotonic() < deadline, log_path.read_text()
            time.sleep(0.02)
        os.killpg(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=30) == 143, log_path.read_text()
    finally:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)

    status = json.loads(store.status_path(run_id).read_text())
    assert (status["returncode"], status["error_class"]) == (143, "cancelled")
    assert status["cleanup_confirmed"] is True


_VALIDATE_EXPERIMENT = Experiment.model_validate


def _validate_during_shutdown(
    _cls: type[Experiment], value: object, *, context: dict[str, Path] | None = None
) -> Experiment:
    """Deliver SIGTERM to the installed handler inside config validation, then validate.

    :param type[Experiment] _cls: The class the patched classmethod is bound to.
    :param object value: The config being validated.
    :param dict[str, Path] | None context: Pydantic validation context.
    :return Experiment: The validated config.
    """
    # A validation callback can discard an asynchronously raised exception.
    with contextlib.suppress(PhaseSweepShutdown):
        signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
    return _VALIDATE_EXPERIMENT(value, context=context)


@pytest.mark.signals_own_pid
@pytest.mark.parametrize("entry_point", ["cli", "mcp"])
def test_startup_shutdown_survives_config_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_point: str
) -> None:
    """A signal during config validation exits as cancelled before the engine starts."""
    config = _constant_trial_config(tmp_path, "cancel_during_validation")
    start_engine = Mock()

    if entry_point == "cli":
        monkeypatch.setattr(Experiment, "model_validate", classmethod(_validate_during_shutdown))
        monkeypatch.setattr("phasesweep.cli.run_experiment", start_engine)
        assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 128 + signal.SIGTERM
    else:
        install = mcp_runner.install_signal_handlers

        def install_for_runner() -> None:
            # Preparing the launch receipt loads the config before the runner owns signals.
            install()
            monkeypatch.setattr(
                Experiment, "model_validate", classmethod(_validate_during_shutdown)
            )

        monkeypatch.setattr(mcp_runner, "install_signal_handlers", install_for_runner)
        monkeypatch.setattr(mcp_runner, "run_experiment", start_engine)
        store = RunStore(tmp_path / "state")
        run_id = "cancel-during-validation"
        with pytest.raises(PhaseSweepShutdown) as caught:
            run_claimed_runner(store, run_id, config, cwd=tmp_path)
        assert caught.value.code == 128 + signal.SIGTERM
        status = json.loads(store.status_path(run_id).read_text())
        assert status["error_class"] == "cancelled"
        assert status["cleanup_confirmed"] is True
    start_engine.assert_not_called()
    assert not (tmp_path / "runs").exists()
