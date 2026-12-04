"""Relative config paths resolve against the config file's directory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from phasesweep import load_experiment
from phasesweep.mcp.runs import RunStore
from phasesweep.runtime.files import file_url_path
from tests.experiments import project_directory, write_anchored_config
from tests.mcp_helpers import claim_runner_handle, runner_argv, runner_main


def test_file_loaded_relative_paths_resolve_against_config_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = project_directory(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    explicit = load_experiment(
        write_anchored_config(
            project / "explicit.yaml",
            workdir="runs",
            storage="journal:///./ledgers/study.journal",
            execution={"cwd": "trainer"},
        )
    )
    defaulted = load_experiment(write_anchored_config(project / "defaulted.yaml", workdir="."))
    omitted = load_experiment(write_anchored_config(project / "omitted.yaml"))

    assert explicit.workdir == str(project / "runs")
    assert explicit.storage == f"journal:///{project}/ledgers/study.journal"
    assert explicit.execution.cwd == str(project / "trainer")
    assert defaulted.workdir == str(project)
    assert omitted.workdir == str(project / "runs")
    # An unset execution.cwd keeps meaning the invocation directory.
    assert omitted.execution.cwd is None


def test_auto_storage_follows_anchored_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = project_directory(tmp_path)
    monkeypatch.chdir(tmp_path)

    experiment = load_experiment(
        write_anchored_config(project / "exp.yaml", workdir="runs", storage="auto")
    )

    assert experiment.resolved_storage is not None
    assert file_url_path(experiment.resolved_storage) == str(
        project / "runs" / "anchored" / "study.journal"
    )


@pytest.mark.integration
def test_runner_snapshot_resolves_against_recorded_config_dir(tmp_path: Path) -> None:
    """The runner anchors its state-directory snapshot to the recorded config file's directory."""
    project = project_directory(tmp_path)
    (project / "trainer").mkdir()
    config = write_anchored_config(
        project / "exp.yaml",
        workdir="runs",
        storage="journal:///study.journal",
        execution={"cwd": "trainer"},
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    store = RunStore(tmp_path / "state")
    run_id = "anchored-run"
    config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()
    started_at = "2026-06-24T00:00:00Z"
    claim_runner_handle(
        store,
        run_id=run_id,
        config_sha256=config_sha256,
        config_path=config,
        started_at=started_at,
    )
    snapshot = store.config_snapshot_path(run_id)
    snapshot.write_bytes(config.read_bytes())

    exit_code = runner_main(runner_argv(store, run_id), cwd=elsewhere)

    assert exit_code == 0
    assert json.loads(store.status_path(run_id).read_text())["returncode"] == 0
    assert (project / "study.journal").is_file()
    assert (project / "runs" / "anchored").is_dir()
    assert not any(elsewhere.iterdir())
    assert not (snapshot.parent / "runs").exists()
    trial_dirs = list((project / "runs" / "anchored" / "p").glob("trial_*"))
    assert len(trial_dirs) == 1
    attempt_dirs = list((project / "runs" / "anchored" / "p" / "attempts").iterdir())
    assert len(attempt_dirs) == 1
    assert "x=0.5" in (attempt_dirs[0] / "stdout.log").read_text()
