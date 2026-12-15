"""On-disk layout: <workdir>/<experiment>/<phase>/ namespacing, summary.yaml placement, experiment-name validation, and the permission modes of atomically written artifacts."""

from __future__ import annotations

import errno
import os
import stat
import subprocess
from pathlib import Path

import pytest

from phasesweep.engine.errors import ArtifactRootConflictError, StudyStorageUnavailableError
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_summary_path,
    _generation_winner_path,
    _phase_dir,
)
from phasesweep.engine.read import experiment_status
from phasesweep.engine.run import run_experiment
from phasesweep.mcp.runs import RunStore
from phasesweep.runtime.files import (
    atomic_create_text,
    atomic_text_writer,
    atomic_write_text,
    private_atomic_write_text,
)
from tests.conftest import make_experiment, temporary_umask, write_constant_trainer
from tests.ledger_fixtures import published_generation_id
from tests.mcp_helpers import make_run_handle


@pytest.mark.parametrize(
    ("workdir_name", "existing_workdir"), [("runs", False), ("runs", True), (".", True)]
)
@pytest.mark.integration
def test_run_experiment_writes_summary_at_namespaced_path(
    tmp_path: Path, workdir_name: str, existing_workdir: bool
) -> None:
    """A run publishes generation results without experiment-root or phase-root copies."""
    # Keep the test fixture's host lock directory outside this source repository.
    tmp_path = tmp_path / "repository"
    tmp_path.mkdir()
    trainer = write_constant_trainer(tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / "experiment.yaml"
    source.write_text("# operator-authored configuration\n")
    exp = make_experiment(workdir=str(tmp_path / workdir_name), trainer=trainer)
    if existing_workdir:
        Path(exp.workdir).mkdir(exist_ok=True)
    run_experiment(exp)
    generation_id = published_generation_id(exp)
    assert generation_id is not None
    assert _generation_summary_path(exp, generation_id).is_file()
    assert _generation_winner_path(exp, generation_id, "p").is_file()
    assert not (_experiment_dir(exp) / "summary.yaml").exists()
    assert not (_phase_dir(exp, "p") / "winner.yaml").exists()
    # Nothing is written directly under the bare workdir.
    assert not (Path(exp.workdir).resolve() / "summary.yaml").exists()
    assert (_experiment_dir(exp) / ".gitignore").read_text() == "*\n"
    assert (_experiment_dir(exp) / ".ignore").read_text() == "!**\n"
    assert not (Path(exp.workdir) / ".gitignore").exists()
    visible = subprocess.run(
        [
            "git",
            "-c",
            "core.excludesFile=/dev/null",
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert set(visible) == {f"?? {trainer.name}", f"?? {source.name}"}


def test_a_refused_artifact_root_of_the_users_own_files_gets_no_ignore_files(
    tmp_path: Path,
) -> None:
    """A launch refused because its artifact root is an existing directory of the user's files writes no ``.gitignore`` there to hide them."""
    exp = make_experiment(workdir=str(tmp_path / "src"), trainer=write_constant_trainer(tmp_path))
    source = _experiment_dir(exp) / "p" / "model.py"
    source.parent.mkdir(parents=True)
    source.write_text("print('mine')\n")

    with pytest.raises(ArtifactRootConflictError, match="unmarked PhaseSweep state entry 'p'"):
        run_experiment(exp)
    assert not (_experiment_dir(exp) / ".gitignore").exists()
    assert not (_experiment_dir(exp) / ".ignore").exists()
    assert source.read_text() == "print('mine')\n"


def test_inspection_does_not_create_workdir(tmp_path: Path) -> None:
    """Dry runs and refused inspection leave missing artifact directories absent."""
    exp = make_experiment(workdir=str(tmp_path / "runs"))
    run_experiment(exp, dry_run=True)
    with pytest.raises(StudyStorageUnavailableError, match="contains a started study"):
        experiment_status(exp)
    assert not Path(exp.workdir).exists()


@pytest.mark.parametrize(("mask", "expected_mode"), [(0o022, 0o644), (0o077, 0o600)])
def test_atomic_write_text_applies_process_umask_to_new_artifacts(
    tmp_path: Path, mask: int, expected_mode: int
) -> None:
    """Fresh shared artifacts use the kernel-masked ordinary file mode."""
    path = tmp_path / "winner.yaml"

    with temporary_umask(mask):
        atomic_write_text(path, "value: 1\n")

    assert path.read_text(encoding="utf-8") == "value: 1\n"
    assert stat.S_IMODE(path.stat().st_mode) == expected_mode


def test_atomic_write_text_preserves_existing_artifact_mode(tmp_path: Path) -> None:
    """Rewriting an existing artifact keeps whatever mode the operator left on
    it, even under a umask that would have created it more restrictively.
    """
    path = tmp_path / "summary.yaml"
    path.write_text("old\n", encoding="utf-8")
    path.chmod(0o640)

    with temporary_umask(0o077):
        atomic_write_text(path, "new\n")

    assert path.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.parametrize("mask", [0o000, 0o022, 0o777])
def test_private_atomic_write_text_stays_owner_only_under_any_umask(
    tmp_path: Path, mask: int
) -> None:
    """Private artifacts remain exactly ``0600`` regardless of process umask."""
    path = tmp_path / "state.json"

    with temporary_umask(mask):
        private_atomic_write_text(path, "{}\n")

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_private_file_in_shared_tree_creates_umask_governed_parents(tmp_path: Path) -> None:
    path = tmp_path / "artifact-root" / "generation" / "config.snapshot.yaml"

    with temporary_umask(0o022):
        private_atomic_write_text(path, "secret\n", private_dir=False)

    assert stat.S_IMODE((tmp_path / "artifact-root").stat().st_mode) == 0o755
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o755
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_atomic_writer_does_not_inherit_mode_through_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("target\n")
    target.chmod(0o600)
    destination = tmp_path / "summary.yaml"
    destination.symlink_to(target)

    with temporary_umask(0o022):
        atomic_write_text(destination, "replacement\n")

    assert destination.is_file() and not destination.is_symlink()
    assert destination.read_text() == "replacement\n"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o644
    assert target.read_text() == "target\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_atomic_text_writer_leaves_no_temporary_files(tmp_path: Path) -> None:
    """Staging files are cleaned up on both the commit path and the failure path."""
    artifacts = tmp_path / "artifacts"
    committed = artifacts / "trials.csv"
    with atomic_text_writer(committed) as handle:
        handle.write("a,b\n")
    assert sorted(p.name for p in artifacts.iterdir()) == ["trials.csv"]

    failed = artifacts / "aborted.csv"
    with (
        pytest.raises(RuntimeError, match="writer exploded"),
        atomic_text_writer(failed) as handle,
    ):
        handle.write("partial")
        raise RuntimeError("writer exploded")

    assert not failed.exists()
    assert sorted(p.name for p in artifacts.iterdir()) == ["trials.csv"]


def test_private_records_with_shared_mode_or_a_second_link_still_read(tmp_path: Path) -> None:
    """A copied, restored or hard-linked private record is the user's own state and still reads."""
    state_dir = tmp_path / "state"
    store = RunStore(state_dir)
    handle = make_run_handle(run_id="kept-run", launch_state="launching")
    store.create(handle)
    record = state_dir / "runs" / "kept-run.json"
    marker = state_dir / ".phasesweep-format.json"
    for path in (record, marker):
        path.chmod(0o644)
        path.with_name(f"{path.name}.snapshot").hardlink_to(path)

    reopened = RunStore(state_dir, existing=True)

    assert reopened.get("kept-run") == handle
    assert record.stat().st_nlink == marker.stat().st_nlink == 2


def test_stage_left_by_an_interrupted_exclusive_create_blocks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kill between publishing a record and removing its stage leaves a complete record that reads."""
    state_dir = tmp_path / "state"
    real_unlink = Path.unlink

    def killed_before_stage_removal(self: Path, missing_ok: bool = False) -> None:
        if self.name.startswith(".phasesweep-") and self.name.endswith(".tmp"):
            raise KeyboardInterrupt
        real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", killed_before_stage_removal)
        with pytest.raises(KeyboardInterrupt):
            RunStore(state_dir)

    marker = state_dir / ".phasesweep-format.json"
    (stage,) = state_dir.glob(".phasesweep-*.tmp")
    assert marker.stat().st_nlink == 2
    assert stage.read_text() == marker.read_text()
    store = RunStore(state_dir, existing=True)
    store.create(make_run_handle(run_id="next-run", launch_state="launching"))
    assert store.get("next-run") is not None


def test_a_record_publishes_once_on_a_filesystem_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where ``link`` is not permitted, as on exFAT, a new record is published whole, an existing one is left as it is, and no stage remains."""

    def no_hard_links(src: object, dst: object) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted", str(src), None, str(dst))

    monkeypatch.setattr(os, "link", no_hard_links)
    record = tmp_path / "generations" / "generation.yaml"

    assert atomic_create_text(record, "state: published\n")
    assert not atomic_create_text(record, "state: failed\n")

    assert record.read_text(encoding="utf-8") == "state: published\n"
    assert [path.name for path in record.parent.iterdir()] == ["generation.yaml"]
