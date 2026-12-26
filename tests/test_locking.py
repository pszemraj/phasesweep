"""Which runs exclude each other, and what a run does when its lock directory, tree or journal cannot be reached."""

from __future__ import annotations

import pwd
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from phasesweep.engine.errors import ExperimentLockBusyError
from phasesweep.engine.ledger import claim_ledger, validate_ledger
from phasesweep.engine.locking import _experiment_lock, experiment_is_busy
from phasesweep.engine.run import run_experiment
from phasesweep.mcp.registry import check_catalog
from phasesweep.runtime import files as runtime_files
from phasesweep.runtime.process import read_attempt_lifecycle, write_attempt_lifecycle
from tests.conftest import (
    count_launches,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    patch_directory_fsync_failure,
    requires_nonroot,
    write_constant_trainer,
    write_experiment_config,
    write_flaky_trainer,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id
from tests.mcp_helpers import write_mcp_catalog


def test_experiment_locks_live_with_the_experiment_not_in_the_lock_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run started under another lock directory still exits 75 while the experiment is in use, for either kind of journal."""
    locks = [tmp_path / "locks-a", tmp_path / "locks-b"]
    for directory in locks:
        directory.mkdir(mode=0o700)
    for experiment in (
        make_experiment(persistent=tmp_path / "explicit"),
        make_experiment(workdir=str(tmp_path / "auto"), storage="auto"),
    ):
        config = write_experiment_config(tmp_path / "exp.yaml", experiment)
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(locks[0]))
        with _experiment_lock(experiment):
            monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(locks[1]))
            assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 75
        assert "Another phasesweep process is using experiment 't'" in capsys.readouterr().err


def test_two_artifact_roots_naming_one_journal_share_its_lock(tmp_path: Path) -> None:
    """A config that names another artifact root's journal is busy while that root's run holds its locks, and the reverse."""
    owner = make_experiment(workdir=str(tmp_path / "a"), storage="auto")
    assert owner.resolved_storage is not None
    journal = runtime_files.journal_file_path(owner.resolved_storage)
    visitor = make_experiment(workdir=str(tmp_path / "b"), storage=f"journal:///{journal}")
    for holder, other in ((owner, visitor), (visitor, owner)):
        with _experiment_lock(holder):
            assert experiment_is_busy(other)
            with pytest.raises(ExperimentLockBusyError), _experiment_lock(other):
                pytest.fail("two artifact roots entered one journal together")
        assert not experiment_is_busy(other)


def test_output_lock_resolves_symlinked_experiment_leaf(tmp_path: Path) -> None:
    """An experiment directory that links to another's shares its lock, so neither run reaps the other's live trials."""
    runs = tmp_path / "runs"
    (runs / "real").mkdir(parents=True)
    (runs / "alias").symlink_to(runs / "real")
    real = make_experiment(experiment="real", workdir=str(runs))
    alias = make_experiment(experiment="alias", workdir=str(runs))

    with (
        _experiment_lock(real),
        pytest.raises(ExperimentLockBusyError),
        _experiment_lock(alias),
    ):
        pytest.fail("a linked experiment directory bypassed the held lock")


def test_the_default_lock_directory_follows_the_account_not_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sessions with another ``HOME`` or cache directory share one lock directory, and an account home or workdir on another disk behind a symlink works."""
    disk = tmp_path / "other-disk"
    disk.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(disk, target_is_directory=True)
    monkeypatch.delenv("PHASESWEEP_LOCK_DIR", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(linked / "home")))
    for variable in ("HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        monkeypatch.setenv(variable, str(tmp_path / "session"))
    experiment = make_experiment(
        workdir=str(linked / "runs"), trainer=write_constant_trainer(tmp_path)
    )

    run_experiment(experiment)

    assert published_generation_id(experiment) is not None
    locks = disk / "home" / ".cache" / "phasesweep" / "locks"
    assert runtime_files.lock_dir().resolve() == locks.resolve()
    assert stat.S_IMODE(locks.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "cause", ["lock-directory", pytest.param("workdir", marks=requires_nonroot)]
)
def test_previews_report_a_directory_a_launch_would_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cause: str
) -> None:
    """Validate, the dry run and ``mcp check`` name the unusable lock directory or workdir that ``run`` refuses."""
    tree = tmp_path / "tree"
    tree.mkdir()
    config = write_experiment_config(tmp_path / "exp.yaml", make_experiment(persistent=tree))
    catalog = write_mcp_catalog(tmp_path, {"t": config}, allow={"launch": True})
    if cause == "lock-directory":
        unusable = tmp_path / "missing-locks"
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(unusable))
        problem = f"Lock directory {unusable} (PHASESWEEP_LOCK_DIR) does not exist."
    else:
        unusable = tree
        tree.chmod(0o500)
        problem = f"{tree} is not writable by this user."
    try:
        for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
            result = invoke_cli(argv)
            assert result.exit_code == 0, result.output
            text = " ".join(result.output.split())
            assert "a launch would be refused" in text and problem in text
        (entry,) = check_catalog(catalog).entries
        assert problem in (entry.error or "")
        assert invoke_cli_boundary(["run", str(config)], monkeypatch) != 0
        assert str(unusable) in capsys.readouterr().err
    finally:
        tree.chmod(0o700)


def test_dangling_launch_directory_reports_its_link_and_target_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A workdir linked to a drive that is no longer mounted is refused with the link and its target, and nothing is created there."""
    workdir = tmp_path / "runs"
    volume = tmp_path / "volume"
    volume.mkdir()
    workdir.symlink_to(volume)
    experiment = make_experiment(workdir=workdir, storage="auto")
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    with _experiment_lock(experiment):
        claim_ledger(validate_ledger(experiment))
    shutil.rmtree(volume)

    for argv in (
        ["run", str(config)],
        ["status", str(config)],
        ["prune", str(config), "--confirm"],
    ):
        assert invoke_cli_boundary(argv, monkeypatch) == 1, argv
        stderr = " ".join(capsys.readouterr().err.split())
        assert f"symlink {workdir} -> {volume} has a missing target" in stderr, argv
        assert not volume.exists(), argv


def test_missing_journal_of_a_started_tree_is_refused_and_never_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run tree whose journal lies on an unmounted drive starts no empty study at the mount point, and once the drive is back the study continues without training again."""
    drive = tmp_path / "drive"
    journal = drive / "ledgers" / "study.journal"
    trainer, launches = write_flaky_trainer(tmp_path, failures=0)
    experiment = make_experiment(
        workdir=tmp_path / "runs", storage=f"journal:///{journal}", trainer=trainer, n_trials=1
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    run_experiment(experiment)
    drive.rename(tmp_path / "unmounted")
    drive.mkdir()

    for argv in (
        ["status", str(config)],
        ["run", str(config), "--dry-run"],
        ["run", str(config)],
        ["prune", str(config), "--confirm"],
    ):
        assert invoke_cli_boundary(argv, monkeypatch) == 1, argv
        stderr = " ".join(capsys.readouterr().err.split())
        assert f"Journal {journal} is missing" in stderr, argv
        assert not any(drive.iterdir()), argv

    drive.rmdir()
    (tmp_path / "unmounted").rename(drive)
    run_experiment(experiment)
    assert count_launches(launches) == 1


def test_a_project_moved_with_the_journal_its_storage_names_continues_under_the_new_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A project moved with the journal its ``storage:`` names by absolute path is refused under the old path and continues without training again under the new one."""
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    launches = tmp_path / "launches"
    write_trainer(
        old / "train.py",
        f"""
        with open({str(launches)!r}, "a") as log:
            log.write("launch\\n")
        print("x=1.0")
        """,
    )

    def config(project: Path) -> Path:
        path = project / "s.yaml"
        path.write_text(
            "experiment: demo\n"
            "workdir: ./runs\n"
            f"storage: journal:///{project / 'runs' / 'demo.journal'}\n"
            "execution: {cwd: .}\n"
            "trial_command: 'python train.py {overrides}'\n"
            "override_format: argparse\n"
            "metric: {extractor: {type: log_regex, pattern: 'x=(?P<value>.*)'}}\n"
            "phases:\n"
            "- name: grid\n"
            "  n_trials: 2\n"
            "  gpu_policy: none\n"
            "  sampler: {type: grid, seed: 0}\n"
            "  search_space: {x: {type: int, low: 0, high: 1}}\n",
            encoding="utf-8",
        )
        return path

    assert invoke_cli_boundary(["run", str(config(old))], monkeypatch) == 0
    capsys.readouterr()
    old.rename(new)

    assert invoke_cli_boundary(["run", str(new / "s.yaml")], monkeypatch) == 1
    stderr = " ".join(capsys.readouterr().err.split())
    assert f"Journal {old / 'runs' / 'demo.journal'} is missing;" in stderr
    assert invoke_cli_boundary(["run", str(config(new))], monkeypatch) == 0
    assert count_launches(launches) == 2


def test_a_bound_tree_whose_journal_was_never_written_runs(tmp_path: Path) -> None:
    """A run stopped after binding its tree and before its first study leaves no journal, and the next run continues instead of calling it missing."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'ledgers' / 'study.journal'}",
        trainer=write_constant_trainer(tmp_path),
        n_trials=1,
    )
    with _experiment_lock(experiment):
        claim_ledger(validate_ledger(experiment))
    run_experiment(experiment)
    assert published_generation_id(experiment) is not None


def test_a_lifecycle_record_survives_a_directory_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filesystem that refuses a directory fsync does not stop a launch: the attempt's record is in place, with no stage beside it."""
    patch_directory_fsync_failure(monkeypatch, "simulated directory fsync failure")
    records = tmp_path / "attempt"
    records.mkdir()

    write_attempt_lifecycle(records, attempt_id="a", state="allocated")

    assert read_attempt_lifecycle(records, expected_attempt_id="a") is not None
    assert [path.name for path in records.iterdir()] == ["attempt_lifecycle.json"]
