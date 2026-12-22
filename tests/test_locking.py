"""Same-host advisory run locks: output namespace and storage identity."""

from __future__ import annotations

import pwd
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from phasesweep.cli import cli as cli_main
from phasesweep.config.models import Metric, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import ExperimentLockBusyError
from phasesweep.engine.ledger import claim_ledger, validate_ledger
from phasesweep.engine.locking import (
    EXPERIMENT_LOCK_FILENAME,
    _experiment_lock,
    _run_lock_paths,
    experiment_is_busy,
)
from phasesweep.engine.paths import _artifact_root_identity
from phasesweep.engine.run import run_experiment
from phasesweep.errors import (
    FRESH_STUDY,
    OPERATOR_STEPS,
    OperatorAction,
    PhaseSweepError,
    operator_step,
)
from phasesweep.mcp.errors import McpToolError
from phasesweep.mcp.registry import check_catalog
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.scaffold import scaffold_catalog_text
from phasesweep.runtime import files as runtime_files
from phasesweep.runtime.process import read_attempt_lifecycle, write_attempt_lifecycle
from phasesweep.tracking.models import MlflowSettings
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    patch_directory_fsync_failure,
    requires_nonroot,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)
from tests.experiments import phase_payload, write_experiment
from tests.ledger_fixtures import published_generation_id
from tests.mcp_helpers import (
    make_mcp_app,
    mcp_experiment_config_text,
    patch_popen_capture,
    stage_dead_run,
    write_mcp_catalog,
    write_mcp_config_catalog,
)


def test_the_longest_experiment_name_still_fits_its_lock_file_names(tmp_path: Path) -> None:
    """Config load refuses an experiment name whose lock file name would exceed a 255-byte filename."""
    longest = make_experiment(experiment="e" * 215, persistent=tmp_path)
    assert max(len(path.name) for path in _run_lock_paths(longest)) == 255
    with pytest.raises(ValidationError, match="use at most 215"):
        make_experiment(experiment="e" * 216, persistent=tmp_path)


def test_busy_probe_observes_run_locks_without_creating_paths(tmp_path: Path) -> None:
    """A read-only probe of a never-run experiment creates nothing, and observes the same locks as a live run."""
    home = tmp_path / "experiment"
    home.mkdir()
    experiment = make_experiment(persistent=home)
    assert not experiment_is_busy(experiment)
    assert list(home.iterdir()) == []
    with _experiment_lock(experiment):
        before = {path: path.read_bytes() for path in home.rglob("*") if path.is_file()}
        assert experiment_is_busy(experiment)
        assert {path: path.read_bytes() for path in home.rglob("*") if path.is_file()} == before
        with pytest.raises(ExperimentLockBusyError) as busy, _experiment_lock(experiment):
            pytest.fail("the probe released the live operation's locks")
        assert busy.value.remediation == (
            "Wait for the process that holds this experiment's lock to finish, then retry."
        )
        assert "MCP" not in str(busy.value.remediation)
        assert "only if the user" not in str(busy.value.remediation)
    assert not experiment_is_busy(experiment)


def test_busy_probe_does_not_conflict_with_another_reader(tmp_path: Path) -> None:
    """An exclusive holder makes an experiment busy, while a shared holder does not."""
    experiment = make_experiment(persistent=tmp_path)
    with _experiment_lock(experiment):
        assert experiment_is_busy(experiment)

    for path in _run_lock_paths(experiment):
        with path.open() as other_reader:
            assert runtime_files.try_flock(other_reader, shared=True)
            assert not experiment_is_busy(experiment)


def test_experiment_locks_live_with_the_experiment_not_in_the_lock_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Processes with different lock directories still exclude each other on one experiment, and the lock directory holds no experiment lock."""
    first, second = tmp_path / "locks-a", tmp_path / "locks-b"
    first.mkdir(mode=0o700)
    second.mkdir(mode=0o700)
    for experiment in (
        make_experiment(persistent=tmp_path / "explicit"),
        make_experiment(workdir=str(tmp_path / "auto"), storage="auto", provenance={"d": "1"}),
    ):
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(first))
        with _experiment_lock(experiment):
            monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(second))
            assert experiment_is_busy(experiment)
            with pytest.raises(ExperimentLockBusyError), _experiment_lock(experiment):
                pytest.fail("a second lock directory bypassed the held experiment lock")
        root = tmp_path / ("explicit/runs/t" if experiment.storage != "auto" else "auto/t")
        assert (root / EXPERIMENT_LOCK_FILENAME).is_file()
        assert list(first.iterdir()) == list(second.iterdir()) == []
    # Every journal has a lock of its own beside it: outside the artifact root for an explicit
    # journal, inside it for storage: auto.
    assert len(list((tmp_path / "explicit").glob(".phasesweep-*.lock"))) == 1
    assert len(list((tmp_path / "auto" / "t").glob(".phasesweep-*.lock"))) == 1


def test_two_artifact_roots_naming_one_journal_share_its_lock(tmp_path: Path) -> None:
    """A config that names another artifact root's journal is busy while that root's run holds its locks, and the reverse."""
    owner = make_experiment(workdir=str(tmp_path / "a"), storage="auto", provenance={"d": "1"})
    assert owner.resolved_storage is not None
    journal = runtime_files.journal_file_path(owner.resolved_storage)
    assert journal.parent == tmp_path / "a" / "t"
    visitor = make_experiment(
        workdir=str(tmp_path / "b"), storage=f"journal:///{journal}", provenance={"d": "1"}
    )
    assert visitor.resolved_storage is not None
    assert runtime_files.journal_file_path(visitor.resolved_storage) == journal
    assert visitor.experiment == owner.experiment
    shared = set(_run_lock_paths(owner)) & set(_run_lock_paths(visitor))
    assert [path.parent for path in shared] == [journal.parent]
    for holder, other in ((owner, visitor), (visitor, owner)):
        with _experiment_lock(holder):
            assert experiment_is_busy(other)
            with pytest.raises(ExperimentLockBusyError), _experiment_lock(other):
                pytest.fail("two artifact roots entered one journal together")
        assert not experiment_is_busy(other)


def test_spellings_of_a_journal_that_differ_in_case_share_its_lock(tmp_path: Path) -> None:
    """Two spellings a case-insensitive filesystem resolves to one journal name one lock beside it."""
    ledgers = tmp_path / "ledgers"
    one, other = (
        make_experiment(
            workdir=str(tmp_path / workdir),
            storage=f"journal:///{ledgers / name}",
            provenance={"d": "1"},
        )
        for workdir, name in (("a", "Study.journal"), ("b", "study.journal"))
    )
    shared = set(_run_lock_paths(one)) & set(_run_lock_paths(other))
    assert [path.parent for path in shared] == [ledgers]
    # A different journal in the same directory keeps its own lock.
    third = make_experiment(
        workdir=str(tmp_path / "a"), storage=f"journal:///{ledgers / 'x.journal'}"
    )
    assert shared.isdisjoint(_run_lock_paths(third))


@pytest.mark.parametrize("storage", ["explicit", "auto"])
def test_an_artifact_root_holding_only_its_lock_reads_as_never_run(
    storage: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taking and releasing the locks of a fresh experiment leaves a tree that status and validate read as one never run."""
    experiment = (
        make_experiment(persistent=tmp_path)
        if storage == "explicit"
        else make_experiment(workdir=str(tmp_path / "runs"), storage="auto", provenance={"d": "1"})
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    def reads() -> tuple[int, str, str]:
        status = invoke_cli_boundary(["status", str(config)], monkeypatch)
        refusal = capsys.readouterr().err
        return status, refusal, invoke_cli(["validate", str(config)]).output

    never_run = reads()
    with _experiment_lock(experiment):
        pass
    root = tmp_path / "runs" / "t"
    assert sorted(
        path.name for path in root.iterdir() if path not in _run_lock_paths(experiment)
    ) == [
        ".gitignore",
        ".ignore",
    ]
    assert root / EXPERIMENT_LOCK_FILENAME in _run_lock_paths(experiment)
    assert all(path.is_file() for path in _run_lock_paths(experiment))
    assert not experiment_is_busy(experiment)
    assert reads() == never_run
    assert never_run[0] == 1 and "contains a started study" in never_run[1]


def test_run_refused_for_a_held_experiment_lock_exits_75(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that finds its experiment locked exits 75 and names the wait, so a supervisor reruns it."""
    experiment = make_experiment(persistent=tmp_path)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    holder = runtime_files.try_lock_file(_run_lock_paths(experiment)[0])
    assert holder is not None
    try:
        status = invoke_cli_boundary(["run", str(config)], monkeypatch)
    finally:
        runtime_files.unlock_file(holder)

    assert status == 75
    assert "fix: Wait for the process that holds this experiment's lock" in capsys.readouterr().err


@pytest.mark.parametrize(
    "variable",
    ["HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "PHASESWEEP_HOME"],
)
def test_default_locks_contend_across_state_and_cache_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("PHASESWEEP_LOCK_DIR", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir(mode=0o700)
    second.mkdir(mode=0o700)
    monkeypatch.setenv(variable, str(first))

    path = runtime_files.lock_dir()

    assert path == home / ".cache" / "phasesweep" / "locks"
    assert path.is_dir()
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    experiment = make_experiment(workdir=str(tmp_path / "runs"))
    paths = _run_lock_paths(experiment)
    with _experiment_lock(experiment):
        monkeypatch.setenv(variable, str(second))
        assert runtime_files.lock_dir() == path
        assert _run_lock_paths(experiment) == paths
        with pytest.raises(ExperimentLockBusyError), _experiment_lock(experiment):
            pytest.fail("a different launch environment bypassed the held lock")
    assert not (first / "locks").exists()
    assert not (second / "locks").exists()


def test_state_beneath_symlinked_directories_works_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A home, cache, state, ``PHASESWEEP_HOME`` and lock directory reached through a symlink to another disk are used as they are."""
    disk = tmp_path / "other-disk"
    disk.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(disk, target_is_directory=True)
    monkeypatch.delenv("PHASESWEEP_LOCK_DIR", raising=False)
    monkeypatch.delenv("PHASESWEEP_HOME", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(linked / "home")))
    monkeypatch.setenv("XDG_CACHE_HOME", str(linked / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(linked / "state"))

    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(workdir=str(linked / "runs"), trainer=trainer)
    run_experiment(experiment)
    assert published_generation_id(experiment) is not None
    assert (disk / "runs" / experiment.experiment / EXPERIMENT_LOCK_FILENAME).is_file()
    locks = runtime_files.lock_dir()
    assert locks == linked / "home" / ".cache" / "phasesweep" / "locks"
    assert stat.S_IMODE((disk / "home" / ".cache" / "phasesweep" / "locks").stat().st_mode) == 0o700

    request = runtime_files.cache_dir() / "mlflow" / "workers" / "operation" / "request.json"
    runtime_files.private_atomic_write_text(request, "{}")
    assert (disk / "cache" / "phasesweep" / "mlflow" / "workers" / "operation").is_dir()

    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    for home in (None, linked / "phasesweep-home"):
        if home is not None:
            monkeypatch.setenv("PHASESWEEP_HOME", str(home))
        catalog = yaml.safe_load(scaffold_catalog_text(tmp_path / "catalog.yaml", [config]))
        state_dir = Path(catalog["state_dir"])
        RunStore(state_dir)
        RunStore(state_dir, existing=True)
        assert state_dir.is_relative_to(linked / ("phasesweep-home" if home else "state"))
    assert stat.S_IMODE((disk / "phasesweep-home").stat().st_mode) == 0o700

    # Every spelling of one lock directory, a symlink included, shares its locks.
    (disk / "locks").mkdir(mode=0o700)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(linked / "locks"))
    assert runtime_files.lock_dir() == (disk / "locks").resolve()
    held = runtime_files.try_lock_file(runtime_files.lock_dir() / "shared.lock")
    assert held is not None
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(disk / "locks"))
    assert runtime_files.try_lock_file(runtime_files.lock_dir() / "shared.lock") is None
    runtime_files.unlock_file(held)


def test_lock_dir_rejects_missing_or_non_directory_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing or non-directory override names the problem, and a missing one the command that creates it."""
    override = tmp_path / "operator managed locks"
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(override))
    with pytest.raises(runtime_files.UnsafeLockPathError, match="does not exist") as missing:
        runtime_files.lock_dir()
    assert f"Lock directory {override} (PHASESWEEP_LOCK_DIR) does not exist." == str(missing.value)
    assert f"`mkdir -p -m 700 '{override}'`" in (missing.value.remediation or "")
    assert not override.exists()

    override.write_text("")
    with pytest.raises(runtime_files.UnsafeLockPathError) as caught:
        runtime_files.lock_dir()
    assert f"Lock directory {override} (PHASESWEEP_LOCK_DIR) is not a directory." == str(
        caught.value
    )
    assert caught.value.action.value == "provision_lock_dir"
    assert issubclass(runtime_files.UnsafeLockPathError, PhaseSweepError)


@requires_nonroot
def test_an_unwritable_override_is_refused_with_the_step_to_use_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An override this user cannot write gets the default step, which also works for a directory the user does not own or a read-only mount, where a mode change does not."""
    override = tmp_path / "locks"
    override.mkdir(mode=0o500)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(override))
    try:
        with pytest.raises(runtime_files.UnsafeLockPathError) as caught:
            runtime_files.lock_dir()
    finally:
        override.chmod(0o700)
    assert f"Lock directory {override} (PHASESWEEP_LOCK_DIR) is not writable by this user." == str(
        caught.value
    )
    assert operator_step(caught.value) == f"{OPERATOR_STEPS[OperatorAction.PROVISION_LOCK_DIR]}."


@pytest.mark.parametrize("override", [False, True], ids=["default", "override"])
@pytest.mark.parametrize("component", ["home", ".cache", "phasesweep", "locks"])
def test_lock_dir_names_a_dangling_component_in_previews_and_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool, component: str
) -> None:
    """A missing mounted volume is named before either a preview or a run uses its lock path."""
    home = tmp_path / "account"
    locks = home / ".cache" / "phasesweep" / "locks"
    dangling = (
        home
        if component == "home"
        else next(path for path in (locks, *locks.parents) if path.name == component)
    )
    dangling.parent.mkdir(parents=True, exist_ok=True)
    dangling.symlink_to("unmounted-volume", target_is_directory=True)
    detail = f"symlink {dangling} -> unmounted-volume has a missing target"
    if override:
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(locks))
    else:
        monkeypatch.delenv("PHASESWEEP_LOCK_DIR")
        monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))

    messages = []
    for create in (False, True):
        with pytest.raises(runtime_files.UnsafeLockPathError) as caught:
            runtime_files.lock_dir(create=create)
        messages.append(str(caught.value))
        assert detail in str(caught.value)
        assert "mkdir" not in operator_step(caught.value)
        assert "File exists" not in str(caught.value)
    assert messages[0] == messages[1]

    config = write_experiment_config(tmp_path / "exp.yaml", make_experiment(persistent=tmp_path))
    for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        result = invoke_cli(argv)
        assert detail in " ".join(result.output.split())
    catalog = write_mcp_config_catalog(
        tmp_path, {"exp": mcp_experiment_config_text(tmp_path)}, allow={"launch": True}
    )
    result = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])
    assert result.exit_code == 2
    assert detail in " ".join(result.output.split())
    app, _registry, store = make_mcp_app(catalog)
    with pytest.raises(McpToolError, match="lock directory is missing or not writable"):
        app.launch("exp")
    assert store.launch_inventory()[0] == []
    assert not (dangling.parent / "unmounted-volume").exists()


def test_a_state_path_beneath_a_dangling_symlink_names_the_link_and_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ``PHASESWEEP_HOME``, account home or ``PHASESWEEP_LOCK_DIR`` symlinked to a disk that is not mounted refuses with the link and a way out, not a bare ``File exists`` or a ``mkdir`` that fails on the link."""
    dangling = tmp_path / "dangling"
    dangling.symlink_to("nowhere")
    detail = f"symlink {dangling} -> nowhere has a missing target"
    way_out = "; mount or create the target, or remove the link"
    config = write_experiment_config(tmp_path / "exp.yaml", make_experiment(persistent=tmp_path))

    monkeypatch.setenv("PHASESWEEP_HOME", str(dangling / "ps"))
    argv = ["mcp", "init-catalog", "--from", str(config), "-o", str(tmp_path / "catalog.yaml")]
    assert invoke_cli_boundary(argv, monkeypatch) == 2
    err = capsys.readouterr().err
    assert f"phasesweep mcp init-catalog: {detail}{way_out}" in err
    assert "File exists" not in err

    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(dangling))
    with pytest.raises(runtime_files.UnsafeLockPathError) as override:
        runtime_files.lock_dir()
    assert str(override.value) == (
        f"Lock directory {dangling} (PHASESWEEP_LOCK_DIR) cannot be used: {detail}."
    )
    assert operator_step(override.value) == f"{OPERATOR_STEPS[OperatorAction.PROVISION_LOCK_DIR]}."

    monkeypatch.delenv("PHASESWEEP_LOCK_DIR", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(dangling)))
    with pytest.raises(runtime_files.UnsafeLockPathError) as caught:
        runtime_files.lock_dir()
    assert str(caught.value) == (
        f"Default lock directory {dangling}/.cache/phasesweep/locks cannot be used: {detail}."
    )


def test_validate_dry_run_and_mcp_check_report_an_unusable_lock_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every preflight reports, in one wording, the lock directory a launch would refuse, and reads still probe it."""
    override = tmp_path / "missing-locks"
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(override))
    problem = f"could not check whether the experiment is active: Lock directory {override}"
    config = write_experiment_config(tmp_path / "exp.yaml", make_experiment(persistent=tmp_path))

    for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        result = invoke_cli(argv)
        assert result.exit_code == 0, result.output
        assert problem in " ".join(result.output.split())
        assert f"fix: Create it with `mkdir -p -m 700 {override}`" in " ".join(
            result.output.split()
        )

    catalog = write_mcp_config_catalog(
        tmp_path, {"exp": mcp_experiment_config_text(tmp_path)}, allow={"launch": True}
    )
    (entry,) = check_catalog(catalog).entries
    assert problem in (entry.error or "")
    assert f"mkdir -p -m 700 {override}" in (entry.suggestion or "")


@requires_nonroot
def test_validate_dry_run_and_mcp_check_report_an_unwritable_default_lock_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default lock directory a launch cannot create lock files in, as in a sandbox that mounts the account home's .cache read-only, is reported by every preflight while reads still probe it."""
    config = write_experiment_config(tmp_path / "exp.yaml", make_experiment(persistent=tmp_path))
    catalog = write_mcp_config_catalog(
        tmp_path, {"exp": mcp_experiment_config_text(tmp_path)}, allow={"launch": True}
    )
    monkeypatch.delenv("PHASESWEEP_LOCK_DIR")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))
    locks = home / ".cache" / "phasesweep" / "locks"
    for unwritable, problem in (
        (home, f"{home}, where lock directory {locks} would be created, is not writable"),
        (locks, f"Lock directory {locks} is not writable"),
    ):
        unwritable.mkdir(parents=True, exist_ok=True)
        unwritable.chmod(0o500)
        try:
            for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
                result = invoke_cli(argv)
                assert result.exit_code == 0, result.output
                assert problem in " ".join(result.output.split())
                assert "fix: point PHASESWEEP_LOCK_DIR at" in " ".join(result.output.split())
            (entry,) = check_catalog(catalog).entries
            assert problem in (entry.error or "")
            assert "point PHASESWEEP_LOCK_DIR at" in (entry.suggestion or "")
            assert experiment_is_busy(make_experiment(persistent=tmp_path)) is False
        finally:
            unwritable.chmod(0o700)


@requires_nonroot
def test_validate_dry_run_and_mcp_check_report_an_unwritable_artifact_root(tmp_path: Path) -> None:
    """A workdir a launch cannot create its artifact root under, as on a read-only mount, is reported by every preflight with the launch's own step."""
    tree = tmp_path / "tree"
    tree.mkdir()
    config = write_experiment_config(tmp_path / "exp.yaml", make_experiment(persistent=tree))
    catalog = write_mcp_config_catalog(
        tmp_path, {"exp": mcp_experiment_config_text(tree)}, allow={"launch": True}
    )
    problem = f"cannot be created: {tree} is not writable by this user."
    tree.chmod(0o500)
    try:
        for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
            result = invoke_cli(argv)
            assert result.exit_code == 0, result.output
            text = " ".join(result.output.split())
            assert "a launch would be refused: Artifact root" in text
            assert problem in text
            assert f"fix: {OPERATOR_STEPS[OperatorAction.RESTORE_TREE]}" in text
        (entry,) = check_catalog(catalog).entries
        assert problem in (entry.error or "")
    finally:
        tree.chmod(0o700)


@pytest.mark.parametrize(
    "component", ["experiment", "workdir", "ancestor", "journal", "journal-file"]
)
def test_dangling_launch_directory_reports_its_link_and_target_before_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    component: str,
) -> None:
    """A tree bound while its drive was mounted: previews, launch, recovery, `status`, the prune report, a confirmed prune and sync-tracking name the broken link on the artifact root, an explicit journal's directory or the journal file itself, exit 1 as `run` does, and create nothing at its target; the dry run warns of a hidden tree and refuses a standing one, whose trials it cannot count."""
    workdir = tmp_path / "disk" / "runs"
    ledgers = tmp_path / "ledgers"
    explicit = component.startswith("journal")
    storage = f"journal:///{ledgers / 'study.journal'}" if explicit else "auto"
    experiment = make_experiment(workdir=workdir, storage=storage)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    tracked = write_experiment_config(
        tmp_path / "tracked.yaml",
        experiment.model_copy(
            update={
                "metric": Metric(
                    name="loss",
                    goal="minimize",
                    extractor={"type": "mlflow", "metric_key": "loss", "select": "last"},
                ),
                "mlflow": MlflowSettings(
                    tracking_uri="http://127.0.0.1:9", experiment_name="phasesweep"
                ),
            }
        ),
    )
    catalog = write_mcp_catalog(tmp_path, {"exp": config}, allow={"launch": True})
    link = {
        "experiment": workdir / experiment.experiment,
        "workdir": workdir,
        "ancestor": workdir.parent,
        "journal": ledgers,
        "journal-file": ledgers / "study.journal",
    }[component]
    link.parent.mkdir(parents=True, exist_ok=True)
    volume = Path("unmounted-volume")
    target = volume / "study.journal" if component == "journal-file" else volume
    link.symlink_to(target)
    (link.parent / volume).mkdir()
    if component == "journal-file":
        (link.parent / target).touch()
    with _experiment_lock(experiment):
        claim_ledger(validate_ledger(experiment))
    _app, registry, store = make_mcp_app(catalog)
    stage_dead_run(store, "dangling", config, "exp", cleanup_uncertain=True)
    shutil.rmtree(link.parent / volume)
    detail = f"symlink {link} -> {target} has a missing target"

    dry_run = ["run", str(config), "--dry-run"]
    for argv in [["validate", str(config)], *([] if explicit else [dry_run])]:
        result = invoke_cli(argv)
        output = " ".join(result.output.split())
        assert "a launch would be refused" in output
        assert detail in output

    checked = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])
    assert checked.exit_code == 2, checked.output
    assert detail in checked.output

    recover = ["mcp", "recover-run", "--state-dir", str(registry.state_dir), "--run-id", "dangling"]
    commands = [
        *([dry_run] if explicit else []),
        ["run", str(config)],
        [*recover, "--confirm"],
        ["prune", str(config), "--confirm"],
        ["sync-tracking", str(tracked)],
        ["status", str(config)],
        ["prune", str(config)],
    ]
    for argv in commands:
        assert invoke_cli_boundary(argv, monkeypatch) == 1, argv
        stderr = " ".join(capsys.readouterr().err.split())
        assert detail in stderr, argv
        assert "Traceback" not in stderr
        assert link.readlink() == target
        assert not (link.parent / volume).exists(), argv


@pytest.mark.parametrize("gone", ["directory", "journal"])
def test_missing_journal_of_a_started_tree_is_refused_and_never_created(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    gone: str,
) -> None:
    """A run tree whose explicit journal lay on a drive that is not mounted, with no link on its path, its directory gone or the journal alone: `status`, the prune report, the dry run, `run`, a confirmed prune and sync-tracking exit 1 naming the journal and the step to restore it or, if it was deleted, to set a new `experiment` name, `show-winners` still reads the publication, and nothing is created at the empty mount point; following that last step, with the same `storage`, starts a fresh study."""
    drive = tmp_path / "drive"
    journal = (
        drive / "ledgers" / "study.journal" if gone == "directory" else drive / "study.journal"
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{journal}",
        trainer=write_constant_trainer(tmp_path),
        n_trials=1,
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    tracked = write_experiment_config(
        tmp_path / "tracked.yaml",
        experiment.model_copy(
            update={
                "metric": Metric(
                    name="loss",
                    goal="minimize",
                    extractor={"type": "mlflow", "metric_key": "loss", "select": "last"},
                ),
                "mlflow": MlflowSettings(
                    tracking_uri="http://127.0.0.1:9", experiment_name="phasesweep"
                ),
            }
        ),
    )
    run_experiment(experiment)
    missing = runtime_files.journal_file_path(f"journal:///{journal}")
    fact = (
        f"artifact root {_artifact_root_identity(experiment)} was started with {missing}, "
        "which is missing."
    )
    drive.rename(tmp_path / "unmounted")
    drive.mkdir()

    result = invoke_cli(["validate", str(config)])
    assert result.exit_code == 0, result.output
    assert f"a launch would be refused: Cannot use storage ledger: {fact}" in " ".join(
        result.output.split()
    )
    for argv in (
        ["status", str(config)],
        ["status", str(config), "--trials"],
        ["prune", str(config)],
        ["run", str(config), "--dry-run"],
        ["run", str(config)],
        ["prune", str(config), "--confirm"],
        ["sync-tracking", str(tracked)],
    ):
        assert invoke_cli_boundary(argv, monkeypatch) == 1, argv
        stderr = " ".join(capsys.readouterr().err.split())
        assert fact in stderr, argv
        assert (
            f"fix: Mount or restore what holds {missing}, then retry; if the journal moved with "
            f"the project, set `storage:` to its new path; if it was deleted, {FRESH_STUDY}."
        ) in stderr, argv
        assert "Traceback" not in stderr, argv
        assert not any(drive.iterdir()), argv
    assert invoke_cli_boundary(["show-winners", str(config)], monkeypatch) == 0
    fresh = experiment.model_copy(update={"experiment": "fresh"})
    run_experiment(fresh)
    assert published_generation_id(fresh) is not None


def test_a_project_moved_with_the_journal_its_storage_names_is_told_to_name_the_new_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A project moved together with the journal its `storage:` names by absolute path is refused under the old path with the step to name the new one, and following that step continues the study without launching a trainer."""
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    launches = tmp_path / "launches"
    write_trainer(
        old / "train.py",
        f"""
        import json, os
        from pathlib import Path
        with Path({str(launches)!r}).open("a") as log:
            log.write("launch\\n")
        score = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "score.json"
        score.write_text(json.dumps({{"loss": 1.0}}))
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
            "metric: {extractor: {type: json, path: score.json, key: loss}}\n"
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
    assert "if the journal moved with the project, set `storage:` to its new path;" in stderr
    assert invoke_cli_boundary(["run", str(config(new))], monkeypatch) == 0
    assert launches.read_text(encoding="utf-8").count("launch") == 2


def test_a_bound_tree_whose_journal_was_never_written_runs(tmp_path: Path) -> None:
    """A run stopped after binding its tree and before its first study leaves the journal's directory without a journal, and the next run continues instead of calling the journal missing."""
    journal = tmp_path / "ledgers" / "study.journal"
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{journal}",
        trainer=write_constant_trainer(tmp_path),
        n_trials=1,
    )
    with _experiment_lock(experiment):
        claim_ledger(validate_ledger(experiment))
    assert journal.parent.is_dir() and not journal.exists()
    run_experiment(experiment)
    assert published_generation_id(experiment) is not None


@pytest.mark.parametrize(
    ("key", "nested"),
    [("workdir", False), ("workdir", True), ("storage", False), ("storage", True)],
)
def test_file_blocking_launch_directory_is_a_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    nested: bool,
) -> None:
    """Every launch surface identifies a file occupying a required directory path."""
    file = tmp_path / "blocking file"
    directory = file / "nested" if nested else file
    workdir = directory if key == "workdir" else tmp_path / "runs"
    storage = f"journal:///{directory / 'study.journal'}" if key == "storage" else "auto"
    experiment = make_experiment(workdir=workdir, storage=storage)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    catalog = write_mcp_catalog(tmp_path, {"exp": config}, allow={"launch": True})
    app, _, _ = make_mcp_app(catalog)
    spawned = patch_popen_capture(monkeypatch)
    file.write_text("keep this file", encoding="utf-8")
    file.chmod(0o700)
    problem = f"Invalid `{key}`. `{file.resolve()}` is a file where a directory is required."

    for argv in (
        ["validate", str(config)],
        ["run", str(config), "--dry-run"],
        ["run", str(config)],
    ):
        assert invoke_cli_boundary(argv, monkeypatch) == 2
        output = capsys.readouterr()
        assert not output.out
        assert problem in output.err
        assert "Traceback" not in output.err
    (entry,) = check_catalog(catalog).entries
    assert problem in (entry.error or "")
    with pytest.raises(McpToolError) as refusal:
        app.launch("exp")
    assert str(refusal.value) == problem
    assert not spawned
    assert not (workdir / experiment.experiment).exists()
    assert file.read_text(encoding="utf-8") == "keep this file"


@pytest.mark.parametrize("tracker", ["mlflow", "wandb"])
def test_launch_previews_leave_worker_cache_preparation_to_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tracker: str,
) -> None:
    """Previews and MCP launches defer an unusable tracker cache to actual worker requests."""
    cache = tmp_path / "cache-file"
    cache.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    tracker_fields: dict[str, object] = (
        {
            "mlflow": {"tracking_uri": "http://127.0.0.1:1", "experiment_id": "1"},
            "metric": {"extractor": {"type": "mlflow", "metric_key": "x", "select": "last"}},
        }
        if tracker == "mlflow"
        else {
            "phases": [
                phase_payload(
                    gates=[
                        {
                            "type": "wandb_summary_required",
                            "entity": "example",
                            "project": "example",
                            "keys": ["x"],
                        }
                    ]
                )
            ]
        }
    )
    config = write_experiment(
        tmp_path / "tracked.yaml", experiment="tracked", storage="auto", **tracker_fields
    )
    local = write_experiment(tmp_path / "local.yaml", experiment="local", storage="auto")
    catalog = write_mcp_catalog(
        tmp_path, {"tracked": config, "local": local}, allow={"launch": True}
    )
    app, _registry, store = make_mcp_app(catalog)

    for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        result = invoke_cli(argv)
        assert result.exit_code == 0, result.output
        assert "worker cache" not in result.output

    check = CliRunner().invoke(cli_main, ["mcp", "check", "--catalog", str(catalog)])
    assert check.exit_code == 0, check.output
    assert "local    ok" in check.output
    assert "worker cache" not in check.output

    # Patched after the previews: they read the trainer's code state through git.
    captured = patch_popen_capture(monkeypatch)
    launched = app.launch("tracked")
    assert captured
    assert store.get(str(launched["run_id"])) is not None
    assert "worker cache" not in caplog.text
    assert cache.read_text(encoding="utf-8") == "not a directory"


def test_lock_open_creates_private_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_root = tmp_path / "locks"
    lock_root.mkdir(mode=0o700)
    lock_root.chmod(0o700)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(lock_root))

    handle = runtime_files.try_lock_file(lock_root / "safe.lock")
    assert handle is not None
    runtime_files.unlock_file(handle)
    assert stat.S_IMODE((lock_root / "safe.lock").stat().st_mode) == 0o600


def test_private_atomic_write_logs_a_directory_fsync_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The replacement stays published and a directory fsync failure is logged, not raised."""
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    path = state / "status.json"
    patch_directory_fsync_failure(monkeypatch, "simulated directory fsync failure")
    caplog.set_level("WARNING", logger="phasesweep.runtime.files")

    runtime_files.private_atomic_write_text(path, "committed")

    assert path.read_text() == "committed"
    assert "Directory fsync failed" in caplog.text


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


def test_run_lock_blocks_even_when_processes_target_different_phases(
    tmp_path: Path,
) -> None:
    """Two configs with the same storage but different phase orderings still
    collide on the run lock — because the lock is experiment-scoped, not
    phase-scoped.

    The interleaving scenario: process A is on phase ``lr`` while process B
    starts a top-up of phase ``arch``. A phase lock would not catch this; the
    run lock does.
    """
    storage = f"journal:///{tmp_path / 'shared.journal'}"
    seeded = Sampler(type="random", seed=0)
    depth = {"depth": IntParam(type="int", low=1, high=9)}
    phases_a = [
        Phase(name="arch", n_trials=1, sampler=seeded, search_space=depth),
        Phase(name="lr", inherits=["arch"], n_trials=1, sampler=seeded, search_space={}),
    ]
    phases_b = [Phase(name="arch", n_trials=2, sampler=seeded, search_space=depth)]  # top-up

    exp_a = make_experiment(workdir=str(tmp_path / "runs_a"), storage=storage, phases=phases_a)
    exp_b = make_experiment(workdir=str(tmp_path / "runs_b"), storage=storage, phases=phases_b)

    with (
        _experiment_lock(exp_a),
        pytest.raises(ExperimentLockBusyError, match="Another phasesweep process"),
        _experiment_lock(exp_b),
    ):
        pass


def test_run_lock_collides_for_different_storage_same_output_dir(
    tmp_path: Path,
) -> None:
    """Two configs sharing workdir + experiment but pointing at different
    storage backends collide on filesystem outputs, so the output-namespace
    lock must catch them even though their storage locks differ.
    """
    exp_a = make_experiment(
        workdir=str(tmp_path / "runs"), storage=f"journal:///{tmp_path / 'a.journal'}"
    )
    exp_b = make_experiment(
        workdir=str(tmp_path / "runs"), storage=f"journal:///{tmp_path / 'b.journal'}"
    )

    with (  # testing that the inner enter raises
        _experiment_lock(exp_a),
        pytest.raises(RuntimeError, match=r"lock file: .*/runs/t/\.phasesweep\.lock"),
        _experiment_lock(exp_b),
    ):
        pass


@pytest.mark.integration
def test_output_lock_resolves_symlinked_experiment_leaf(tmp_path: Path) -> None:
    """A symlinked experiment leaf must share the target's output lock.

    ``_experiment_dir`` resolves only the workdir prefix before appending the
    experiment name, so without resolving the leaf ``runs/expA -> runs/expB``
    would mint a second lock identity for one physical namespace — the second
    orchestrator's preflight would then reap the first one's live trials.
    """
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "real").mkdir()
    (runs / "alias").symlink_to(runs / "real")

    exp_real = make_experiment(workdir=str(runs)).model_copy(update={"experiment": "real"})
    exp_alias = make_experiment(workdir=str(runs)).model_copy(update={"experiment": "alias"})

    assert set(_run_lock_paths(exp_real)) == set(_run_lock_paths(exp_alias))

    distinct = exp_real.model_copy(update={"experiment": "distinct"})
    (runs / "distinct").mkdir()

    def contender(config):
        return subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
from phasesweep.config.models import Experiment
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.errors import ExperimentLockBusyError
try:
    with _experiment_lock(Experiment.model_validate_json(sys.argv[1])):
        print("acquired")
except ExperimentLockBusyError:
    print("busy")
    sys.exit(2)
""",
                config.model_dump_json(),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )

    with _experiment_lock(exp_real):
        lock_inodes = {path: path.stat().st_ino for path in _run_lock_paths(exp_real)}
        blocked = contender(exp_alias)
        assert (blocked.returncode, blocked.stdout.strip()) == (2, "busy"), blocked.stderr
        control = contender(distinct)
        assert (control.returncode, control.stdout.strip()) == (0, "acquired"), control.stderr
    released = contender(exp_alias)
    assert (released.returncode, released.stdout.strip()) == (0, "acquired"), released.stderr
    assert all(path.stat().st_ino == inode for path, inode in lock_inodes.items())
