"""Same-host advisory run locks: output namespace and storage identity."""

from __future__ import annotations

import os
import pwd
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from phasesweep.config.models import Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import ExperimentLockBusyError
from phasesweep.engine.locking import (
    _experiment_lock,
    _run_lock_paths,
    experiment_is_busy,
)
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime import files as runtime_files
from tests.conftest import (
    invoke_cli_boundary,
    make_experiment,
    patch_directory_fsync_failure,
    write_experiment_config,
)


def test_the_longest_experiment_name_still_fits_its_lock_file_names(tmp_path: Path) -> None:
    """Config load refuses an experiment name whose lock file name would exceed a 255-byte filename."""
    longest = make_experiment(experiment="e" * 215, persistent=tmp_path)
    assert max(len(path.name) for path in _run_lock_paths(longest)) == 255
    with pytest.raises(ValidationError, match="use at most 215"):
        make_experiment(experiment="e" * 216, persistent=tmp_path)


def test_busy_probe_observes_run_locks_without_creating_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only probe creates nothing and observes the same locks as a live run."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("PHASESWEEP_LOCK_DIR", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))
    experiment = make_experiment(workdir=str(tmp_path / "runs"))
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


@pytest.mark.skipif(sys.platform != "darwin", reason="uses macOS root-owned system temp aliases")
@pytest.mark.parametrize("alias", ["var", "tmp"])
def test_macos_system_temp_aliases_share_physical_host_locks(monkeypatch, alias):
    """System temp aliases preserve lock contention without accepting user symlinks."""
    parent = Path("/private/var/tmp" if alias == "var" else "/private/tmp")
    with tempfile.TemporaryDirectory(prefix="phasesweep-lock-alias-", dir=parent) as directory:
        physical = Path(directory)
        aliased = Path("/").joinpath(*physical.parts[2:])
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(aliased))
        assert runtime_files.lock_dir() == physical
        held = runtime_files.try_lock_file(runtime_files.lock_dir() / "shared.lock")
        assert held is not None
        with held:
            monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(physical))
            assert runtime_files.try_lock_file(runtime_files.lock_dir() / "shared.lock") is None
        released = runtime_files.try_lock_file(runtime_files.lock_dir() / "shared.lock")
        assert released is not None
        runtime_files.unlock_file(released)

        (physical / "linked").symlink_to(physical, target_is_directory=True)
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(aliased / "linked"))
        with pytest.raises(runtime_files.UnsafeLockPathError, match="is a symlink"):
            runtime_files.lock_dir()
        monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(aliased))
        monkeypatch.setattr(runtime_files, "sys", SimpleNamespace(platform="linux"))
        with pytest.raises(runtime_files.UnsafeLockPathError, match="is a symlink"):
            runtime_files.lock_dir()


def test_home_override_refuses_symlinked_ancestor_without_creating_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("PHASESWEEP_HOME", str(link / "phasesweep-home"))

    with pytest.raises(runtime_files.UnsafePrivatePathError):
        runtime_files.phasesweep_home()

    assert list(target.iterdir()) == []


def test_private_dir_check_reads_permission_bits_and_names_the_chmod(tmp_path: Path) -> None:
    """A setgid directory with owner-only permissions passes; a wider one is refused with the exact chmod."""
    inherited = tmp_path / "inherited"
    inherited.mkdir(mode=0o700)
    inherited.chmod(0o2700)
    runtime_files.ensure_private_dir(inherited, create=False)

    wide = tmp_path / "wide"
    wide.mkdir()
    wide.chmod(0o750)
    with pytest.raises(runtime_files.UnsafePrivatePathError, match="mode 0750") as caught:
        runtime_files.ensure_private_dir(wide, create=False)
    assert caught.value.remediation == f"Run `chmod 700 {wide}`, then retry."


def test_unsafe_default_lock_dir_names_the_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default lock directory with wider permissions reports the command that restores it."""
    monkeypatch.delenv("PHASESWEEP_LOCK_DIR")
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(tmp_path)))
    path = runtime_files.lock_dir()
    path.chmod(0o755)

    with pytest.raises(runtime_files.UnsafeLockPathError, match="mode 0755") as caught:
        runtime_files.lock_dir()
    assert caught.value.remediation == f"Run `chmod 700 {path}`, then retry."


def test_lock_dir_accepts_admin_shared_directory_and_creates_group_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    override = tmp_path / "scheduler-shared-locks"
    override.mkdir(mode=runtime_files.SHARED_DIR_MODE)
    override.chmod(runtime_files.SHARED_DIR_MODE)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(override))
    real_fstat = runtime_files.os.fstat

    def root_owned_directories(fd: int) -> os.stat_result:
        info = real_fstat(fd)
        if not stat.S_ISDIR(info.st_mode):
            return info
        values = list(info)
        values[0] = (info.st_mode & ~0o7777) | runtime_files.SHARED_DIR_MODE
        values[4] = 0
        values[5] = os.getegid()
        return os.stat_result(values)

    monkeypatch.setattr(runtime_files.os, "fstat", root_owned_directories)

    assert runtime_files.lock_dir() == override
    handle = runtime_files.try_lock_file(override / "shared.lock")
    assert handle is not None
    runtime_files.unlock_file(handle)
    assert stat.S_IMODE((override / "shared.lock").stat().st_mode) == 0o660


def test_lock_dir_rejects_missing_or_unsafe_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsafe override identifies the problem and gives private-directory repair commands."""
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
    assert f"Lock directory {override} (PHASESWEEP_LOCK_DIR) is not a real directory." == str(
        caught.value
    )
    assert caught.value.action.value == "provision_lock_dir"
    override.unlink()

    override.mkdir()
    override.chmod(0o750)
    with pytest.raises(
        runtime_files.UnsafeLockPathError, match="Unsafe lock directory"
    ) as wrong_mode:
        runtime_files.lock_dir()
    assert "mode 0750" in str(wrong_mode.value)
    assert f"Unsafe lock directory {override} (PHASESWEEP_LOCK_DIR):" in str(wrong_mode.value)
    assert (
        wrong_mode.value.remediation
        == f"For an owner-only lock directory, run `chmod 700 '{override}'`."
    )
    assert stat.S_IMODE(override.stat().st_mode) == 0o750
    assert issubclass(runtime_files.UnsafeLockPathError, PhaseSweepError)


def test_lock_open_rejects_hardlinks_and_creates_private_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_root = tmp_path / "locks"
    lock_root.mkdir(mode=0o700)
    lock_root.chmod(0o700)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(lock_root))

    handle = runtime_files.try_lock_file(lock_root / "safe.lock")
    assert handle is not None
    runtime_files.unlock_file(handle)
    assert stat.S_IMODE((lock_root / "safe.lock").stat().st_mode) == 0o600

    (lock_root / "linked.lock").hardlink_to(lock_root / "safe.lock")
    with pytest.raises(runtime_files.UnsafeLockPathError, match="one link"):
        runtime_files.try_lock_file(lock_root / "linked.lock")


def test_private_open_rejects_symlink_hardlink_and_wrong_mode_without_mutation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    victim = tmp_path / "victim.txt"
    victim.write_text("do not destroy")
    victim.chmod(0o600)
    victim_mode = stat.S_IMODE(victim.stat().st_mode)
    symlink = root / "symlink.log"
    symlink.symlink_to(victim)
    hardlink = root / "hardlink.log"
    hardlink.hardlink_to(victim)
    unsafe_mode = root / "mode.log"
    unsafe_mode.write_text("keep mode")
    unsafe_mode.chmod(0o644)

    for path in (symlink, hardlink, unsafe_mode):
        with (
            pytest.raises(runtime_files.UnsafePrivatePathError),
            runtime_files.open_private_text(path, "w") as handle,
        ):
            handle.write("replacement")

    assert victim.read_text() == "do not destroy"
    assert stat.S_IMODE(victim.stat().st_mode) == victim_mode
    assert unsafe_mode.read_text() == "keep mode"
    assert stat.S_IMODE(unsafe_mode.stat().st_mode) == 0o644


def test_private_atomic_write_rejects_intermediate_directory_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state"
    child = state / "child"
    child.mkdir(parents=True, mode=0o700)
    state.chmod(0o700)
    child.chmod(0o700)
    moved = state / "moved-child"
    original_stat = runtime_files.os.stat
    swapped = False

    def swap_directory(path: object, *args: object, **kwargs: object) -> os.stat_result:
        nonlocal swapped
        info = original_stat(path, *args, **kwargs)
        if path == "child" and not swapped:
            swapped = True
            child.rename(moved)
            child.mkdir(mode=0o700)
            child.chmod(0o700)
        return info

    monkeypatch.setattr(runtime_files.os, "stat", swap_directory)

    with pytest.raises(runtime_files.UnsafePrivatePathError, match="changed while it was opened"):
        runtime_files.private_atomic_write_text(child / "status.json", "replacement")

    assert not (child / "status.json").exists()
    assert not (moved / "status.json").exists()


@pytest.mark.parametrize("strict", [False, True], ids=["best-effort", "strict"])
def test_private_atomic_write_directory_fsync_failure_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    strict: bool,
) -> None:
    """Replacement stays published when directory fsync raises or logs its failure."""
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    state.chmod(0o700)
    path = state / "status.json"
    patch_directory_fsync_failure(monkeypatch, "simulated directory fsync failure")
    caplog.set_level("WARNING", logger="phasesweep.runtime.files")

    if strict:
        with pytest.raises(OSError, match="simulated directory fsync failure"):
            runtime_files.private_atomic_write_text(path, "committed", strict_dir_fsync=True)
    else:
        runtime_files.private_atomic_write_text(path, "committed")

    assert path.read_text() == "committed"
    assert ("Directory fsync failed after an atomic write" in caplog.text) is not strict


@pytest.mark.signals_own_pid
@pytest.mark.skipif(
    sys.platform != "linux", reason="counts descriptors through Linux /proc/self/fd"
)
def test_open_directory_fd_defers_midwalk_shutdown_and_leaks_no_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A SIGTERM during the walk is deferred and no descriptor leaks.

    Shutdown must not interrupt between storing the next descriptor and closing
    the previous one. It queues until the walk finishes, and the completed
    directory descriptor closes before shutdown propagates to the caller.
    """
    from phasesweep.runtime.shutdown import PhaseSweepShutdown, signal_handler_scope

    target = tmp_path / "nested" / "dir"
    target.mkdir(parents=True)
    real_open = os.open
    fired = False

    def open_then_sigterm(
        path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        nonlocal fired
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if not fired and dir_fd is not None:
            fired = True
            os.kill(os.getpid(), signal.SIGTERM)
        return fd

    monkeypatch.setattr(os, "open", open_then_sigterm)
    before = set(os.listdir("/proc/self/fd"))
    with signal_handler_scope(), pytest.raises(PhaseSweepShutdown):
        runtime_files.open_directory_fd(target, create=False, private_final=False)
    assert fired
    after = set(os.listdir("/proc/self/fd"))
    assert after <= before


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
        pytest.raises(RuntimeError, match=r"lock file: .*__output__"),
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
        lock_inodes = {path: path.stat().st_ino for path in runtime_files.lock_dir().glob("*.lock")}
        blocked = contender(exp_alias)
        assert (blocked.returncode, blocked.stdout.strip()) == (2, "busy"), blocked.stderr
        control = contender(distinct)
        assert (control.returncode, control.stdout.strip()) == (0, "acquired"), control.stderr
    released = contender(exp_alias)
    assert (released.returncode, released.stdout.strip()) == (0, "acquired"), released.stderr
    assert all(path.stat().st_ino == inode for path, inode in lock_inodes.items())
