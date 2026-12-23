"""The trainer code state each trial records at launch, its patches, and the warnings it drives."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event, Lock

import optuna
import pytest
import yaml

import phasesweep.engine.code_state as code_state
from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.code_state import (
    PATCH_DIRNAME,
    CodeState,
    CodeStateReader,
    trial_code_state,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_reproducibility_path,
)
from phasesweep.engine.state import CODE_STATE_ATTR, RERUN_OF_ATTR
from phasesweep.runtime.gpu import GpuAssignment, GpuPool
from phasesweep.runtime.terminal import display_path
from tests.conftest import (
    count_launches,
    held_run,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    parent_child_experiment,
    phase_trials,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
    write_trainer,
    write_trial_zero_trainer,
    write_xy_trainer,
)
from tests.ledger_fixtures import (
    published_generation_id,
    winner_payload,
)
from tests.recovery_helpers import runner_once


@pytest.fixture
def hermetic_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep git in scratch repositories independent of the developer's and the caller's git state.

    A hook-run pytest inherits ``GIT_DIR`` and ``GIT_INDEX_FILE`` from the commit that
    launched it, which would point scratch-repository commands at the real repository.
    The ceiling keeps discovery from climbing out of ``tmp_path`` into an enclosing
    work tree, so a plain scratch directory is never inside one.
    """
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")


def _git(repo: Path, *args: str) -> str:
    """Run git in a scratch repository with a fixed identity, no signing and no global excludes.

    :param Path repo: Directory to run in.
    :param str args: Git subcommand and arguments.
    :raises subprocess.CalledProcessError: git exits nonzero.
    :return str: Stripped standard output.
    """
    command = [
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.excludesFile=/dev/null",
    ]
    completed = subprocess.run(
        [*command, *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def _committed_repo(repo: Path) -> str:
    """Create a git work tree with one tracked file committed.

    :param Path repo: Directory to create.
    :return str: The commit id of HEAD.
    """
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("v1\n")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


def _experiment_running_in(
    tmp_path: Path, trainer_cwd: Path, *, trainer: Path | None = None, n_trials: int = 1
) -> Experiment:
    """Build a persistent experiment whose trainer runs in ``trainer_cwd``.

    :param Path tmp_path: Per-test directory holding the ledger, workdir and trainer.
    :param Path trainer_cwd: Directory the trainer runs in (``execution.cwd``).
    :param Path | None trainer: Trainer script, defaults to one that logs its sampled ``x``.
    :param int n_trials: Trials of the one phase ``p``, defaults to 1.
    :return Experiment: The experiment, not yet run.
    """
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer or write_param_echo_trainer(tmp_path),
        n_trials=n_trials,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(trainer_cwd)),
    )


def _state(experiment: Experiment, config: Path | None = None) -> CodeState | None:
    """Read the trainer's code state the way a launch does.

    :param Experiment experiment: Experiment whose trainer directory is read.
    :param Path | None config: Sweep config left out, defaults to None.
    :return CodeState | None: The state, or ``None`` outside a work tree.
    """
    read = CodeStateReader(experiment, config).read()
    return None if read is None else read[0]


def _recorded_states(experiment: Experiment) -> list[object]:
    """Return the code state each trial of phase ``p`` recorded, in trial order.

    :param Experiment experiment: Experiment that has run.
    :return list[object]: Each trial's recorded attr, ``None`` where it recorded none.
    """
    return [trial.user_attrs.get(CODE_STATE_ATTR) for trial in phase_trials(experiment)]


def _code_check(experiment: Experiment) -> dict[str, object]:
    """Read the published winner's ``code_revision`` check.

    :param Experiment experiment: Experiment that has published a generation.
    :return dict[str, object]: The check record.
    """
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    check = winner_payload(experiment, generation_id)["confound"]["checks"]["code_revision"]
    assert isinstance(check, dict)
    return check


def _grown(experiment: Experiment, n_trials: int) -> Experiment:
    """Return the experiment with phase ``p`` raised to ``n_trials``.

    :param Experiment experiment: The experiment.
    :param int n_trials: The new target.
    :return Experiment: The copy a ``--set phases[p].n_trials=N`` run loads.
    """
    phase = experiment.phases[0].model_copy(update={"n_trials": n_trials})
    return experiment.model_copy(update={"phases": [phase]})


def test_code_state_leaves_the_sweep_config_out_of_both_digests(
    tmp_path: Path, hermetic_git: None
) -> None:
    """Editing or committing only the sweep config keeps the state; source edits and commits move it.

    The config sits in a subdirectory with a space and a glob character in its name, read from
    a trainer cwd in another subdirectory, so the exclusion is literal and repository-wide.
    """
    repo = tmp_path / "repo"
    _committed_repo(repo)
    (repo / "trainer").mkdir()
    (repo / "sweeps").mkdir()
    config = repo / "sweeps" / "depth [a].yaml"
    config.write_text("n_trials: 1\n")
    (repo / "sweeps" / "depth a.yaml").write_text("other: 1\n")
    _git(repo, "add", "sweeps")
    _git(repo, "commit", "-q", "-m", "sweep")
    experiment = _experiment_running_in(tmp_path, repo / "trainer")
    first = _state(experiment, config)
    assert first is not None and first["diff"] is None

    config.write_text("n_trials: 2\n")
    assert _state(experiment, config) == first
    unexcluded = _state(experiment)
    assert unexcluded is not None and unexcluded["diff"] is not None

    _git(repo, "commit", "-q", "-am", "grow n_trials")
    grown = _state(experiment, config)
    assert grown is not None and grown["commit"] != first["commit"]
    assert (grown["tree"], grown["diff"]) == (first["tree"], None)

    # A file whose name the config's would match as a glob is still compared.
    (repo / "sweeps" / "depth a.yaml").write_text("other: 2\n")
    edited = _state(experiment, config)
    assert edited is not None and edited["diff"] is not None
    _git(repo, "commit", "-q", "-am", "edit a sibling")
    sibling = _state(experiment, config)
    assert sibling is not None and sibling["tree"] != first["tree"]

    # A config outside the work tree leaves nothing out.
    outside = tmp_path / "outside.yaml"
    outside.write_text("n_trials: 1\n")
    assert _state(experiment, outside) == _state(experiment)


def test_parallel_code_state_reads_exclude_config_and_overlap_diffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hermetic_git: None
) -> None:
    """Two launches sharing a reader both exclude the tracked config and can diff concurrently."""
    repo = tmp_path / "repo"
    _committed_repo(repo)
    experiment = make_experiment(
        storage="auto", workdir=tmp_path / "runs", execution=ExecutionContext(cwd=str(repo))
    )
    config = write_experiment_config(repo / "sweep.yaml", experiment)
    _git(repo, "add", config.name)
    _git(repo, "commit", "-q", "-m", "sweep")
    config.write_text(config.read_text() + "# edited config\n")
    expected = _state(experiment, config)
    assert expected is not None and expected["diff"] is None

    finding_exclusion = Event()
    peer_ready = Event()
    diffs = Barrier(2)
    lock = Lock()
    original_excluded_path = code_state._excluded_path
    original_git_stdout = code_state._git_stdout

    class ObservedLock:
        def __enter__(self) -> None:
            if lock.locked():
                peer_ready.set()
            lock.acquire()

        def __exit__(self, *_exc: object) -> None:
            lock.release()

    def excluded_path(top: Path, config_file: Path | None) -> str | None:
        finding_exclusion.set()
        assert peer_ready.wait(10)
        return original_excluded_path(top, config_file)

    def git_stdout(cwd: Path, *args: str) -> str | None:
        if args[0] == "diff":
            # The peer either waits for initialization or reaches diff before it finishes.
            peer_ready.set()
            diffs.wait(10)
        return original_git_stdout(cwd, *args)

    monkeypatch.setattr(code_state, "Lock", ObservedLock, raising=False)
    monkeypatch.setattr(code_state, "_excluded_path", excluded_path)
    monkeypatch.setattr(code_state, "_git_stdout", git_stdout)
    reader = CodeStateReader(experiment, config)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(reader.read)
        assert finding_exclusion.wait(10)
        second = workers.submit(reader.read)
        assert first.result(timeout=10) == second.result(timeout=10) == (expected, "")


def test_code_state_ignores_a_repository_inherited_from_a_git_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hermetic_git: None
) -> None:
    """Hook repository variables redirect neither the code state nor fixture provenance."""
    from tests.fixtures.make_ledger_fixtures import git_describe

    trainer_head = _committed_repo(tmp_path / "trainer")
    expected_description = _git(tmp_path / "trainer", "describe", "--tags", "--always", "--dirty")
    experiment = _experiment_running_in(tmp_path, tmp_path / "trainer")
    other = tmp_path / "other"
    _committed_repo(other)
    (other / "tracked.txt").write_text("changed\n")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))

    state = _state(experiment)
    assert state is not None and (state["commit"], state["diff"]) == (trainer_head, None)
    assert git_describe(tmp_path / "trainer") == expected_description


@pytest.mark.parametrize(
    "recorded",
    [
        "a" * 40,
        {"commit": "a" * 40, "tree": "1" * 64},
        {"commit": "abc123", "tree": "1" * 64, "diff": None},
        {"commit": "a" * 40, "tree": "a" * 40, "diff": None},
        {"commit": "a" * 40, "tree": "1" * 64, "diff": "no"},
    ],
)
def test_a_malformed_trial_code_state_reads_as_none(recorded: object) -> None:
    """A code state attr that is not a full commit with SHA-256 digests is not compared, never raised."""
    trial = optuna.trial.create_trial(value=0.5, user_attrs={CODE_STATE_ATTR: recorded})
    assert trial_code_state(trial) is None


@pytest.mark.integration
def test_identical_uncommitted_code_across_reruns_warns_of_nothing(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dirty tree left alone across a top-up is one code state: no warning, no flag, one patch."""
    repo = tmp_path / "repo"
    head = _committed_repo(repo)
    (repo / "tracked.txt").write_text("uncommitted\n")
    experiment = _experiment_running_in(tmp_path, repo)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    validated = invoke_cli(["validate", str(config)]).output
    assert "git work tree: each trial records its commit, and uncommitted changes" in validated
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    capsys.readouterr()

    top_up = ["--set", "phases[p].n_trials=3"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0

    err = capsys.readouterr().err
    assert "trainer code differs" not in err and "code_revision" not in err
    grown = _grown(experiment, 3)
    states = _recorded_states(grown)
    assert len(states) == 3 and states[0] == states[1] == states[2]
    check = _code_check(grown)
    assert check["verdict"] == "ok"
    (state,) = check["detail"]["states"]
    assert (state["commit"], state["trials"]) == (head, [0, 1, 2]) and state["diff"] is not None
    patch_dir = _experiment_dir(experiment) / PATCH_DIRNAME
    (patch,) = patch_dir.iterdir()
    assert patch.name == f"{state['diff']}.patch"
    assert patch.read_text().strip() == _git(repo, "diff", "HEAD")
    assert stat.S_IMODE(patch.stat().st_mode) == 0o600
    assert stat.S_IMODE(patch_dir.stat().st_mode) == 0o700
    shown = invoke_cli(["show-winners", str(config), *top_up]).output
    assert f"# winner code: commit {head} with uncommitted changes {display_path(patch)}\n" in shown
    table = invoke_cli(["status", str(config), *top_up, "--trials"]).output.splitlines()
    header = next(line for line in table if line.split()[:1] == ["trial"])
    assert "code" not in header.split()
    assert not any(line.startswith("  code c") for line in table)


@pytest.mark.integration
def test_an_edit_between_two_trials_warns_at_launch_and_in_the_report_and_status(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tracked file edited after trial 0 makes trial 1 warn at launch; the summary and status name both states."""
    repo = tmp_path / "repo"
    head = _committed_repo(repo)
    # The trainer edits a tracked file of its own work tree, as a person editing code would.
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out")
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        tracked = Path("tracked.txt")
        tracked.write_text(tracked.read_text() + "edited\\n")
        print(f"x={args.x}")
        """,
    )
    experiment = _experiment_running_in(tmp_path, repo, trainer=trainer, n_trials=2)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    first, second = _recorded_states(experiment)
    assert isinstance(first, dict) and isinstance(second, dict)
    assert (first["commit"], first["diff"]) == (head, None)
    assert second["commit"] == head and second["diff"] is not None
    patch_dir = _experiment_dir(experiment) / PATCH_DIRNAME
    patch = patch_dir / f"{second['diff']}.patch"
    assert "+edited" in patch.read_text()
    err = capsys.readouterr().err
    assert (
        "trial 1: trainer code differs from trial 0's: uncommitted changes appeared, saved as "
        f"{display_path(patch)}"
    ) in err
    states = (
        f"commit {head[:12]} (trial 0); commit {head[:12]} with uncommitted changes "
        f"{second['diff'][:12]} (trial 1)"
    )
    assert f"code: trials ran under 2 code states: {states}; patches in" in err
    status = invoke_cli(["status", str(config)]).output
    assert f"# p: trials ran under 2 code states: {states}; patches in" in status
    table = invoke_cli(["status", str(config), "--trials"]).output.splitlines()
    header = next(line for line in table if line.split()[:1] == ["trial"])
    assert header.split()[-1] == "code"
    # The code column is a whole field: a directory line can end in the same two characters.
    rows = {
        fields[-6]: fields[-1]
        for fields in (line.split() for line in table)
        if fields[-1:] in (["c1"], ["c2"])
    }
    assert rows == {"0": "c1", "1": "c2"}
    legend = table.index(f"  code c1: commit {head[:12]}")
    assert table[legend + 1 : legend + 3] == [
        f"  code c2: commit {head[:12]} with uncommitted changes, saved in",
        f"    {display_path(patch)}",
    ]


@pytest.mark.integration
def test_launch_records_trainer_code_after_acquiring_its_lease(
    tmp_path: Path, hermetic_git: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit while getting the lease changes the code that runs and the state recorded for it."""
    repo = tmp_path / "repo"
    _committed_repo(repo)
    trainer = write_constant_trainer(repo, value=1.0)
    _git(repo, "add", trainer.name)
    _git(repo, "commit", "-q", "-m", "trainer")
    experiment = make_experiment(
        storage="auto",
        workdir=tmp_path / "runs",
        trainer=trainer,
        n_trials=2,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(repo)),
    )
    acquire = GpuPool.acquire
    acquisitions = 0

    @contextmanager
    def edit_while_acquiring(
        pool: GpuPool, *, deadline: float | None = None
    ) -> Generator[GpuAssignment, None, None]:
        nonlocal acquisitions
        acquisitions += 1
        if acquisitions == 2:
            write_constant_trainer(repo, value=2.0)
        with acquire(pool, deadline=deadline) as assignment:
            yield assignment

    monkeypatch.setattr(GpuPool, "acquire", edit_while_acquiring)
    run_experiment(experiment)

    assert [trial.value for trial in phase_trials(experiment)] == [1.0, 2.0]
    first, second = _recorded_states(experiment)
    assert isinstance(first, dict) and isinstance(second, dict)
    assert first["commit"] == second["commit"]
    assert first["diff"] is None and second["diff"] is not None
    assert _code_check(experiment)["verdict"] == "heterogeneous"


@pytest.mark.integration
def test_a_new_commit_between_runs_warns_and_flags_the_winner(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Trials ranked across two commits warn at the first new launch and flag ``code_revision`` everywhere."""
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    experiment = _experiment_running_in(
        tmp_path, repo, trainer=write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")')
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    (repo / "tracked.txt").write_text("v2\n")
    _git(repo, "commit", "-q", "-am", "change the trainer")
    second_head = _git(repo, "rev-parse", "HEAD")
    capsys.readouterr()

    top_up = ["--set", "phases[p].n_trials=2"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0

    err = capsys.readouterr().err
    assert (
        f"trial 1: trainer code differs from trial 0's: commit {first_head[:12]} to "
        f"{second_head[:12]}"
    ) in err
    states = f"commit {first_head[:12]} (trial 0); commit {second_head[:12]} (trial 1)"
    assert f"code_revision: ranked trials ran under 2 code states: {states}" in err
    assert "flagged: code_revision\n" in err
    assert f"code: trials ran under 2 code states: {states}\n" in err
    grown = _grown(experiment, 2)
    check = _code_check(grown)
    assert check["verdict"] == "heterogeneous"
    assert [(state["commit"], state["trials"]) for state in check["detail"]["states"]] == [
        (first_head, [0]),
        (second_head, [1]),
    ]
    shown = invoke_cli(["show-winners", str(config), *top_up])
    summary = yaml.safe_load(shown.output.split("=== p ===", 1)[1])["confound"]["code_revision"]
    assert (summary["verdict"], summary["states"], summary["uncommitted"]) == (
        "heterogeneous",
        2,
        0,
    )
    assert states in summary["remedy"]
    assert "set a new `experiment` name" in summary["remedy"]
    assert "patch" not in summary["remedy"]
    # The winner is trial 0, whose code is the first commit, whichever commit the publishing
    # generation started under.
    assert f"# winner code: commit {first_head}\n" in shown.output
    table = invoke_cli(["status", str(config), *top_up, "--trials"]).output
    assert f"  code c1: commit {first_head[:12]}\n  code c2: commit {second_head[:12]}\n" in table


@pytest.mark.integration
def test_a_taken_winner_brings_the_commits_its_interrupted_training_ran_under(
    tmp_path: Path, hermetic_git: None
) -> None:
    """The parent's trial is interrupted under one commit and finishes under the next, which also trains the child's other cell. The child's check counts both commits for the row it took, as the parent's own directory history does."""
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    trainer, launches = write_xy_trainer(tmp_path, hold_x=2.0)
    experiment = parent_child_experiment(
        tmp_path,
        trainer,
        parent={"n_trials": 1, "search_space": {"x": {"type": "categorical", "choices": [2]}}},
        execution=ExecutionContext(cwd=str(repo)),
    )
    with held_run(tmp_path, write_experiment_config(tmp_path / "experiment.yaml", experiment)):
        pass
    (repo / "tracked.txt").write_text("v2\n")
    _git(repo, "commit", "-q", "-am", "change the trainer")
    second_head = _git(repo, "rev-parse", "HEAD")

    winners = run_experiment(experiment)

    assert count_launches(launches) == 1 + 1 + 1
    assert winners["c"].attempt_id == winners["p"].attempt_id
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    check = winner_payload(experiment, generation_id, "c")["confound"]["checks"]["code_revision"]
    assert check["verdict"] == "heterogeneous"
    assert {state["commit"] for state in check["detail"]["states"]} == {first_head, second_head}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("initialized", "reason"),
    [
        (False, "the trainer cwd is not in a git work tree"),
        (True, "the trainer's git work tree has no commit yet"),
    ],
    ids=["no-work-tree", "no-commit"],
)
def test_outside_a_git_work_tree_nothing_is_recorded_or_flagged(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    initialized: bool,
    reason: str,
) -> None:
    """A trainer directory outside any work tree, or in one without a commit yet, records no state, writes no patch and never warns, and ``validate`` says so."""
    plain = tmp_path / "plain"
    plain.mkdir()
    if initialized:
        _git(plain, "init", "-q")
    experiment = _experiment_running_in(tmp_path, plain, n_trials=2)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    validated = invoke_cli(["validate", str(config)]).output
    assert f"not recorded: {reason}" in validated
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    assert _recorded_states(experiment) == [None, None]
    assert not (_experiment_dir(experiment) / PATCH_DIRNAME).exists()
    assert _code_check(experiment) == {
        "verdict": "n/a",
        "reason": "no ranked trial recorded a code state",
    }
    assert "trainer code differs" not in capsys.readouterr().err


@pytest.mark.integration
@pytest.mark.parametrize("n_trials", [2, 1])
def test_an_in_memory_winner_shows_the_commit_its_record_holds(
    tmp_path: Path, hermetic_git: None, monkeypatch: pytest.MonkeyPatch, n_trials: int
) -> None:
    """Under ``storage: null`` no ledger holds the trials, so ``show-winners`` reads the winner's commit from its record's ``code_revision`` check, and when a lone ranked trial leaves that check unrun, it says no ledger was kept instead of blaming git."""
    repo = tmp_path / "repo"
    head = _committed_repo(repo)
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trainer=write_param_echo_trainer(tmp_path),
        n_trials=n_trials,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(repo)),
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shown = invoke_cli(["show-winners", str(config)]).output
    if n_trials == 1:
        assert "# winner code: unknown (storage: null keeps no ledger to read it from)\n" in shown
        return
    (state,) = _code_check(experiment)["detail"]["states"]
    assert state["commit"] == head
    assert f"# winner code: commit {head}\n" in shown


@pytest.mark.integration
def test_a_session_without_git_says_so_and_warns_once_after_a_recorded_trial(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With no git on ``PATH``, ``validate`` names that cause and a top-up warns once that its trials record no code."""
    repo = tmp_path / "repo"
    head = _committed_repo(repo)
    experiment = _experiment_running_in(tmp_path, repo)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    capsys.readouterr()

    # The trainer command is `python ...`, so the session keeps a python and nothing else.
    bare = tmp_path / "bin"
    bare.mkdir()
    (bare / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(bare))
    validated = invoke_cli(["validate", str(config)]).output
    assert "not recorded: no `git` program on PATH" in validated
    top_up = ["--set", "phases[p].n_trials=3"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0

    first, *later = _recorded_states(_grown(experiment, 3))
    assert isinstance(first, dict) and first["commit"] == head and later == [None, None]
    err = capsys.readouterr().err
    warning = (
        "trainer code is not recorded for this run's trials: no `git` program on PATH; "
        f"trial 0 ran under commit {head[:12]}"
    )
    assert err.count(warning) == 1 and "trainer code differs" not in err


@pytest.mark.integration
def test_changed_code_never_refuses_a_resume_or_moves_the_fingerprint(
    tmp_path: Path, hermetic_git: None
) -> None:
    """A top-up under edited trainer code runs, keeps the config fingerprint and records the new state."""
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    experiment = _experiment_running_in(tmp_path, repo)

    def fingerprint() -> object:
        generation_id = published_generation_id(experiment)
        assert generation_id is not None
        path = _generation_reproducibility_path(_experiment_dir(experiment), generation_id)
        return json.loads(path.read_text())["config_fingerprint"]

    run_experiment(experiment)
    first = fingerprint()
    (repo / "tracked.txt").write_text("v2\n")
    experiment = _grown(experiment, 2)
    run_experiment(experiment)
    assert fingerprint() == first
    before, after = _recorded_states(experiment)
    assert isinstance(before, dict) and isinstance(after, dict)
    assert (before["commit"], before["diff"]) == (first_head, None)
    assert after == _state(experiment) and after["diff"] is not None


@pytest.mark.integration
def test_a_commit_that_only_grows_the_tracked_sweep_config_is_not_another_state(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Growing ``n_trials`` in a config the trainer's repository tracks, then committing it, leaves ``code_revision`` ok; a trainer edit still flags."""
    repo = tmp_path / "repo"
    _committed_repo(repo)
    experiment = _experiment_running_in(
        tmp_path, repo, trainer=write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")')
    )
    (repo / "sweeps").mkdir()
    config = write_experiment_config(repo / "sweeps" / "my sweep.yaml", experiment)
    _git(repo, "add", "sweeps")
    _git(repo, "commit", "-q", "-m", "add the sweep")
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    grown = _grown(experiment, 2)
    write_experiment_config(config, grown)
    _git(repo, "commit", "-q", "-am", "grow n_trials")
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    err = capsys.readouterr().err
    assert "code_revision" not in err and "trainer code differs" not in err
    check = _code_check(grown)
    assert check["verdict"] == "ok"
    (state,) = check["detail"]["states"]
    assert state["trials"] == [0, 1] and state["diff"] is None
    first, second = _recorded_states(grown)
    assert isinstance(first, dict) and isinstance(second, dict)
    assert first["commit"] != second["commit"] and first["tree"] == second["tree"]

    (repo / "tracked.txt").write_text("v2\n")
    top_up = ["--set", "phases[p].n_trials=3"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0
    assert "flagged: code_revision\n" in capsys.readouterr().err


@pytest.mark.integration
def test_ranked_rerun_discloses_prior_training_in_its_directory(
    tmp_path: Path, hermetic_git: None
) -> None:
    """Every attempt in a ranked rerun's chain contributes its code state, including an attempt stopped before launch."""
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    marker = tmp_path / "first-ready"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
import os, time
from pathlib import Path

checkpoint = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "checkpoint"
marker = Path({str(marker)!r})
if not marker.exists():
    checkpoint.write_text("first attempt trained")
    marker.touch()
    time.sleep(60)
print("x=0.7" if checkpoint.is_file() else "x=0.9")
""",
    )
    experiment = _experiment_running_in(tmp_path, repo, trainer=trainer, n_trials=2)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    with runner_once(config, marker):
        pass

    (repo / "tracked.txt").write_text("v2\n")
    _git(repo, "commit", "-q", "-am", "allocate a rerun")
    allocated_head = _git(repo, "rev-parse", "HEAD")
    # This runner persists the rerun's directory and allocated lifecycle, then stops at launch.
    program = """
import os, signal, sys
from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
from phasesweep.engine import phase

def interrupt_launch(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

phase.launch_trial = interrupt_launch
run_experiment(load_experiment(sys.argv[1]))
"""
    runner = subprocess.run(
        [sys.executable, "-c", program, str(config)], capture_output=True, timeout=15, check=False
    )
    assert runner.returncode == -signal.SIGKILL, runner.stderr.decode()
    (repo / "tracked.txt").write_text("v3\n")
    _git(repo, "commit", "-q", "-am", "resume the trainer")
    final_head = _git(repo, "rev-parse", "HEAD")

    winner = run_experiment(experiment)["p"]
    _first, allocated, rerun, peer = phase_trials(experiment)
    assert rerun.user_attrs[RERUN_OF_ATTR] == allocated.number
    assert winner.metric == 0.7 and winner.trial_number == rerun.number
    check = _code_check(experiment)
    assert check["verdict"] == "heterogeneous"
    assert [(state["commit"], state["trials"]) for state in check["detail"]["states"]] == [
        (first_head, [rerun.number]),
        (allocated_head, [rerun.number]),
        (final_head, [rerun.number, peer.number]),
    ]
