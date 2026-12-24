"""The trainer code state each trial records at launch, its patches, and the warnings it drives."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric
from phasesweep.engine.code_state import PATCH_DIRNAME
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import CODE_STATE_ATTR, RERUN_OF_ATTR
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.runtime.gpu import GpuAssignment, GpuPool
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    phase_trials,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
    write_trainer,
    write_trial_zero_trainer,
)
from tests.ledger_fixtures import (
    published_generation_id,
    winner_payload,
)
from tests.recovery_helpers import runner_once

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _hermetic_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setenv("COLUMNS", "500")


def _git(repo: Path, *args: str) -> str:
    """Run git in a scratch repository with a fixed identity, no signing and no global excludes.

    :param Path repo: Directory to run in.
    :param str args: Git subcommand and arguments.
    :raises subprocess.CalledProcessError: git exits nonzero.
    :return str: Stripped standard output.
    """
    options = ("user.name=t", "user.email=t@t", "commit.gpgsign=false")
    command = ["git", *(word for option in options for word in ("-c", option)), *args]
    completed = subprocess.run(command, cwd=repo, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def _commit(repo: Path, text: str) -> str:
    """Write ``text`` to the repository's tracked file, creating the repository first, and commit it.

    :param Path repo: Repository directory.
    :param str text: New content of ``tracked.txt``.
    :return str: The new commit id.
    """
    if not repo.exists():
        repo.mkdir()
        _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text(text)
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", text)
    return _git(repo, "rev-parse", "HEAD")


def _experiment(
    tmp_path: Path,
    trainer_cwd: Path,
    *,
    trainer: Path | None = None,
    n_trials: int = 1,
    metric: Metric | None = None,
) -> Experiment:
    """Build a persistent experiment whose trainer runs in ``trainer_cwd``.

    :param Path tmp_path: Per-test directory holding the ledger, workdir and trainer.
    :param Path trainer_cwd: Directory the trainer runs in (``execution.cwd``).
    :param Path | None trainer: Trainer script, defaults to one that logs its sampled ``x``.
    :param int n_trials: Trials of the one phase ``p``, defaults to 1.
    :param Metric | None metric: The metric, defaults to the last ``x`` printed.
    :return Experiment: The experiment, not yet run.
    """
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer or write_param_echo_trainer(tmp_path),
        n_trials=n_trials,
        metric=metric,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(trainer_cwd)),
    )


def _code_check(experiment: Experiment) -> tuple[object, list[tuple[object, object, bool]]]:
    """Return the published winner's ``code_revision`` verdict and its code states.

    :param Experiment experiment: Experiment that has published a generation.
    :return tuple[object, list[tuple[object, object, bool]]]: The verdict, and each state's
        commit, trials and whether it had uncommitted changes.
    """
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    check = winner_payload(experiment, generation_id)["confound"]["checks"]["code_revision"]
    states = check["detail"]["states"] if "detail" in check else []
    return check["verdict"], [
        (state["commit"], state["trials"], state["diff"] is not None) for state in states
    ]


def test_uncommitted_code_left_alone_is_one_state_whose_patch_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dirty tree left alone across a top-up warns of nothing, and its diff is saved once for the owner alone."""
    repo = tmp_path / "repo"
    head = _commit(repo, "v1\n")
    (repo / "tracked.txt").write_text("uncommitted\n")
    config = write_experiment_config(tmp_path / "experiment.yaml", _experiment(tmp_path, repo))
    grown = _experiment(tmp_path, repo, n_trials=3)

    for top_up in ([], ["--set", "phases[p].n_trials=3"]):
        assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0

    err = capsys.readouterr().err
    assert "trainer code differs" not in err and "code_revision" not in err
    assert _code_check(grown) == ("ok", [(head, [0, 1, 2], True)])
    (patch,) = (_experiment_dir(grown) / PATCH_DIRNAME).iterdir()
    assert patch.read_text().strip() == _git(repo, "diff", "HEAD")
    assert patch.stat().st_mode & 0o777 == 0o600


def test_a_new_commit_between_runs_warns_and_flags_the_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Trials ranked across two commits warn at the first new launch and flag the result, and the winner is shown with the commit that trained it."""
    repo = tmp_path / "repo"
    first = _commit(repo, "v1\n")
    trainer = write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")')
    config = write_experiment_config(
        tmp_path / "experiment.yaml", _experiment(tmp_path, repo, trainer=trainer)
    )
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    second = _commit(repo, "v2\n")
    capsys.readouterr()

    top_up = ["--set", "phases[p].n_trials=2"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0

    err = capsys.readouterr().err
    assert f"trainer code differs from trial 0's: commit {first[:12]} to {second[:12]}" in err
    assert "flagged: code_revision\n" in err
    grown = _experiment(tmp_path, repo, trainer=trainer, n_trials=2)
    assert _code_check(grown) == ("heterogeneous", [(first, [0], False), (second, [1], False)])
    shown = invoke_cli(["show-winners", str(config), *top_up]).output
    assert f"# winner code: commit {first}\n" in shown


def test_launch_records_trainer_code_after_acquiring_its_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit made while a trial waits for its GPU changes the code that runs and the state recorded for it."""
    repo = tmp_path / "repo"
    _commit(repo, "v1\n")
    trainer = write_constant_trainer(repo, value=1.0)
    _git(repo, "add", trainer.name)
    head = _commit(repo, "v2\n")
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
    assert _code_check(experiment) == ("heterogeneous", [(head, [0], False), (head, [1], True)])


def test_outside_a_git_work_tree_nothing_is_recorded_or_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A trainer directory outside any work tree runs without a recorded state, a patch or a warning."""
    plain = tmp_path / "plain"
    plain.mkdir()
    experiment = _experiment(tmp_path, plain, n_trials=2)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    assert [trial.user_attrs.get(CODE_STATE_ATTR) for trial in phase_trials(experiment)] == [
        None,
        None,
    ]
    assert not (_experiment_dir(experiment) / PATCH_DIRNAME).exists()
    assert _code_check(experiment) == ("n/a", [])
    assert "trainer code" not in capsys.readouterr().err


def test_a_commit_that_only_grows_the_tracked_sweep_config_is_not_another_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Growing ``n_trials`` in a config the trainer's repository tracks, then committing it, leaves ``code_revision`` ok; a trainer edit still flags."""
    repo = tmp_path / "repo"
    _commit(repo, "v1\n")
    trainer = write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")')
    (repo / "sweeps").mkdir()
    config = write_experiment_config(
        repo / "sweeps" / "my sweep.yaml", _experiment(tmp_path, repo, trainer=trainer)
    )
    _git(repo, "add", "sweeps")
    _git(repo, "commit", "-q", "-m", "add the sweep")
    first = _git(repo, "rev-parse", "HEAD")
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    grown = _experiment(tmp_path, repo, trainer=trainer, n_trials=2)
    write_experiment_config(config, grown)
    _git(repo, "commit", "-q", "-am", "grow n_trials")
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    err = capsys.readouterr().err
    assert "code_revision" not in err and "trainer code differs" not in err
    assert _code_check(grown) == ("ok", [(first, [0, 1], False)])

    (repo / "tracked.txt").write_text("v2\n")
    top_up = ["--set", "phases[p].n_trials=3"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0
    assert "flagged: code_revision\n" in capsys.readouterr().err


def test_ranked_rerun_discloses_prior_training_in_its_directory(tmp_path: Path) -> None:
    """A rerun that resumes a checkpoint trained under an earlier commit is ranked under both commits."""
    repo = tmp_path / "repo"
    first = _commit(repo, "v1\n")
    ready = tmp_path / "first-ready"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, time
        from pathlib import Path
        checkpoint = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "checkpoint"
        ready = Path({str(ready)!r})
        if not ready.exists():
            checkpoint.write_text("first attempt trained")
            ready.touch()
            time.sleep(60)
        print("x=0.7" if checkpoint.is_file() else "x=0.9")
        """,
    )
    experiment = _experiment(tmp_path, repo, trainer=trainer, n_trials=2)
    with runner_once(
        write_experiment_config(tmp_path / "experiment.yaml", experiment), ready, stop=signal.SIGINT
    ):
        pass
    second = _commit(repo, "v2\n")

    winner = run_experiment(experiment)["p"]

    stopped, rerun, peer = phase_trials(experiment)
    assert rerun.user_attrs[RERUN_OF_ATTR] == stopped.number
    assert (winner.metric, winner.trial_number) == (0.7, rerun.number)
    assert _code_check(experiment) == (
        "heterogeneous",
        [(first, [rerun.number], False), (second, [rerun.number, peer.number], False)],
    )


@pytest.mark.parametrize(
    ("git", "edited", "metric"),
    [
        (True, None, 0.005),
        (True, "untracked module", 0.9),
        (True, "trainer script", 0.009),
        (False, None, 0.005),
        (False, "trainer script", 0.009),
    ],
)
def test_a_minimum_reaches_an_interrupted_attempt_only_while_the_code_is_unchanged(
    tmp_path: Path, git: bool, edited: str | None, metric: float
) -> None:
    """A trial stopped after it printed its best loss keeps it, inside a git work tree and outside one; once a module git does not track or the script the command names has changed, the rerun is scored alone. A changed reading of the kept logs follows the same rule."""
    repo, ready = tmp_path / "repo", tmp_path / "first-ready"
    if git:
        _commit(repo, "v1\n")
    else:
        repo.mkdir()
    scale = repo / "scale.py"
    scale.write_text("SCALE = 0.01\n")
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import time
        from pathlib import Path
        exec(Path("scale.py").read_text())
        ready = Path({str(ready)!r})
        if not ready.exists():
            print(f"x={{0.5 * SCALE}}", flush=True)
            ready.touch()
            time.sleep(60)
        print(f"x={{0.9 * SCALE}}")
        """,
    )

    def experiment(pattern: str) -> Experiment:
        extractor = LogRegexExtractor(type="log_regex", pattern=pattern, select="min")
        return _experiment(tmp_path, repo, trainer=trainer, metric=Metric(extractor=extractor))

    config = write_experiment_config(
        tmp_path / "experiment.yaml", experiment(r"x=(?P<value>[0-9.]+)")
    )
    with runner_once(config, ready, stop=signal.SIGINT):
        pass
    if edited == "untracked module":
        scale.write_text("SCALE = 1\n")
    elif edited is not None:
        trainer.write_text(trainer.read_text() + "# corrected\n")

    assert run_experiment(experiment(r"x=(?P<value>[0-9.]+)"))["p"].metric == pytest.approx(metric)
    # A changed pattern reads the kept logs again; training would fail without the script.
    trainer.unlink()
    reread = experiment(r"x=(?P<value>\S+)")
    assert run_experiment(reread)["p"].metric == pytest.approx(metric)
