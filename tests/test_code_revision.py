"""The trainer's git revision recorded in each generation's reproducibility record."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_reproducibility_path,
)
from phasesweep.engine.provenance import (
    CodeRevision,
    _code_revision,
)
from phasesweep.engine.state import (
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
)
from phasesweep.formats import REPRODUCIBILITY_SCHEMA_VERSION
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    phase_trials,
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


def _git(repo: Path, *args: str) -> str:
    """Run git in a scratch repository with a fixed identity and no signing.

    :param Path repo: Directory to run in.
    :param str args: Git subcommand and arguments.
    :raises subprocess.CalledProcessError: git exits nonzero.
    :return str: Stripped standard output.
    """
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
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


def _experiment_running_in(tmp_path: Path, trainer_cwd: Path) -> Experiment:
    """Build a persistent one-trial experiment whose trainer runs in ``trainer_cwd``.

    :param Path tmp_path: Per-test directory holding the ledger, workdir and trainer.
    :param Path trainer_cwd: Directory the trainer runs in (``execution.cwd``).
    :return Experiment: The experiment, not yet run.
    """
    return make_experiment(
        persistent=tmp_path,
        trainer=write_param_echo_trainer(tmp_path),
        n_trials=1,
        fixed_overrides={"batch_size": 8},
        execution=ExecutionContext(cwd=str(trainer_cwd)),
    )


def _published_record(experiment: Experiment) -> dict[str, object]:
    """Read the published generation's ``reproducibility.json``.

    :param Experiment experiment: Experiment that has published a generation.
    :return dict[str, object]: The parsed record.
    """
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    path = _generation_reproducibility_path(_experiment_dir(experiment), generation_id)
    return json.loads(path.read_text())


def _commit_and_dirty(revision: CodeRevision | None) -> tuple[str, bool] | None:
    """Return a recorded revision's commit and dirty flag, dropping its tree digest.

    :param CodeRevision | None revision: A revision from :func:`_code_revision`.
    :return tuple[str, bool] | None: Its commit and dirty flag, or ``None`` for no revision.
    """
    return None if revision is None else (revision["commit"], revision["dirty"])


def test_code_revision_leaves_the_sweep_config_out_of_tree_and_dirty(
    tmp_path: Path, hermetic_git: None
) -> None:
    """Editing or committing only the sweep config keeps the tree and dirty flag; source edits move them.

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
    trainer = repo / "trainer"
    first = _code_revision(trainer, config)
    assert first is not None and first["dirty"] is False

    config.write_text("n_trials: 2\n")
    assert _code_revision(trainer, config) == first
    assert _commit_and_dirty(_code_revision(trainer)) == (first["commit"], True)

    _git(repo, "commit", "-q", "-am", "grow n_trials")
    grown = _code_revision(trainer, config)
    assert grown is not None and grown["commit"] != first["commit"]
    assert (grown["tree"], grown["dirty"]) == (first["tree"], False)

    # A file whose name the config's would match as a glob is still compared.
    (repo / "sweeps" / "depth a.yaml").write_text("other: 2\n")
    assert _commit_and_dirty(_code_revision(trainer, config)) == (grown["commit"], True)
    _git(repo, "commit", "-q", "-am", "edit a sibling")
    sibling = _code_revision(trainer, config)
    assert sibling is not None and sibling["tree"] != first["tree"]

    # A config outside the work tree leaves nothing out.
    outside = tmp_path / "outside.yaml"
    outside.write_text("n_trials: 1\n")
    assert _code_revision(trainer, outside) == _code_revision(trainer)


def test_code_revision_ignores_a_repository_inherited_from_a_git_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hermetic_git: None
) -> None:
    """Hook repository variables redirect neither generation nor fixture provenance."""
    from tests.fixtures.make_ledger_fixtures import _git_describe

    trainer_head = _committed_repo(tmp_path / "trainer")
    expected_description = _git(tmp_path / "trainer", "describe", "--tags", "--always", "--dirty")
    other = tmp_path / "other"
    _committed_repo(other)
    (other / "tracked.txt").write_text("changed\n")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))

    assert _commit_and_dirty(_code_revision(tmp_path / "trainer")) == (trainer_head, False)
    assert _git_describe(tmp_path / "trainer") == expected_description


@pytest.mark.integration
def test_generation_records_the_trainer_cwd_git_revision_without_comparing_it(
    tmp_path: Path, hermetic_git: None
) -> None:
    """Each generation records its own trainer-cwd revision, and a changed revision never refuses a resume."""
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    experiment = _experiment_running_in(tmp_path, repo)

    run_experiment(experiment)
    first = _published_record(experiment)
    assert first["code_revision"] == _code_revision(repo)
    assert _commit_and_dirty(_code_revision(repo)) == (first_head, False)
    assert first["schema_version"] == REPRODUCIBILITY_SCHEMA_VERSION

    # Tracked changes mark the next generation dirty without refusing the resume.
    (repo / "tracked.txt").write_text("v2\n")
    phase = experiment.phases[0].model_copy(update={"n_trials": 2})
    experiment = experiment.model_copy(update={"phases": [phase]})
    run_experiment(experiment)
    second = _published_record(experiment)
    assert second["generation_id"] != first["generation_id"]
    assert second["code_revision"] == _code_revision(repo)
    assert _commit_and_dirty(_code_revision(repo)) == (first_head, True)
    assert second["config_fingerprint"] == first["config_fingerprint"]

    # A new commit moves the recorded revision; the study fingerprint stays put.
    _git(repo, "commit", "-q", "-am", "docs only")
    second_head = _git(repo, "rev-parse", "HEAD")
    phase = experiment.phases[0].model_copy(update={"n_trials": 3})
    experiment = experiment.model_copy(update={"phases": [phase]})
    run_experiment(experiment)
    third = _published_record(experiment)
    assert third["code_revision"] == _code_revision(repo)
    assert _commit_and_dirty(_code_revision(repo)) == (second_head, False)
    assert third["config_fingerprint"] == first["config_fingerprint"]


@pytest.mark.integration
def test_a_commit_that_only_grows_the_tracked_sweep_config_is_not_another_revision(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Growing ``n_trials`` in a config the trainer's repository tracks, then committing it, leaves ``code_revision`` ok; a trainer edit still flags."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    repo = tmp_path / "repo"
    _committed_repo(repo)
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")'),
        n_trials=1,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(repo)),
    )
    (repo / "sweeps").mkdir()
    config = write_experiment_config(repo / "sweeps" / "my sweep.yaml", experiment)
    _git(repo, "add", "sweeps")
    _git(repo, "commit", "-q", "-m", "add the sweep")
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    grown = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    write_experiment_config(config, grown)
    _git(repo, "commit", "-q", "-am", "grow n_trials")
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    assert "code_revision" not in capsys.readouterr().err
    generation_id = published_generation_id(grown)
    assert generation_id is not None
    check = winner_payload(grown, generation_id)["confound"]["checks"]["code_revision"]
    assert check["verdict"] == "ok"
    first, second = check["detail"]["generations"]
    assert first["commit"] != second["commit"]
    assert (first["tree"], first["dirty"]) == (second["tree"], False)

    (repo / "tracked.txt").write_text("v2\n")
    top_up = ["--set", "phases[p].n_trials=3"]
    assert invoke_cli_boundary(["run", str(config), *top_up], monkeypatch) == 0
    assert "flagged: code_revision\n" in capsys.readouterr().err


@pytest.mark.integration
def test_a_top_up_under_another_commit_is_disclosed_on_the_winner(
    tmp_path: Path,
    hermetic_git: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Trials ranked across two commits flag ``code_revision`` in the winner, the run summary and ``show-winners``."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")'),
        n_trials=1,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(repo)),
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
        "code_revision: ranked trials span 2 generations with 2 distinct trainer revisions "
        f"whose code may differ: {first_head[:12]} (trial 0), {second_head[:12]} (trial 1)"
    ) in err
    assert "flagged: code_revision\n" in err
    experiment = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    check = winner_payload(experiment, generation_id)["confound"]["checks"]["code_revision"]
    assert check["verdict"] == "heterogeneous"
    assert [(entry["commit"], entry["trials"]) for entry in check["detail"]["generations"]] == [
        (first_head, [0]),
        (second_head, [1]),
    ]
    shown = invoke_cli(["show-winners", str(config), *top_up])
    summary = yaml.safe_load(shown.output.split("=== p ===", 1)[1])["confound"]["code_revision"]
    assert summary["verdict"] == "heterogeneous"
    assert (summary["generations"], summary["trees"], summary["dirty"]) == (2, 2, 0)
    assert "rename" not in summary["remedy"] and "retrain" not in summary["remedy"]


@pytest.mark.integration
def test_ranked_rerun_discloses_prior_training_in_its_directory(
    tmp_path: Path, hermetic_git: None
) -> None:
    """Every generation in a ranked rerun's chain is disclosed as one that may have trained in its directory, including an attempt stopped before launch."""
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
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        gpu_policy="none",
        execution=ExecutionContext(cwd=str(repo)),
    )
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
    first, allocated, rerun, peer = phase_trials(experiment)
    assert rerun.user_attrs[RERUN_OF_ATTR] == allocated.number
    assert winner.metric == 0.7 and winner.trial_number == rerun.number
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    check = winner_payload(experiment, generation_id)["confound"]["checks"]["code_revision"]
    assert check["verdict"] == "heterogeneous"
    assert [
        (entry["generation_id"], entry["commit"], entry["trials"])
        for entry in check["detail"]["generations"]
    ] == [
        (first.user_attrs[GENERATION_ID_ATTR], first_head, [rerun.number]),
        (allocated.user_attrs[GENERATION_ID_ATTR], allocated_head, [rerun.number]),
        (generation_id, final_head, [rerun.number, peer.number]),
    ]
