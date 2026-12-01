"""The trainer's git revision recorded in each generation's reproducibility record."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
import yaml
from click.testing import CliRunner

from phasesweep import run_experiment
from phasesweep.cli import cli
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import WinnerIntegrityError
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
    _generation_reproducibility_path,
    _generation_summary_path,
    _last_successful_generation_path,
)
from phasesweep.engine.provenance import (
    CodeRevision,
    _code_revision,
    _load_generation_code_revision,
    _load_generation_experiment,
)
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.selection import _ranked_code_revisions, _ranked_revision_sources
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.errors import format_mismatch
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.formats import REPRODUCIBILITY_SCHEMA_VERSION
from phasesweep.mcp.runs import RunStore
from tests.conftest import (
    invoke_cli_boundary,
    make_experiment,
    phase_trials,
    write_experiment_config,
    write_param_echo_trainer,
    write_trainer,
    write_trial_zero_trainer,
)
from tests.experiments import project_directory, write_anchored_config
from tests.ledger_fixtures import (
    golden_publication,
    published_generation_id,
    reanchor_summary_pointer,
    winner_payload,
)
from tests.mcp_helpers import claim_runner_handle, runner_argv, runner_main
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


def test_code_revision_reports_commit_and_whether_tracked_files_changed(
    tmp_path: Path, hermetic_git: None
) -> None:
    """A clean tree is not dirty; a modified tracked file is; an untracked file is ignored."""
    repo = tmp_path / "repo"
    head = _committed_repo(repo)
    assert len(head) == 40

    clean = _code_revision(repo)
    assert _commit_and_dirty(clean) == (head, False)

    (repo / "untracked.txt").write_text("new\n")
    assert _code_revision(repo) == clean

    (repo / "tracked.txt").write_text("v2\n")
    assert _commit_and_dirty(_code_revision(repo)) == (head, True)

    # A subdirectory of the work tree resolves to the same repository and its whole tree.
    (repo / "sub").mkdir()
    below = _code_revision(repo / "sub")
    assert clean is not None and below is not None
    assert (below["commit"], below["tree"], below["dirty"]) == (head, clean["tree"], True)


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


def test_code_revision_is_unchanged_by_an_untracked_or_ignored_config(
    tmp_path: Path, hermetic_git: None
) -> None:
    """A config git does not track is in neither the tree nor the dirty check, so editing it changes nothing."""
    repo = tmp_path / "repo"
    _committed_repo(repo)
    (repo / ".gitignore").write_text("ignored.yaml\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "ignore")
    for name in ("untracked.yaml", "ignored.yaml"):
        config = repo / name
        config.write_text("n_trials: 1\n")
        before = _code_revision(repo, config)
        assert before is not None and before["dirty"] is False
        config.write_text("n_trials: 2\n")
        assert _code_revision(repo, config) == before == _code_revision(repo)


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


def test_code_revision_is_none_when_git_cannot_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hermetic_git: None
) -> None:
    """Outside a work tree, before the first commit, without git, or past the timeout: ``None``."""
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _code_revision(plain) is None
    assert _code_revision(tmp_path / "missing") is None

    unborn = tmp_path / "unborn"
    unborn.mkdir()
    _git(unborn, "init", "-q")
    assert _code_revision(unborn) is None

    repo = tmp_path / "repo"
    _committed_repo(repo)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(tmp_path / "no-git-here"))
        assert _code_revision(repo) is None

    def time_out(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="git", timeout=10)

    monkeypatch.setattr(subprocess, "run", time_out)
    assert _code_revision(repo) is None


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
def test_generation_records_no_revision_for_a_trainer_cwd_outside_git(
    tmp_path: Path, hermetic_git: None
) -> None:
    """The record keeps the key, as ``null``, when the trainer cwd is not in a git work tree."""
    plain = tmp_path / "plain"
    plain.mkdir()
    experiment = _experiment_running_in(tmp_path, plain)

    run_experiment(experiment)
    record = _published_record(experiment)
    assert "code_revision" in record
    assert record["code_revision"] is None


@pytest.mark.integration
@pytest.mark.parametrize("state", ["clean", "dirty", "outside-git"])
def test_show_winners_names_the_code_revision_of_the_publishing_generation(
    tmp_path: Path, hermetic_git: None, state: str
) -> None:
    """The publication revision is the publishing generation's, not the checkout's today."""
    cwd = tmp_path / "repo"
    if state == "outside-git":
        cwd.mkdir()
        head = None
    else:
        head = _committed_repo(cwd)
    if state == "dirty":
        (cwd / "tracked.txt").write_text("v2\n")
    experiment = _experiment_running_in(tmp_path, cwd)
    run_experiment(experiment)
    config_path = tmp_path / "experiment.yaml"
    write_experiment_config(config_path, experiment)

    # A later commit must not change what an earlier generation reports.
    if head is not None:
        (cwd / "tracked.txt").write_text("v3\n")
        _git(cwd, "commit", "-q", "-am", "later")

    result = CliRunner().invoke(cli, ["show-winners", str(config_path)])
    assert result.exit_code == 0, result.output
    expected = {
        "clean": f"# publication code revision: {head}\n",
        "dirty": f"# publication code revision: {head} (dirty)\n",
        "outside-git": (
            "# publication code revision: unknown (not a git work tree or git unavailable)\n"
        ),
    }[state]
    assert expected in result.output
    assert result.output.index(expected) < result.output.index("=== p ===")
    assert "winner trial from generation" not in result.output


def _carried_winner_study(tmp_path: Path) -> tuple[Path, Experiment, str, str, str, str]:
    """Run two generations whose second publishes a winner carried from the first.

    :param Path tmp_path: Per-test directory holding the ledger, workdir, trainer and repository.
    :return tuple[Path, Experiment, str, str, str, str]: The config path, the experiment, the
        first and second generation ids, and the git commit each generation ran under.
    """
    repo = tmp_path / "repo"
    first_head = _committed_repo(repo)
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trial_zero_trainer(tmp_path, otherwise='print("x=9.0")'),
        n_trials=1,
        execution=ExecutionContext(cwd=str(repo)),
    )
    run_experiment(experiment)
    first_generation = published_generation_id(experiment)

    (repo / "tracked.txt").write_text("v2\n")
    _git(repo, "commit", "-q", "-am", "change the trainer")
    second_head = _git(repo, "rev-parse", "HEAD")
    phase = experiment.phases[0].model_copy(update={"n_trials": 2})
    experiment = experiment.model_copy(update={"phases": [phase]})
    run_experiment(experiment)
    second_generation = published_generation_id(experiment)
    assert first_generation is not None and second_generation is not None
    assert second_generation != first_generation
    config_path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    return config_path, experiment, first_generation, second_generation, first_head, second_head


def test_a_ranked_generation_without_a_readable_record_reads_as_unreadable(
    tmp_path: Path,
) -> None:
    """Selection never raises over a missing or damaged generation record; it reports ``unreadable``."""
    experiment = make_experiment(persistent=tmp_path, trainer=tmp_path / "trainer.py")
    study = optuna.create_study()
    for number in range(2):
        study.add_trial(
            optuna.trial.create_trial(
                value=0.5,
                params={"x": number},
                distributions={"x": optuna.distributions.IntDistribution(0, 9)},
                user_attrs={GENERATION_ID_ATTR: f"missing-{number}"},
            )
        )
    trials = study.get_trials(deepcopy=False)

    assert _ranked_code_revisions(experiment, trials, sources={}) == {
        "missing-0": "unreadable",
        "missing-1": "unreadable",
    }
    assert _ranked_code_revisions(experiment, trials[:1], sources={}) == {}


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        pytest.param(
            lambda text: text.replace(
                f'"schema_version": {REPRODUCIBILITY_SCHEMA_VERSION}', '"schema_version": 1', 1
            ),
            f"the record {format_mismatch(1, REPRODUCIBILITY_SCHEMA_VERSION)}",
            id="another-format",
        ),
        pytest.param(
            lambda text: text.replace("{", '{"code_revision": null, ', 1),
            "duplicate JSON key 'code_revision'",
            id="duplicate-key",
        ),
        pytest.param(
            lambda text: text.replace("{", '{"extra": NaN, ', 1),
            "non-standard JSON constant 'NaN'",
            id="nan",
        ),
    ],
)
def test_every_reproducibility_reader_refuses_a_record_another_one_refuses(
    tmp_path: Path, edit: Callable[[str], str], reason: str
) -> None:
    """Publication validation, the snapshot loader and the revision reader all refuse a reproducibility record that is not strict JSON or holds another format, even with its manifest hash updated."""
    experiment, generation_id = golden_publication(tmp_path)
    root = _experiment_dir(experiment)
    record = _generation_reproducibility_path(root, generation_id)
    record.write_text(edit(record.read_text()))
    summary_path = _generation_summary_path(experiment, generation_id)
    summary = yaml.safe_load(summary_path.read_text())
    entry = next(item for item in summary["artifacts"] if item.get("kind") == "reproducibility")
    entry["sha256"] = hashlib.sha256(record.read_bytes()).hexdigest()
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    reanchor_summary_pointer(_last_successful_generation_path(experiment), summary_path)

    pointer = _resolve_publication_pointer(experiment)

    assert pointer.state == "failed"
    assert f"reproducibility artifact cannot be read ({reason})" in str(pointer.error)
    for reader in (_load_generation_experiment, _load_generation_code_revision):
        with pytest.raises(WinnerIntegrityError, match=re.escape(reason)):
            reader(root, generation_id)


def test_ranked_revision_sources_read_every_generation_in_the_rerun_chain(tmp_path: Path) -> None:
    """Each ancestor in a ranked trial's rerun chain that recorded its directory and a generation adds that generation, oldest first; one that recorded no directory adds none."""
    directory = str(tmp_path / "trial_00000__opener")
    failed = optuna.trial.TrialState.FAIL
    study = optuna.create_study()
    study.add_trial(
        optuna.trial.create_trial(
            state=failed,
            user_attrs={
                GENERATION_ID_ATTR: "opener",
                ATTEMPT_ID_ATTR: "opener",
                TRIAL_DIR_ATTR: directory,
            },
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            state=failed, user_attrs={GENERATION_ID_ATTR: "no-directory", RERUN_OF_ATTR: 0}
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            state=failed,
            user_attrs={
                GENERATION_ID_ATTR: "rerun",
                ATTEMPT_ID_ATTR: "rerun",
                RERUN_OF_ATTR: 1,
                TRIAL_DIR_ATTR: directory,
            },
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            value=0.5,
            user_attrs={
                GENERATION_ID_ATTR: "final",
                ATTEMPT_ID_ATTR: "final",
                RERUN_OF_ATTR: 2,
                TRIAL_DIR_ATTR: directory,
            },
        )
    )
    study.add_trial(optuna.trial.create_trial(value=0.6))
    trials = study.get_trials(deepcopy=False)

    assert _ranked_revision_sources(study, trials, trials[3:]) == {3: ["opener", "rerun"]}


@pytest.mark.integration
def test_ranked_revision_sources_include_sibling_checkpoint_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selection records the revision that produced a checkpoint in a sibling reading study."""
    stage = tmp_path / "stage"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        import os
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--x", type=int)
        args, _ = ap.parse_known_args()
        checkpoint = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "checkpoint"
        stage = Path({str(stage)!r}).read_text()
        if stage == "1" and args.x == 2:
            print("first=0.9")
            print("second=0.9")
        elif stage == "2" and args.x == 1:
            checkpoint.write_text("sibling checkpoint")
            print("second=0.1")
        elif stage == "3" and args.x == 1:
            assert checkpoint.read_text() == "sibling checkpoint"
            print("first=0.2")
        """,
    )
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    # Returning to the first reading adopts the sibling's retry, which that reading cannot
    # measure, so a fourth trial retries the cell from the sibling's checkpoint.
    for revision, key, target, expected in (
        ("1", "first", 2, 0.9),
        ("2", "second", 3, 0.1),
        ("3", "first", 4, 0.2),
    ):
        stage.write_text(revision)
        with monkeypatch.context() as patch:
            patch.setattr(
                "phasesweep.engine.provenance._code_revision",
                lambda *_, commit=revision: {
                    "commit": commit * 40,
                    "tree": commit * 64,
                    "dirty": False,
                },
            )
            experiment = make_experiment(
                persistent=tmp_path,
                trainer=trainer,
                metric=Metric(
                    extractor=LogRegexExtractor(
                        type="log_regex", pattern=key + r"=(?P<value>[0-9.]+)"
                    )
                ),
                phases=[phase.model_copy(update={"n_trials": target})],
            )
            winner = run_experiment(experiment)["p"]
        assert winner.metric == expected

    assert winner.confound is not None
    check = winner.confound["checks"]["code_revision"]
    assert check["verdict"] == "heterogeneous"
    assert [entry["commit"] for entry in check["detail"]["generations"]] == [
        "1" * 40,
        "2" * 40,
        "3" * 40,
    ]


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
def test_an_mcp_run_leaves_its_cataloged_config_out_of_the_code_revision(
    tmp_path: Path, hermetic_git: None
) -> None:
    """The runner reads a state-directory snapshot, yet the record leaves out the cataloged config file."""
    project = project_directory(tmp_path)
    (project / "trainer").mkdir()
    config = write_anchored_config(
        project / "exp.yaml",
        workdir="runs",
        storage="journal:///study.journal",
        provenance={"data": "toy"},
        execution={"cwd": "trainer"},
    )
    (project / "trainer" / "train.py").write_text("print(1)\n")
    _git(project, "init", "-q")
    _git(project, "add", "exp.yaml", "trainer")
    _git(project, "commit", "-q", "-m", "init")
    store = RunStore(tmp_path / "state")
    config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()
    started_at = "2026-06-24T00:00:00Z"
    claim_runner_handle(
        store,
        run_id="code-revision-run",
        config_sha256=config_sha256,
        config_path=config,
        started_at=started_at,
    )
    snapshot = store.config_snapshot_path("code-revision-run")
    snapshot.write_bytes(config.read_bytes())

    argv = runner_argv(
        store,
        run_id="code-revision-run",
        config=snapshot,
        config_sha256=config_sha256,
        experiment_id="srv",
        started_at=started_at,
    )
    assert runner_main(argv, cwd=tmp_path) == 0

    (record,) = (project / "runs" / "anchored" / "generations").glob("*/reproducibility.json")
    recorded = json.loads(record.read_text())["code_revision"]
    without_config = _code_revision(project / "trainer", config)
    assert without_config is not None and recorded == without_config
    with_config = _code_revision(project / "trainer")
    assert with_config is not None and with_config["tree"] != without_config["tree"]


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
    shown = CliRunner().invoke(cli, ["show-winners", str(config), *top_up])
    assert shown.exit_code == 0, shown.output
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


@pytest.mark.integration
def test_show_winners_names_a_carried_winners_own_code_revision(
    tmp_path: Path, hermetic_git: None
) -> None:
    """A winner carried from an earlier generation shows that generation's revision beside the publication's."""
    config_path, _, first_generation, second_generation, first_head, second_head = (
        _carried_winner_study(tmp_path)
    )

    result = CliRunner().invoke(cli, ["show-winners", str(config_path)])
    assert result.exit_code == 0, result.output
    assert f"# publication code revision: {second_head}\n" in result.output
    assert (
        f"# winner generation: {second_generation} (published); "
        f"winner trial from generation {first_generation}, code revision {first_head}\n"
    ) in result.output


@pytest.mark.integration
def test_show_winners_carries_on_when_the_source_generation_record_is_gone(
    tmp_path: Path, hermetic_git: None
) -> None:
    """A carried winner whose earlier generation was removed reads ``unreadable`` on its line, and the listing continues."""
    config_path, experiment, first_generation, second_generation, _, second_head = (
        _carried_winner_study(tmp_path)
    )
    shutil.rmtree(_generation_dir(_experiment_dir(experiment), first_generation))

    result = CliRunner().invoke(cli, ["show-winners", str(config_path)])
    assert result.exit_code == 0, result.output
    assert f"# publication code revision: {second_head}\n" in result.output
    assert (
        f"# winner generation: {second_generation} (published); "
        f"winner trial from generation {first_generation}, code revision unreadable "
        "(its reproducibility.json cannot be read)\n"
    ) in result.output
    assert "trial_number:" in result.output.split("=== p ===", 1)[1]
