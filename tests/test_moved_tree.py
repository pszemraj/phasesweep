"""A moved or renamed project keeps working: separate ``phasesweep`` processes, the tree moved between them."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.artifact_roots import _claim_study_artifact_root
from phasesweep.engine.fingerprints import _execution_identity
from phasesweep.engine.ledger import claim_ledger, open_existing_studies, validate_ledger
from phasesweep.engine.state import ARTIFACT_ROOT_ATTR
from phasesweep.mcp.errors import McpToolError
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunHandle, RunStore, handle_in_tree
from phasesweep.mcp.server import GetRunResultsResult
from phasesweep.mcp.tools import PhaseSweepMCP
from tests.conftest import console_script, copy_fake_train, write_trainer
from tests.mcp_helpers import (
    cancel_mcp_run_quietly,
    claim_run_generation,
    make_dead_run_handle,
    make_mcp_app,
    patch_popen_capture,
    runner_argv,
    runner_main,
    stage_dead_run,
    wait_for_mcp_terminal,
    write_mcp_catalog,
)
from tests.plan_helpers import plan_total
from tests.recovery_helpers import PhasesweepRuns, recover_run_cli

#: Raises the depth phase's budget by one trial over the config's two.
_TOP_UP = ("--set", "phases[depth].n_trials=3")


def _config_text(
    *,
    experiment: str = "t",
    storage: str = "auto",
    execution: str = "cwd: .",
    env: str = "",
    workdir: str = "./runs",
    phase: str = "depth",
) -> str:
    """Spell a config that names its tree, trainer and ledger relative to itself.

    :param str experiment: Experiment name.
    :param str storage: The ``storage`` value as YAML, so ``null`` keeps no ledger.
    :param str execution: The body of the ``execution`` block, one line.
    :param str env: Extra top-level YAML, such as an ``env`` block.
    :param str workdir: The ``workdir`` value, defaults to ``./runs`` beside the config.
    :param str phase: The one phase's name, defaults to ``depth``.
    :return str: The YAML text.
    """
    return f"""\
experiment: {experiment}
storage: {storage}
provenance: {{revision: moved-tree-v1}}
workdir: {workdir}
execution: {{{execution}}}
{env}trial_command: "{sys.executable} train.py --config {{config_path}}"
trainer_config:
  output_dir: "{{trial_dir}}/ckpt"
  model: {{n_layers: 8}}
metric:
  name: eval_loss
  goal: minimize
  extractor:
    type: json_envelope
    path: result.json
    objective_name: eval_loss
    split: validation
    policy: synthetic
    checkpoint: toy_formula
    expected_step: 100
phases:
  - name: {phase}
    gpu_policy: none
    n_trials: 2
    sampler: {{type: random, seed: 0}}
    search_space:
      model.n_layers: {{type: categorical, choices: [6, 8]}}
"""


def _project(directory: Path, gate: Path, **config: str) -> Path:
    """Write a project whose trainer holds trial N while ``gate/hold-N`` exists.

    :param Path directory: The project directory, created here.
    :param Path gate: Directory of hold files, outside the project.
    :param str config: Keywords for :func:`_config_text`.
    :return Path: The config file.
    """
    directory.mkdir(parents=True)
    gate.mkdir(exist_ok=True)
    copy_fake_train(directory)
    write_trainer(
        directory / "train.py",
        f"""
        import os, sys, time
        from pathlib import Path
        trial = os.environ["PHASESWEEP_TRIAL_ID"]
        hold = Path({str(gate)!r}) / f"hold-{{trial}}"
        if hold.exists():
            (hold.parent / f"reached-{{trial}}").touch()
            while hold.exists():
                time.sleep(0.05)
        fake = Path(__file__).parent / "examples" / "fake_train.py"
        os.execv(sys.executable, [sys.executable, str(fake), *sys.argv[1:]])
        """,
    )
    path = directory / "experiment.yaml"
    path.write_text(_config_text(**config), encoding="utf-8")
    return path


def _phasesweep(
    cwd: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run one ``phasesweep`` command as its own process.

    :param Path cwd: Directory the command starts in.
    :param str args: Command and arguments.
    :param dict[str, str] | None env: Extra environment for the command.
    :return subprocess.CompletedProcess[str]: The finished command, output captured.
    """
    return subprocess.run(
        [str(console_script("phasesweep")), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "COLUMNS": "500", **(env or {})},
        check=False,
    )


def _ok(result: subprocess.CompletedProcess[str]) -> str:
    """Require success and return the command's output with whitespace collapsed.

    :param subprocess.CompletedProcess[str] result: The finished command.
    :return str: Its stdout and stderr, each run of whitespace one space.
    """
    output = " ".join((result.stdout + result.stderr).split())
    assert result.returncode == 0, output
    return output


def _refused(result: subprocess.CompletedProcess[str]) -> str:
    """Require a refusal and return its output with whitespace collapsed.

    :param subprocess.CompletedProcess[str] result: The finished command.
    :return str: Its stdout and stderr, each run of whitespace one space.
    """
    output = " ".join((result.stdout + result.stderr).split())
    assert result.returncode != 0, output
    return output


def _bound_root(project: Path, experiment: str = "t") -> str:
    """Read the artifact root the tree's binding records.

    :param Path project: Project directory holding ``runs``.
    :param str experiment: Experiment name.
    :return str: The recorded root.
    """
    binding = project / "runs" / experiment / "artifact_root_binding.json"
    recorded = json.loads(binding.read_text(encoding="utf-8"))["artifact_root"]
    assert isinstance(recorded, str)
    return recorded


def _notice(old: Path, new: Path) -> str:
    """Spell the one-line notice a write prints after a move.

    :param Path old: Project directory before the move.
    :param Path new: Project directory after it.
    :return str: The notice.
    """
    return (
        f"Artifact tree moved from {old / 'runs' / 't'} to {new / 'runs' / 't'}; "
        "its records now name the new place."
    )


def _shares_journal(copy: Path, original: Path) -> str:
    """Spell the refusal of a copy whose journal lies outside it while its original stands.

    :param Path copy: The copy's project directory.
    :param Path original: The original's project directory.
    :return str: The refusal and its step, as :func:`_refused` collapses them.
    """
    return (
        f"Artifact root '{copy / 'runs' / 't'}' is a copy of '{original / 'runs' / 't'}', "
        "which still stands, and its journal lies outside the copy, so the studies in it are "
        "that tree's. fix: Continue that sweep from its own project, or set a new `experiment` name"
    )


@pytest.fixture
def runs(tmp_path: Path) -> Iterator[PhasesweepRuns]:
    """Spawned runs, killed with their trainers at teardown."""
    spawned = PhasesweepRuns(tmp_path)
    try:
        yield spawned
    finally:
        spawned.kill_survivors()


def _interrupt_trial_1(
    runs: PhasesweepRuns, config: Path, gate: Path, cwd: Path | None = None
) -> None:
    """Run ``config`` until its trial 1 trains, then Ctrl-C it, leaving that trial to rerun.

    :param PhasesweepRuns runs: The test's spawned runs.
    :param Path config: Config written by :func:`_project`.
    :param Path gate: Hold-file directory given to :func:`_project`.
    :param Path | None cwd: Directory the run starts in, defaults to the test's own.
    """
    (gate / "hold-1").touch()
    runs.interrupt_when(
        config, (gate / "reached-1").exists, signal.SIGINT, waiting_for="trial 1 started", cwd=cwd
    )
    (gate / "hold-1").unlink()


@pytest.mark.integration
def test_a_moved_project_tops_up_and_says_so_once(tmp_path: Path) -> None:
    """A raised budget adds trials after a move; the first write names old and new once."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate")
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "a" / "renamed"
    old.rename(new)

    first = _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))

    assert first.count(_notice(old, new)) == 1
    assert "1 trial to run" in first and "2 already finished" in first
    assert _bound_root(new) == str(new / "runs" / "t")
    again = _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    assert "Artifact tree moved" not in again and "nothing to run" in again


@pytest.mark.integration
def test_an_interrupted_trial_resumes_in_its_moved_directory(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A trial stopped before its parent directory is renamed reruns in its moved directory."""
    gate = tmp_path / "gate"
    old = tmp_path / "a" / "proj"
    config = _project(old, gate)
    _interrupt_trial_1(runs, config, gate)
    (tmp_path / "a").rename(tmp_path / "b")
    new = tmp_path / "b" / "proj"

    output = _ok(_phasesweep(new, "run", "experiment.yaml"))

    assert "trial 2 RERUN of trial 1" in output and "in trial 1's directory" in output
    assert "rerun of 1" in output
    (directory,) = (new / "runs" / "t" / "depth").glob("trial_00001__*")
    trainer_input = (directory / "trainer_config.yaml").read_text(encoding="utf-8")
    assert f"output_dir: {directory}/ckpt" in trainer_input
    status = _ok(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    assert "2 of 2 trials" in status


@pytest.mark.integration
def test_reads_after_a_move_write_nothing_and_a_confirmed_prune_records_it(
    tmp_path: Path,
) -> None:
    """``status``, ``show-winners`` and a prune report leave the old root recorded; ``--confirm`` moves it."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate")
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "b"
    old.rename(new)
    recorded = str(old / "runs" / "t")

    status = _ok(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    winners = _ok(_phasesweep(new, "show-winners", "experiment.yaml"))
    report = _ok(_phasesweep(new, "prune", "experiment.yaml"))

    assert "2 of 2 trials" in status and "Artifact tree moved" not in status
    assert f"# trial_dir: {new / 'runs' / 't' / 'depth'}/trial_0000" in winners
    assert "delete 1 of 2 trial directories" in report and "Artifact tree moved" not in report
    assert _bound_root(new) == recorded
    pruned = _ok(_phasesweep(new, "prune", "experiment.yaml", "--confirm"))
    assert pruned.count(_notice(old, new)) == 1
    assert _bound_root(new) == str(new / "runs" / "t")


@pytest.mark.integration
@pytest.mark.parametrize("old_name,new_name", [("a", "b"), ("proj", "Proj")])
def test_an_external_ledger_follows_its_moved_tree_and_refuses_a_copy(
    tmp_path: Path, old_name: str, new_name: str
) -> None:
    """A tree moved away from an unmoved ``storage:`` ledger continues; a copy taken before the move is refused, by the studies the moved tree recorded once no tree stands at the copy's recorded root."""
    ledger = tmp_path / "ledger" / "studies.journal"
    old = tmp_path / old_name
    config = _project(old, tmp_path / "gate", storage=f"journal:///{ledger}")
    _ok(_phasesweep(old, "run", str(config)))
    copy = tmp_path / "copy"
    shutil.copytree(old, copy)
    new = tmp_path / new_name
    old.rename(new)

    moved = _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    refused = _refused(_phasesweep(copy, "run", "experiment.yaml", *_TOP_UP))

    assert moved.count(_notice(old, new)) == 1 and "1 trial to run" in moved
    # A case-insensitive filesystem still finds the renamed original at the copy's recorded root.
    if (old / "runs" / "t").exists():
        assert _shares_journal(copy, old) in refused
    else:
        assert (
            f"publishes into artifact root '{new / 'runs' / 't'}', "
            f"but this config offers '{copy / 'runs' / 't'}'. "
            "fix: Continue that sweep from its own project"
        ) in refused
    assert _bound_root(copy) == str(old / "runs" / "t")


@pytest.mark.integration
def test_a_tree_renamed_to_another_experiment_is_refused(tmp_path: Path) -> None:
    """Renaming the experiment's directory and name together does not adopt the tree."""
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate")
    _ok(_phasesweep(project, "run", str(config)))
    (project / "runs" / "t").rename(project / "runs" / "u")
    config.write_text(_config_text(experiment="u"), encoding="utf-8")

    refused = _refused(_phasesweep(project, "run", "experiment.yaml"))

    assert (
        f"Artifact root '{project / 'runs' / 'u'}' was created for experiment 't', not 'u'."
    ) in refused


@pytest.mark.integration
def test_a_copied_tree_with_its_own_journal_continues_as_a_fork(tmp_path: Path) -> None:
    """A copy whose journal is in its tree and the original each continue on their own ledger."""
    original = tmp_path / "proj"
    config = _project(original, tmp_path / "gate")
    _ok(_phasesweep(original, "run", str(config)))
    fork = tmp_path / "fork"
    shutil.copytree(original, fork)

    forked = _ok(_phasesweep(fork, "run", "experiment.yaml", *_TOP_UP))
    kept = _ok(_phasesweep(original, "run", "experiment.yaml", *_TOP_UP))

    assert "1 trial to run" in forked and "1 trial to run" in kept
    assert "Artifact tree moved" not in kept
    assert _bound_root(fork) == str(fork / "runs" / "t")
    assert _bound_root(original) == str(original / "runs" / "t")


@pytest.mark.integration
def test_a_copy_sharing_the_originals_lock_needs_an_independent_copy(tmp_path: Path) -> None:
    """Waiting for an idle original cannot release the copy's own experiment lock."""
    original = tmp_path / "proj"
    config = _project(original, tmp_path / "gate")
    _ok(_phasesweep(original, "run", str(config)))
    backup = tmp_path / "backup"
    shutil.copytree(original, backup, copy_function=os.link)
    journal = original / "runs" / "t" / "study.journal"
    before = journal.read_bytes()
    _ok(_phasesweep(backup, "show-winners", "experiment.yaml"))
    for flags in [(), ("--dry-run",)]:
        result = _phasesweep(backup, "run", "experiment.yaml", *_TOP_UP, *flags)
        output = _refused(result)
        assert result.returncode == 1, output
        assert "same experiment lock" in output and "without hard links" in output

    independent = tmp_path / "independent"
    shutil.copytree(backup, independent)
    assert "1 trial to run" in _ok(_phasesweep(independent, "run", "experiment.yaml", *_TOP_UP))
    assert journal.read_bytes() == before
    assert _bound_root(independent) == str(independent / "runs" / "t")


#: The shipped example's ledger: in the project, beside the tree rather than inside it.
_BESIDE_TREE = "journal:///./runs/phases.journal"


@pytest.mark.integration
def test_a_renamed_project_with_its_journal_beside_the_tree_continues(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A renamed project whose journal sits beside its tree reruns its interrupted trial without retraining a finished one, says so once, and every command reads it."""
    gate = tmp_path / "gate"
    old = tmp_path / "proj"
    config = _project(old, gate, storage=_BESIDE_TREE)
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _interrupt_trial_1(runs, config, gate)
    new = tmp_path / "renamed"
    old.rename(new)

    first = _ok(_phasesweep(new, "run", "experiment.yaml"))
    status = _ok(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    winners = _ok(_phasesweep(new, "show-winners", "experiment.yaml"))
    report = _ok(_phasesweep(new, "prune", "experiment.yaml"))
    resumed = _ok(_phasesweep(new, *_FROM_LR))

    assert first.count(_notice(old, new)) == 1
    assert "1 of them a rerun, 1 at a time, 1 already finished" in first
    assert "trial 2 RERUN of trial 1" in first and "depth trial 0 RUNNING" not in first
    assert _bound_root(new) == str(new / "runs" / "t")
    assert "depth: 2 of 2 trials" in status and "lr: 2 of 2 trials" in status
    assert f"# trial_dir: {new / 'runs' / 't' / 'depth'}/trial_0000" in winners
    assert "depth: delete 1 of 2 trial directories" in report
    assert "depth skipped: using its validated earlier winner" in resumed
    assert "1 trial to run" in resumed
    for output in (status, winners, report, resumed):
        assert "Artifact tree moved" not in output


@pytest.mark.integration
def test_a_renamed_project_continues_after_its_move_reached_only_its_studies(
    tmp_path: Path,
) -> None:
    """A first write interrupted after a renamed project's studies took its new root, and before its binding did, leaves a tree the next run continues and finishes recording."""
    old = tmp_path / "proj"
    config = _project(old, tmp_path / "gate", storage=_BESIDE_TREE)
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "renamed"
    old.rename(new)
    ledger = validate_ledger(load_experiment(new / "experiment.yaml"))
    for studies in open_existing_studies(ledger).values():
        for study in studies:
            _claim_study_artifact_root(study, ledger.experiment, trainer=new)
    assert _bound_root(new) == str(old / "runs" / "t")

    status = _ok(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    resumed = _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))

    assert "depth: 2 of 2 trials" in status
    assert resumed.count(_notice(old, new)) == 1
    assert "1 trial to run" in resumed and "2 already finished" in resumed
    assert _bound_root(new) == str(new / "runs" / "t")


@pytest.mark.integration
def test_a_copied_project_with_its_journal_beside_the_tree_reads_and_refuses_every_write(
    tmp_path: Path,
) -> None:
    """A copy of a project whose journal sits beside its tree, made while the original stands, answers `status` and `show-winners` from its own records, and a dry run, a `prune` report, `prune --confirm` and `run` refuse alike with the step to continue from the original, which still continues."""
    original = tmp_path / "proj"
    config = _project(original, tmp_path / "gate", storage=_BESIDE_TREE)
    _ok(_phasesweep(original, "run", str(config)))
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    status = _ok(_phasesweep(copy, "status", "experiment.yaml", "--trials"))
    winners = _ok(_phasesweep(copy, "show-winners", "experiment.yaml"))
    refusals = [
        _refused(_phasesweep(copy, *command))
        for command in (
            ("run", "experiment.yaml", "--dry-run", *_TOP_UP),
            ("prune", "experiment.yaml"),
            ("prune", "experiment.yaml", "--confirm"),
            ("run", "experiment.yaml", *_TOP_UP),
        )
    ]
    kept = _ok(_phasesweep(original, "run", "experiment.yaml", *_TOP_UP))

    assert "depth: 2 of 2 trials" in status
    assert f"# trial_dir: {copy / 'runs' / 't' / 'depth'}/trial_0000" in winners
    for refused in refusals:
        assert _shares_journal(copy, original) in refused
    assert _bound_root(copy) == str(original / "runs" / "t")
    assert "1 trial to run" in kept and "Artifact tree moved" not in kept


@pytest.mark.integration
@pytest.mark.parametrize("new_experiment", ["u", "t"], ids=["another-sweep", "the-same-name"])
def test_a_project_renamed_aside_keeps_its_journal_when_a_new_one_takes_its_old_path(
    tmp_path: Path, new_experiment: str
) -> None:
    """A project renamed aside, with a new project then run at its old path in the same layout, reads its own trials from the journal that moved with it; it continues without retraining unless the new project's tree stands at its old root, and no refusal names the new project's journal."""
    old = tmp_path / "proj"
    config = _project(old, tmp_path / "gate", storage=_BESIDE_TREE)
    _ok(_phasesweep(old, "run", str(config)))
    archived = tmp_path / "archived"
    old.rename(archived)
    fresh = _project(old, tmp_path / "gate", storage=_BESIDE_TREE, experiment=new_experiment)
    _ok(_phasesweep(old, "run", str(fresh)))

    status = _ok(_phasesweep(archived, "status", "experiment.yaml", "--trials"))
    resumed = _phasesweep(archived, "run", "experiment.yaml", *_TOP_UP)

    assert "depth: 2 of 2 trials" in status
    if new_experiment == "u":
        assert "1 trial to run" in _ok(resumed) and "2 already finished" in _ok(resumed)
        assert _bound_root(archived) == str(archived / "runs" / "t")
    else:
        refused = _refused(resumed)
        assert "Continue that sweep from its own project" in refused
        assert "COMPLETE" not in refused and "storage: journal://" not in refused


@pytest.mark.integration
@pytest.mark.parametrize("old_project", ["standing", "deleted"])
def test_a_tree_moved_next_to_another_projects_journal_is_refused_without_retraining(
    tmp_path: Path, runs: PhasesweepRuns, old_project: str
) -> None:
    """An interrupted sweep's tree and config moved into another project, whose own journal sits at the same place beside its tree, are refused by `status`, a dry run and `run`, which retrain nothing; with the old project standing the refusal names the old journal, and the `storage` value it prints continues the sweep."""
    gate = tmp_path / "gate"
    old = tmp_path / "old"
    config = _project(old, gate, storage=_BESIDE_TREE)
    _interrupt_trial_1(runs, config, gate)
    new = tmp_path / "new"
    _ok(_phasesweep(new, "run", str(_project(new, gate, experiment="o", storage=_BESIDE_TREE))))
    (old / "runs" / "t").rename(new / "runs" / "t")
    config.rename(new / "t.yaml")
    if old_project == "deleted":
        shutil.rmtree(old)
    depth = new / "runs" / "t" / "depth"
    trials = sorted(depth.glob("trial_*"))

    refusals = [
        _refused(_phasesweep(new, *command))
        for command in (("status", "t.yaml"), ("run", "t.yaml", "--dry-run"), ("run", "t.yaml"))
    ]

    assert sorted(depth.glob("trial_*")) == trials
    journal = old / "runs" / "phases.journal"
    if old_project == "deleted":
        for refused in refusals:
            assert (
                f"Artifact root '{new / 'runs' / 't'}' was created with a different storage "
                "ledger than this config names."
            ) in refused
    else:
        for refused in refusals:
            assert (
                f"Artifact root '{new / 'runs' / 't'}' was moved away from its storage ledger "
                f"{journal}. fix: Set `storage: journal:///{journal}` to continue its sweep, or "
                "set a new `experiment` name"
            ) in refused
        resumed = _ok(_phasesweep(new, "run", "t.yaml", "--set", f"storage=journal:///{journal}"))
        assert resumed.count(_notice(old, new)) == 1
        assert "1 of them a rerun, 1 at a time, 1 already finished" in resumed
        assert len(list(depth.glob("trial_00000__*"))) == 1


@pytest.mark.integration
@pytest.mark.parametrize(
    "storage",
    ["journal:///../shared/phases.journal", _BESIDE_TREE],
    ids=["shared-journal", "journal-beside"],
)
def test_a_copy_of_a_running_sweep_with_its_journal_outside_its_tree_is_sent_back_to_the_original(
    tmp_path: Path, runs: PhasesweepRuns, storage: str
) -> None:
    """A copy taken while the original's sweep runs, its journal outside its tree, is refused without the retry exit while that sweep runs, since its studies keep naming the original after it stops: `status` gives that refusal in place of a rerun, and a dry run, `run` and `prune --confirm` refuse with it before the journal's lock or the sweep guard; `run` after the sweep stops meets the same step, and the original continues."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    config = _project(original, gate, storage=storage)
    (gate / "hold-1").touch()
    live = runs.spawn(config)
    deadline = time.monotonic() + 60
    while not (gate / "reached-1").exists():
        assert live.poll() is None and time.monotonic() < deadline, runs.log.read_text()
        time.sleep(0.05)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    status = _ok(_phasesweep(copy, "status", "experiment.yaml", "--trials"))
    during = [
        _phasesweep(copy, *command)
        for command in (
            ("run", "experiment.yaml", "--dry-run"),
            ("run", "experiment.yaml"),
            ("prune", "experiment.yaml", "--confirm"),
        )
    ]
    (gate / "hold-1").unlink()
    assert live.wait(timeout=60) == 0, runs.log.read_text()
    after = _refused(_phasesweep(copy, "run", "experiment.yaml"))
    kept = _ok(_phasesweep(original, "run", "experiment.yaml", *_TOP_UP))

    refusal = (
        f"A sweep, or a trainer it started, is running in artifact root "
        f"'{original / 'runs' / 't'}', which this tree was copied from, so this copy's records "
        "may name that sweep's running trainers. fix: Continue that sweep from its own project, "
        "or set a new `experiment` name"
    )
    assert f"# {refusal.replace(' fix: ', ' # fix: ')}" in status
    assert "No run is active" not in status and "phasesweep run" not in status
    for result in during:
        assert result.returncode == 1, result.args
        assert refusal in " ".join((result.stdout + result.stderr).split())
    assert _shares_journal(copy, original) in after
    assert "1 trial to run" in kept


@pytest.mark.integration
@pytest.mark.parametrize("journal_holds", ["interrupted-phase", "no-study"])
def test_a_copy_sharing_its_originals_journal_is_refused_whatever_phases_it_names(
    tmp_path: Path, runs: PhasesweepRuns, journal_holds: str
) -> None:
    """A copy of an idle project whose explicit journal lies outside both trees, its phase renamed so it loads none of the original's studies, refuses a dry run, `run` and `prune --confirm` with the step to continue from the original and leaves the journal's bytes alone, whether the original was interrupted in that phase or its first run stopped after claiming the tree and before creating a study; the original then continues with its finished trials."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    storage = f"journal:///{tmp_path / 'shared' / 'phases.journal'}"
    config = _project(original, gate, storage=storage)
    if journal_holds == "interrupted-phase":
        _interrupt_trial_1(runs, config, gate)
    else:
        claim_ledger(validate_ledger(load_experiment(config)))
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    (copy / "experiment.yaml").write_text(
        _config_text(storage=storage, phase="width"), encoding="utf-8"
    )
    shared = _tree_bytes(tmp_path / "shared")

    refusals = [
        _refused(_phasesweep(copy, *command))
        for command in (
            ("run", "experiment.yaml", "--dry-run"),
            ("run", "experiment.yaml"),
            ("prune", "experiment.yaml", "--confirm"),
        )
    ]
    unchanged = _tree_bytes(tmp_path / "shared") == shared
    resumed = _ok(_phasesweep(original, "run", "experiment.yaml"))

    for refused in refusals:
        assert _shares_journal(copy, original) in refused
    assert unchanged
    assert _bound_root(copy) == str(original / "runs" / "t")
    if journal_holds == "interrupted-phase":
        assert "1 of them a rerun, 1 at a time, 1 already finished" in resumed
    else:
        assert "2 trials to run" in resumed


@pytest.mark.integration
def test_a_project_moved_away_from_the_journal_beside_it_is_refused_until_storage_names_it(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A project moved while the journal beside it stays behind is refused by `run`, `status` and a dry run naming that journal, creates no journal at the new place, and continues its sweep with the `storage` value the refusal prints."""
    gate = tmp_path / "gate"
    old = tmp_path / "a" / "proj"
    config = _project(old, gate, storage="journal:///../shared/phases.journal")
    _interrupt_trial_1(runs, config, gate)
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)

    refusals = [
        _refused(_phasesweep(new, *command))
        for command in (
            ("run", "experiment.yaml"),
            ("status", "experiment.yaml", "--trials"),
            ("run", "experiment.yaml", "--dry-run"),
        )
    ]
    journal = tmp_path / "a" / "shared" / "phases.journal"
    resumed = _ok(
        _phasesweep(new, "run", "experiment.yaml", "--set", f"storage=journal:///{journal}")
    )

    for refused in refusals:
        assert (
            f"Artifact root '{new / 'runs' / 't'}' was moved away from its storage ledger "
            f"{journal}. fix: Set `storage: journal:///{journal}` to continue its sweep"
        ) in refused
    assert not (tmp_path / "b" / "shared" / "phases.journal").exists()
    assert resumed.count(_notice(old, new)) == 1
    assert "1 of them a rerun, 1 at a time, 1 already finished" in resumed


@pytest.mark.integration
@pytest.mark.parametrize(
    "storage,phase,fork",
    [
        ("auto", "depth", "RERUN of trial 1"),
        ("null", "depth", "2 trials to run"),
        ("auto", "width", "2 trials to run"),
    ],
    ids=["journal", "storage-null", "renamed-phase"],
)
def test_a_copy_of_a_tree_whose_sweep_is_running_is_refused_until_that_sweep_stops(
    tmp_path: Path, runs: PhasesweepRuns, storage: str, phase: str, fork: str
) -> None:
    """While a sweep runs in the original, a copy refuses ``run`` and ``prune --confirm`` without stopping that sweep's trainer or writing its records, whether or not its config loads a copied study, then forks once the sweep ends."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    config = _project(original, gate, storage=storage)
    (gate / "hold-1").touch()
    live = runs.spawn(config)
    deadline = time.monotonic() + 60
    while not (gate / "reached-1").exists():
        assert live.poll() is None and time.monotonic() < deadline, runs.log.read_text()
        time.sleep(0.05)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    (copy / "experiment.yaml").write_text(
        _config_text(storage=storage, phase=phase), encoding="utf-8"
    )
    tree = copy / "runs" / "t"
    records = {
        path: path.read_bytes()
        for path in (tree / "study.journal", tree / "artifact_root_binding.json")
        if path.exists()
    }
    concurrent = ("--set", "allow_concurrent_sweeps=true")
    # One trial, so the separate study's trial 1 is not held at the original's gate.
    one_trial = ("--set", "experiment=u", "--set", f"phases[{phase}].n_trials=1")

    claimed = _refused(_phasesweep(copy, "run", "experiment.yaml", *concurrent))
    pruned = _refused(_phasesweep(copy, "prune", "experiment.yaml", "--confirm"))
    unchanged = {path: path.read_bytes() for path in records}
    separate = _ok(_phasesweep(copy, "run", "experiment.yaml", *concurrent, *one_trial))
    (gate / "hold-1").unlink()
    assert live.wait(timeout=60) == 0, runs.log.read_text()
    forked = _ok(_phasesweep(copy, "run", "experiment.yaml"))

    refusal = (
        f"A sweep, or a trainer it started, is running in artifact root "
        f"'{original / 'runs' / 't'}', which this tree was copied from, so this copy's records "
        "may name that sweep's running trainers. fix: Rerun here once that sweep and its "
        "trainers have stopped, or set a new `experiment` name"
    )
    assert refusal in claimed and refusal in pruned
    assert tree / "artifact_root_binding.json" in records and unchanged == records
    assert "INTERRUPTED" not in runs.log.read_text()
    assert "1 trial to run" in separate
    assert fork in forked
    assert _bound_root(copy) == str(copy / "runs" / "t")


def _tree_bytes(root: Path) -> dict[Path, bytes]:
    """Read every file under a directory.

    :param Path root: The directory.
    :return dict[Path, bytes]: Each file's contents, by its path relative to ``root``.
    """
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.integration
def test_a_copys_recovery_leaves_the_originals_finished_trial_to_the_original(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A copy taken while a trial trains, run after its runner was killed and the trainer then finished, settles that trial only in its own journal: the original's tree stays byte for byte, and the original's next run records the trial from its own files without launching it again."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    config = _project(original, gate)
    (gate / "hold-1").touch()
    live = runs.spawn(config)
    deadline = time.monotonic() + 60
    while not (gate / "reached-1").exists():
        assert live.poll() is None and time.monotonic() < deadline, runs.log.read_text()
        time.sleep(0.05)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    # The orchestrator alone dies, before it records the trial; its trainer then finishes.
    os.kill(live.pid, signal.SIGKILL)
    live.wait(timeout=60)
    (gate / "hold-1").unlink()
    (entry,) = (original / "runs" / "t" / "attempts").glob("*.json")
    lifecycle = (
        original / "runs" / "t" / "depth" / "attempts" / entry.stem / "attempt_lifecycle.json"
    )
    while json.loads(lifecycle.read_text(encoding="utf-8"))["state"] != "exited":
        assert time.monotonic() < deadline, lifecycle.read_text(encoding="utf-8")
        time.sleep(0.05)
    before = _tree_bytes(original)

    forked = _ok(_phasesweep(copy, "run", "experiment.yaml"))
    unchanged = _tree_bytes(original) == before
    resumed = _ok(_phasesweep(original, "run", "experiment.yaml"))

    assert unchanged
    assert "RERUN of trial 1" in forked
    assert "trial 1 COMPLETE" in resumed and "No trial launched" in resumed
    assert "RERUN" not in resumed


@pytest.mark.integration
def test_a_copy_is_refused_while_a_trainer_of_its_killed_original_runs(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A copy of a tree whose controller was killed while its trainer trains says so in `status` in place of a rerun and in `validate`, and refuses a dry run and `run` with that step before the sweep guard, and with `allow_concurrent_sweeps: true` too, never signalling that trainer, which finishes; then the step works: the copy forks and the original records the trial from its own files without launching it again."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    config = _project(original, gate)
    (gate / "hold-1").touch()
    live = runs.spawn(config)
    deadline = time.monotonic() + 60
    while not (gate / "reached-1").exists():
        assert live.poll() is None and time.monotonic() < deadline, runs.log.read_text()
        time.sleep(0.05)
    # The controller alone dies; its trainer keeps training under its guardian.
    os.kill(live.pid, signal.SIGKILL)
    live.wait(timeout=60)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    status = _ok(_phasesweep(copy, "status", "experiment.yaml"))
    validated = _ok(_phasesweep(copy, "validate", "experiment.yaml"))
    previewed = _phasesweep(copy, "run", "experiment.yaml", "--dry-run")
    guarded = _phasesweep(copy, "run", "experiment.yaml")
    refused = _refused(
        _phasesweep(copy, "run", "experiment.yaml", "--set", "allow_concurrent_sweeps=true")
    )
    (gate / "hold-1").unlink()
    (entry,) = (original / "runs" / "t" / "attempts").glob("*.json")
    lifecycle = (
        original / "runs" / "t" / "depth" / "attempts" / entry.stem / "attempt_lifecycle.json"
    )
    while (ended := json.loads(lifecycle.read_text(encoding="utf-8")))["state"] != "exited":
        assert time.monotonic() < deadline, ended
        time.sleep(0.05)
    forked = _ok(_phasesweep(copy, "run", "experiment.yaml"))
    resumed = _ok(_phasesweep(original, "run", "experiment.yaml"))

    refusal = (
        f"A sweep, or a trainer it started, is running in artifact root "
        f"'{original / 'runs' / 't'}', which this tree was copied from, so this copy's records "
        "may name that sweep's running trainers. fix: Rerun here once that sweep and its "
        "trainers have stopped, or set a new `experiment` name"
    )
    assert f"# {refusal.replace(' fix: ', ' # fix: ')}" in status
    assert "No run is active" not in status
    assert f"a launch would be refused: {refusal}" in validated
    assert "allow_concurrent_sweeps" not in validated
    for result in (previewed, guarded):
        assert result.returncode == 75, result.args
        output = " ".join((result.stdout + result.stderr).split())
        assert output.count(refusal) == 1 and "allow_concurrent_sweeps" not in output
    assert refusal in refused
    assert (ended["ended_by"], ended["return_code"]) == ("trainer", 0)
    assert "RERUN of trial 1" in forked
    assert "trial 1 COMPLETE" in resumed and "No trial launched" in resumed
    assert "RERUN" not in resumed


@pytest.mark.integration
@pytest.mark.parametrize(
    ("controller", "storage", "refusal"),
    [
        (
            "running",
            "auto",
            "A sweep, or a trainer it started, is running in the tree this experiment's artifact "
            "tree was copied from. Launch again once they stop, or ask the operator to set a new "
            "`experiment` name to start a fresh study.",
        ),
        (
            "running",
            "journal:///../shared/phases.journal",
            "This experiment's artifact tree is a copy of a project that still stands, and its "
            "studies are in that project's journal. Continue that sweep through the catalog entry "
            "of that project, or ask the operator to set a new `experiment` name to start a fresh "
            "study, then launch again.",
        ),
        (
            "killed",
            "auto",
            "A sweep, or a trainer it started, is running in the tree this experiment's artifact "
            "tree was copied from. Launch again once they stop, or ask the operator to set a new "
            "`experiment` name to start a fresh study.",
        ),
    ],
    ids=["cli-sweep", "cli-sweep-shared-journal", "orphaned-trainer"],
)
def test_a_launch_through_a_copys_catalog_gets_the_copy_refusal_while_its_original_runs(
    tmp_path: Path, runs: PhasesweepRuns, controller: str, storage: str, refusal: str
) -> None:
    """While a CLI sweep, or only a trainer its killed controller started, runs in the original, a launch through the copy's catalog is refused as a copy before the lock probe and the sweep guard, with no path, and starts no runner."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    config = _project(original, gate, storage=storage)
    (gate / "hold-1").touch()
    live = runs.spawn(config)
    deadline = time.monotonic() + 60
    while not (gate / "reached-1").exists():
        assert live.poll() is None and time.monotonic() < deadline, runs.log.read_text()
        time.sleep(0.05)
    if controller == "killed":
        os.kill(live.pid, signal.SIGKILL)
        live.wait(timeout=60)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    app, _, store = make_mcp_app(
        write_mcp_catalog(tmp_path, {"srv": copy / "experiment.yaml"}, allow={"launch": True})
    )

    with pytest.raises(McpToolError) as refused:
        app.launch("srv")
    launched = store.launch_inventory()
    (gate / "hold-1").unlink()
    if controller == "running":
        assert live.wait(timeout=60) == 0, runs.log.read_text()
    else:
        (entry,) = (original / "runs" / "t" / "attempts").glob("*.json")
        lifecycle = (
            original / "runs" / "t" / "depth" / "attempts" / entry.stem / "attempt_lifecycle.json"
        )
        while json.loads(lifecycle.read_text(encoding="utf-8"))["state"] != "exited":
            assert time.monotonic() < deadline
            time.sleep(0.05)

    assert str(refused.value) == refusal
    assert launched == ([], set())


def test_the_trainer_directory_is_recorded_relative_to_the_workdirs_parent(
    tmp_path: Path,
) -> None:
    """Under the workdir's parent the identity is relative, elsewhere absolute, and an Experiment built in Python names it alike."""
    project = tmp_path / "proj"
    (project / "sub").mkdir(parents=True)
    outside = tmp_path / "outside"
    config = project / "experiment.yaml"
    for execution, expected in (
        ("cwd: .", "."),
        ("cwd: sub", "sub"),
        (f"cwd: {project / 'sub'}", "sub"),
        (f"cwd: {outside}", str(outside)),
    ):
        config.write_text(_config_text(execution=execution), encoding="utf-8")
        loaded = load_experiment(config)
        built = Experiment.model_validate(loaded.model_dump())
        assert _execution_identity(loaded)["cwd"] == expected
        assert _execution_identity(built)["cwd"] == expected


@pytest.mark.integration
def test_an_unset_cwd_follows_the_moved_project_but_not_another_directory(
    tmp_path: Path,
) -> None:
    """With ``execution.cwd`` unset, a run from the moved project continues; one from outside is refused."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate", execution="inherit_env: none")
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)

    _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    refused = _refused(_phasesweep(tmp_path, "run", str(new / "experiment.yaml"), *_TOP_UP))

    assert 'Changed: execution.cwd: "." -> "' in refused
    assert f"run from {new}, or set execution.cwd to it, or set a new `experiment` name" in refused


@pytest.mark.integration
def test_moving_an_env_name_to_passthrough_env_keeps_the_study(tmp_path: Path) -> None:
    """A name moved from ``env`` to ``execution.passthrough_env`` is not a changed environment."""
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate", env="env: {MY_TOKEN: abc}\n")
    _ok(_phasesweep(project, "run", str(config)))
    config.write_text(
        _config_text(execution="cwd: ., passthrough_env: [MY_TOKEN]"), encoding="utf-8"
    )

    output = _ok(_phasesweep(project, "run", "experiment.yaml", *_TOP_UP, env={"MY_TOKEN": "abc"}))

    assert "1 trial to run" in output


@pytest.mark.integration
def test_mcp_reads_a_run_whose_project_moved_with_its_catalog_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a move and a catalog edit, the run is the latest and its winners stay visible."""
    old = tmp_path / "a"
    config = _project(old, tmp_path / "gate")
    catalog = write_mcp_catalog(
        tmp_path, {"srv": config}, allow={"launch": True}, visible_params={"srv": "all"}
    )
    app, _, store = make_mcp_app(catalog)
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    assert runner_main(runner_argv(store, run_id), cwd=tmp_path) == 0
    new = tmp_path / "b"
    old.rename(new)
    moved, _, store = make_mcp_app(
        write_mcp_catalog(
            tmp_path,
            {"srv": new / "experiment.yaml"},
            allow={"launch": True},
            visible_params={"srv": "all"},
        )
    )

    assert moved.latest_run("srv")["run"]["run_id"] == run_id
    result = GetRunResultsResult.model_validate(moved.winners(run_id))
    assert result.phases[0].params["model.n_layers"] != "<redacted>"
    assert result.published_config_matches_current is True
    handle = store.get(run_id)
    assert handle is not None and handle.artifact_root == str(old / "runs" / "t")
    assert handle_in_tree(handle, str(new / "runs" / "t"))
    assert not handle_in_tree(handle, str(tmp_path / "elsewhere" / "runs" / "t"))


@pytest.mark.integration
@pytest.mark.parametrize(
    "storage",
    ["journal:///./runs/t/phases.journal", _BESIDE_TREE, "journal:///./journal/phases.journal"],
    ids=["in-tree", "beside-tree", "in-project"],
)
def test_an_id_read_of_a_project_renamed_with_its_journal_names_the_cli_read_until_a_new_generation(
    tmp_path: Path, storage: str
) -> None:
    """A CLI sweep whose project was renamed with its explicit journal is refused by MCP reads by experiment id, without paths, naming the move, `phasesweep status CONFIG` and the run that ends the refusal, while `status` reads it; a rerun that only replays its publication leaves the refusal, and one that trains a trial ends it."""
    old = tmp_path / "proj"
    config = _project(old, tmp_path / "gate", storage=storage)
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "renamed"
    old.rename(new)
    app, _, _ = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": new / "experiment.yaml"}))
    moved = "its project moved after its last sweep, which recorded its journal at the old place"

    with pytest.raises(McpToolError, match=moved) as refused:
        app.status("srv")
    assert "`phasesweep status CONFIG`" in str(refused.value)
    assert str(tmp_path) not in str(refused.value)
    assert "depth: 2 of 2 trials" in _ok(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    assert "already publishes these winners" in _ok(_phasesweep(new, "run", "experiment.yaml"))
    with pytest.raises(McpToolError, match=moved):
        app.winners("srv")
    _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    assert app.status("srv")["phases"][0]["finished_trials_total"] == 3


def _copy_during_mcp_run(tmp_path: Path, gate: Path) -> tuple[PhaseSweepMCP, RunStore, str, Path]:
    """Launch an MCP run whose trial 0 trains until ``gate/hold-0`` goes, then copy its project.

    The copy gets a catalog of its own over the same state directory, as a project copied with
    the catalog ``mcp init-catalog`` wrote into it does.

    :param Path tmp_path: The test's scratch directory; the project is ``proj`` there.
    :param Path gate: Hold-file directory, outside the project.
    :return tuple[PhaseSweepMCP, RunStore, str, Path]: The original's server and store, the
        run id, and the copy's catalog.
    """
    original = tmp_path / "proj"
    config = _project(original, gate)
    (gate / "hold-0").touch()
    allow = {"launch": True, "cancel": True}
    app, _, store = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": config}, allow=allow))
    run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    deadline = time.monotonic() + 60
    while not (gate / "reached-0").exists():
        assert time.monotonic() < deadline, store.log_path(run_id).read_text()
        time.sleep(0.05)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    copy_catalog = write_mcp_catalog(
        tmp_path, {"srv": copy / "experiment.yaml"}, allow=allow, filename="copy.yaml"
    )
    return app, store, run_id, copy_catalog


@pytest.mark.integration
def test_a_copied_projects_catalog_neither_lists_nor_cancels_the_originals_live_run(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A copy taken during a live MCP run, served over the same state directory, reads its own tree as its latest, refuses to cancel the run, and refuses a launch naming the run as the original project's, so the original's runner and trainer finish it."""
    gate = tmp_path / "gate"
    app, _store, run_id, copy_catalog = _copy_during_mcp_run(tmp_path, gate)
    try:
        copy, _, _ = make_mcp_app(copy_catalog)
        latest = copy.latest_run("srv")["run"]
        with pytest.raises(McpToolError) as refused:
            copy.cancel(run_id)
        with pytest.raises(McpToolError) as busy:
            copy.launch("srv")
        running = app.status(run_id)["run"]["state"]
        (gate / "hold-0").unlink()
        ended = wait_for_mcp_terminal(app, run_id, timeout=60)
    finally:
        cancel_mcp_run_quietly(app, run_id)

    assert isinstance(latest, dict) and latest["run_id"] == "srv"
    assert f"run {run_id!r} belongs to the project it was launched in" in str(refused.value)
    assert f"(run_id {run_id!r}) in the project it was launched in; entry 'srv' names a copy" in (
        str(busy.value)
    )
    assert running == "running"
    assert ended == "succeeded"


@pytest.mark.integration
def test_recover_run_naming_a_copied_projects_catalog_leaves_the_originals_trainer_alone(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """With the original's MCP runner killed and its trainer still training, recover-run naming the copy's catalog is refused with the step back to the run's own tree and signals nothing, so the trainer finishes its trial."""
    gate = tmp_path / "gate"
    app, store, run_id, copy_catalog = _copy_during_mcp_run(tmp_path, gate)
    try:
        handle = store.get(run_id)
        assert handle is not None and handle.pid is not None
        os.kill(handle.pid, signal.SIGKILL)
        deadline = time.monotonic() + 30
        while not app.status(run_id)["run"]["recovery_required"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        refused = recover_run_cli(
            store.log_path(run_id).parent.parent, run_id, confirm=True, catalog=copy_catalog
        )
        (gate / "hold-0").unlink()
        (entry,) = (tmp_path / "proj" / "runs" / "t" / "attempts").glob("*.json")
        lifecycle = (
            tmp_path / "proj" / "runs" / "t" / "depth" / "attempts" / entry.stem
        ) / "attempt_lifecycle.json"
        while (ending := json.loads(lifecycle.read_text(encoding="utf-8")))["state"] != "exited":
            assert time.monotonic() < deadline + 30, ending
            time.sleep(0.05)
    finally:
        cancel_mcp_run_quietly(app, run_id)

    text = " ".join(refused.output.split())
    assert refused.exit_code != 0, refused.output
    assert f"a copy of run {run_id}'s tree {tmp_path / 'proj' / 'runs' / 't'}" in text
    assert "rerun without `--catalog`" in text
    assert ending["return_code"] == 0, ending


def _trainer_notice(old: Path, new: Path) -> str:
    """Spell the one-line notice a write prints after the trainer directory moved.

    :param Path old: Trainer directory before the move.
    :param Path new: Trainer directory after it.
    :return str: The notice.
    """
    return f"Trainer directory moved from {old} to {new}; the study now records the new place."


@pytest.mark.integration
@pytest.mark.parametrize("old_name,new_name", [("a/proj", "b/proj"), ("proj", "Proj")])
def test_a_project_moved_away_from_its_outside_workdir_continues_and_says_so_once(
    tmp_path: Path, old_name: str, new_name: str
) -> None:
    """With ``workdir`` outside the project, a moved project tops up; ``status`` before that writes nothing."""
    old = tmp_path / old_name
    config = _project(old, tmp_path / "gate", workdir=str(tmp_path / "data" / "runs"))
    _ok(_phasesweep(old, "run", str(config)))
    journal = tmp_path / "data" / "runs" / "t" / "study.journal"
    new = tmp_path / new_name
    new.parent.mkdir(parents=True, exist_ok=True)
    old.rename(new)

    recorded = journal.read_bytes()
    status = _ok(_phasesweep(new, "status", "experiment.yaml"))
    assert journal.read_bytes() == recorded
    assert "Trainer directory moved" not in status and "different config" not in status
    first = _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    assert first.count(_trainer_notice(old, new)) == 1
    assert "1 trial to run" in first and "2 already finished" in first
    again = _ok(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    assert "Trainer directory moved" not in again and "nothing to run" in again


@pytest.mark.integration
@pytest.mark.parametrize("execution", ["cwd: .", "inherit_env: none"], ids=["set", "unset"])
def test_a_renamed_project_beside_its_workdir_continues(
    tmp_path: Path, runs: PhasesweepRuns, execution: str
) -> None:
    """A renamed project whose ``workdir`` is its sibling reruns its interrupted trial without retraining a finished one, says so once naming both directories, and every command reads it."""
    gate = tmp_path / "gate"
    old = tmp_path / "projD"
    config = _project(old, gate, execution=execution, workdir=str(tmp_path / "runs"))
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _interrupt_trial_1(runs, config, gate, cwd=old)
    new = tmp_path / "projE"
    old.rename(new)

    first = _ok(_phasesweep(new, "run", "experiment.yaml"))
    status = _ok(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    winners = _ok(_phasesweep(new, "show-winners", "experiment.yaml"))
    report = _ok(_phasesweep(new, "prune", "experiment.yaml"))
    resumed = _ok(_phasesweep(new, *_FROM_LR))

    assert first.count(_trainer_notice(old, new)) == 1
    assert "1 of them a rerun, 1 at a time, 1 already finished" in first
    assert "trial 2 RERUN of trial 1" in first and "depth trial 0 RUNNING" not in first
    assert "depth: 2 of 2 trials" in status and "lr: 2 of 2 trials" in status
    assert f"# trial_dir: {tmp_path / 'runs' / 't' / 'depth'}/trial_0000" in winners
    assert "depth: delete 1 of 2 trial directories" in report
    assert "depth skipped: using its validated earlier winner" in resumed
    assert "1 trial to run" in resumed
    for output in (status, winners, report, resumed):
        assert "Trainer directory moved" not in output and "execution.cwd" not in output


@pytest.mark.integration
def test_a_workdir_moved_to_another_parent_is_refused_from_another_trainer_directory(
    tmp_path: Path,
) -> None:
    """A sweep whose `workdir` was its project's sibling, moved under another parent and continued from another project while the first still stands, is refused for its changed `execution.cwd` on every run instead of reported as a moved trainer directory."""
    home = tmp_path / "home"
    config = _project(home / "proj", tmp_path / "gate", workdir="../runs")
    _ok(_phasesweep(home / "proj", "run", str(config)))
    (tmp_path / "mnt").mkdir()
    (home / "runs").rename(tmp_path / "mnt" / "runs")
    other = _project(home / "proj2", tmp_path / "gate", workdir=str(tmp_path / "mnt" / "runs"))

    first = _refused(_phasesweep(home / "proj2", "run", str(other), *_TOP_UP))
    again = _refused(_phasesweep(home / "proj2", "run", str(other), *_TOP_UP))

    for refused in (first, again):
        assert "Changed: execution.cwd: " in refused
        assert f"fix: Restore execution.cwd to {home / 'proj'}, or set a new" in refused
        assert "Trainer directory moved" not in refused and "COMPLETE" not in refused


def _runs_moved_alone(tmp_path: Path) -> tuple[Path, Path]:
    """Run a sweep from ``base/projectA`` with ``workdir: ../runs``, then move ``base/runs`` alone under ``other``.

    :param Path tmp_path: The test's directory.
    :return tuple[Path, Path]: The first checkout, still standing, and the moved ``runs``' new parent.
    """
    project = tmp_path / "base" / "projectA"
    config = _project(project, tmp_path / "gate", execution="inherit_env: none", workdir="../runs")
    _ok(_phasesweep(project, "run", str(config)))
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "base" / "runs").rename(other / "runs")
    return project, other


@pytest.mark.integration
def test_a_workdir_moved_alone_is_refused_from_another_checkout_beside_it(tmp_path: Path) -> None:
    """A ``../runs`` workdir moved alone under another parent is refused from another checkout beside it while the first checkout stands, with the step naming that checkout's real path."""
    project, other = _runs_moved_alone(tmp_path)
    _project(
        other / "projectB", tmp_path / "gate", execution="inherit_env: none", workdir="../runs"
    )

    refused = _refused(_phasesweep(other / "projectB", "run", "experiment.yaml", *_TOP_UP))

    assert "Changed: execution.cwd: " in refused and "COMPLETE" not in refused
    assert f"run from {project}," in refused


@pytest.mark.integration
def test_a_refused_trainer_directory_stays_refused_after_a_retry_and_a_confirmed_prune(
    tmp_path: Path,
) -> None:
    """Neither the refused ``run`` of another checkout nor a confirmed ``prune`` from it records anything that lets that checkout's next ``run`` continue the study."""
    project, other = _runs_moved_alone(tmp_path)
    _project(
        other / "projectB", tmp_path / "gate", execution="inherit_env: none", workdir="../runs"
    )
    command = ("run", "experiment.yaml", *_TOP_UP)

    first = _refused(_phasesweep(other / "projectB", *command))
    again = _refused(_phasesweep(other / "projectB", *command))
    _phasesweep(other / "projectB", "prune", "experiment.yaml", "--confirm")
    after = _refused(_phasesweep(other / "projectB", *command))

    for refused in (first, again, after):
        assert f"run from {project}," in refused and "COMPLETE" not in refused


@pytest.mark.integration
@pytest.mark.parametrize(
    "execution,command",
    [("cwd: .", "run"), ("cwd: .", "prune"), ("inherit_env: none", "run")],
    ids=["set-run", "set-prune", "unset-run"],
)
def test_a_command_from_another_checkout_leaves_the_one_that_ran_the_sweep_able_to_continue(
    tmp_path: Path, execution: str, command: str
) -> None:
    """After a ``./runs`` workdir moved alone, a refused ``run`` or a confirmed ``prune`` from another checkout records no trainer directory for the studies, so the checkout that ran the sweep still continues, and the refusal's step names that checkout and the other place the name could mean."""
    project = tmp_path / "x" / "proj"
    config = _project(project, tmp_path / "gate", execution=execution)
    _ok(_phasesweep(project, "run", str(config)))
    elsewhere = tmp_path / "mnt"
    elsewhere.mkdir()
    (project / "runs").rename(elsewhere / "runs")
    moved = {"execution": execution, "workdir": str(elsewhere / "runs")}
    config.write_text(_config_text(**moved), encoding="utf-8")
    other = _project(tmp_path / "x" / "other", tmp_path / "gate", **moved)

    if command == "run":
        refused = _refused(_phasesweep(other.parent, "run", str(other), *_TOP_UP))
        assert "Changed: execution.cwd: " in refused and "COMPLETE" not in refused
        assert f"{project}, or set" in refused
        assert f"that directory is {elsewhere} instead." in refused
    else:
        _phasesweep(other.parent, "prune", str(other), "--confirm")
    resumed = _ok(_phasesweep(project, "run", str(config), *_TOP_UP))

    assert "1 trial to run" in resumed and "2 already finished" in resumed


@pytest.mark.integration
@pytest.mark.parametrize("moved", ["workdir-inside", "workdir-beside", "project-beside"])
def test_a_workdir_or_project_moved_out_of_their_layout_continues_from_the_same_trainer(
    tmp_path: Path, moved: str
) -> None:
    """A ``workdir`` moved alone under another parent and continued from the project that ran it, or a project moved out from beside its ``workdir``, continues with its finished trials, and only the moved trainer directory is announced as one."""
    project = tmp_path / "x" / "proj"
    elsewhere = tmp_path / "mnt"
    elsewhere.mkdir()
    if moved == "project-beside":
        config = _project(project, tmp_path / "gate", workdir=str(tmp_path / "x" / "runs"))
        _ok(_phasesweep(project, "run", str(config)))
        project.rename(elsewhere / "proj")
        resumed = _ok(_phasesweep(elsewhere / "proj", "run", "experiment.yaml", *_TOP_UP))
        assert resumed.count(_trainer_notice(project, elsewhere / "proj")) == 1
    else:
        workdir = "./runs" if moved == "workdir-inside" else "../runs"
        config = _project(project, tmp_path / "gate", workdir=workdir)
        _ok(_phasesweep(project, "run", str(config)))
        old = (project / workdir).resolve()
        old.rename(elsewhere / "runs")
        config.write_text(_config_text(workdir=str(elsewhere / "runs")), encoding="utf-8")
        resumed = _ok(_phasesweep(project, "run", str(config), *_TOP_UP))
        assert resumed.count(f"Artifact tree moved from {old / 't'} to") == 1
        assert "Trainer directory moved" not in resumed

    assert "1 trial to run" in resumed and "2 already finished" in resumed


@pytest.mark.integration
def test_commands_left_at_a_moved_workdir_create_nothing_there_so_the_corrected_one_continues(
    tmp_path: Path,
) -> None:
    """With an outside journal, a run, a ``--from-phase`` run, dry run, ``status`` and ``prune`` still naming the old ``workdir`` after ``./runs`` moved are refused with the missing tree and the step, writing nothing at the old place or in the journal, so the run with ``workdir`` corrected continues with every finished trial."""
    journal = tmp_path / "ext" / "phases.journal"
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate", storage=f"journal:///{journal}")
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _ok(_phasesweep(project, "run", str(config)))
    (tmp_path / "drive").mkdir()
    (project / "runs").rename(tmp_path / "drive" / "runs")
    before = journal.read_bytes()

    launched = _phasesweep(project, "run", "experiment.yaml", *_TOP_UP)
    refusals = [
        _refused(_phasesweep(project, *command))
        for command in (
            _FROM_LR,
            ("run", "--dry-run", "experiment.yaml"),
            ("status", "experiment.yaml"),
            ("prune", "experiment.yaml"),
        )
    ]

    assert launched.returncode == 1
    for refused in (_refused(launched), *refusals):
        assert (
            f"Artifact tree {project / 'runs' / 't'} is missing, but its journal {journal} "
            "holds 4 trials run in it. fix: Move the tree back, or set `workdir` to the "
            "directory that holds it now"
        ) in refused
    assert not (project / "runs").exists() and journal.read_bytes() == before
    config.write_text(
        _config_text(storage=f"journal:///{journal}", workdir=str(tmp_path / "drive" / "runs"))
        + _CHILD_PHASE,
        encoding="utf-8",
    )
    resumed = _ok(_phasesweep(project, "run", "experiment.yaml", *_TOP_UP))
    assert resumed.count(f"Artifact tree moved from {project / 'runs' / 't'} to") == 1
    assert "1 trial to run" in resumed and "2 already finished" in resumed


@pytest.mark.integration
@pytest.mark.parametrize("reached", ["studies", "binding"])
def test_a_runs_directory_moved_out_continues_after_its_move_reached_only_some_records(
    tmp_path: Path, reached: str
) -> None:
    """With ``execution.cwd`` unset, a ``./runs`` moved out of its project continues from that project after the move reached only the studies (a run interrupted before the binding) or only the binding (a confirmed prune started elsewhere, which cannot tell the project from the moved tree's new parent), and ends recorded on the new root."""
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate", execution="inherit_env: none")
    _ok(_phasesweep(project, "run", str(config)))
    drive = tmp_path / "drive"
    drive.mkdir()
    (project / "runs").rename(drive / "runs")
    config.write_text(
        _config_text(execution="inherit_env: none", workdir=str(drive / "runs")), encoding="utf-8"
    )
    old, new = str(project / "runs" / "t"), str(drive / "runs" / "t")
    if reached == "studies":
        ledger = validate_ledger(load_experiment(config))
        for studies in open_existing_studies(ledger).values():
            for study in studies:
                _claim_study_artifact_root(study, ledger.experiment, trainer=project)
    else:
        pruned = _ok(_phasesweep(tmp_path, "prune", str(config), "--confirm"))
        assert pruned.count("Artifact tree moved") == 1
    binding = json.loads(
        (drive / "runs" / "t" / "artifact_root_binding.json").read_text(encoding="utf-8")
    )
    assert (binding["artifact_root"], _study_roots(config)) == (
        (old, {new}) if reached == "studies" else (new, {old})
    )

    status = _ok(_phasesweep(project, "status", "experiment.yaml", "--trials"))
    resumed = _ok(_phasesweep(project, "run", "experiment.yaml", *_TOP_UP))

    assert "depth: 2 of 2 trials" in status and "execution.cwd" not in status
    assert "1 trial to run" in resumed and "2 already finished" in resumed
    assert resumed.count("Artifact tree moved") == (1 if reached == "studies" else 0)
    assert "Trainer directory moved" not in resumed
    assert _study_roots(config) == {new}


def _study_roots(config: Path) -> set[object]:
    """Read the artifact root every study of a config's ledger records.

    :param Path config: The config file.
    :return set[object]: The recorded roots.
    """
    ledger = validate_ledger(load_experiment(config))
    return {
        study.user_attrs.get(ARTIFACT_ROOT_ATTR)
        for studies in open_existing_studies(ledger).values()
        for study in studies
    }


#: A second phase, inheriting the depth winner, appended to the phases list that ends a config.
_CHILD_PHASE = """\
  - name: lr
    gpu_policy: none
    inherits: [depth]
    n_trials: 2
    sampler: {type: random, seed: 0}
    search_space:
      optimizer.lr: {type: float, low: 0.0001, high: 0.001, log: true}
"""

#: Reruns from the second phase with one more trial, carrying the first phase's winner.
_FROM_LR = ("run", "experiment.yaml", "--from-phase", "lr", "--set", "phases[lr].n_trials=3")


@pytest.mark.integration
@pytest.mark.parametrize("execution", ["cwd: .", "inherit_env: none"], ids=["set", "unset"])
def test_a_winner_carried_past_a_moved_trainer_directory_stays_usable(
    tmp_path: Path, execution: str
) -> None:
    """A ``--from-phase`` run after the trainer directory moved carries the skipped winner under the new directory, so every later ``--from-phase`` run accepts it."""
    old = tmp_path / "a" / "proj"
    config = _project(
        old, tmp_path / "gate", execution=execution, workdir=str(tmp_path / "data" / "runs")
    )
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)

    first = _ok(_phasesweep(new, *_FROM_LR))
    again = _ok(_phasesweep(new, *_FROM_LR))

    assert first.count(_trainer_notice(old, new)) == 1 and "1 trial to run" in first
    assert "depth skipped: using its validated earlier winner" in again
    assert "nothing to run" in again and "already publishes these winners" in again


@pytest.mark.integration
def test_an_in_memory_winner_can_be_carried_after_its_workdir_moves(tmp_path: Path) -> None:
    """A moved workdir keeps the published parent winner usable across processes without a ledger."""
    project = tmp_path / "project"
    config = _project(project, tmp_path / "gate", storage="null")
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _ok(_phasesweep(project, "run", config.name))

    resume = ("run", config.name, "--from-phase", "lr")
    assert "depth skipped: using its validated earlier winner" in _ok(
        _phasesweep(project, *resume, "--dry-run")
    )
    trials = {path.name for path in (project / "runs" / "t" / "depth").glob("trial_*")}
    assert len(trials) == 2

    disk = tmp_path / "disk"
    disk.mkdir()
    moved = (project / "runs").rename(disk / "runs")
    relocated = (*resume, "--set", "workdir=../disk/runs")
    changed = _refused(_phasesweep(project, *relocated, "--set", "metric.goal=maximize"))
    assert "without --from-phase to start every phase again" in changed
    for command in ((*relocated, "--dry-run"), relocated):
        result = _ok(_phasesweep(project, *command))
        assert "depth skipped: using its validated earlier winner" in result
    assert {path.name for path in (moved / "t" / "depth").glob("trial_*")} == trials

    # Carrying the winner into the new publication preserves it on the return trip.
    moved.rename(project / "runs")
    assert "depth skipped: using its validated earlier winner" in _ok(
        _phasesweep(project, *resume, "--dry-run")
    )


#: Raises the second phase's budget to four trials, past the three a test's runs recorded.
_LR_TO_4 = ("--set", "phases[lr].n_trials=4")


def _reads_agree_with_the_next_run(project: Path) -> None:
    """Require every read of the project's sweep to judge it as the next ``run`` does, writing nothing.

    A changed reading adopts the finished trials, and a ``--from-phase`` run under it is sent to
    re-read the skipped phase rather than to rename it.

    :param Path project: Project directory holding ``experiment.yaml`` and ``runs``.
    """
    journal = project / "runs" / "t" / "study.journal"
    recorded = journal.read_bytes()
    dry = ("run", "experiment.yaml", "--dry-run")
    from_lr = (*dry, "--from-phase", "lr", *_LR_TO_4)
    for command in (
        ("validate", "experiment.yaml"),
        dry,
        from_lr,
        ("status", "experiment.yaml"),
        ("status", "experiment.yaml", "--trials"),
        ("show-winners", "experiment.yaml"),
        ("prune", "experiment.yaml"),
    ):
        output = _ok(_phasesweep(project, *command))
        assert "different config" not in output and "Historical" not in output, command
        assert "config_matches_current: false" not in output, command
    status = _ok(_phasesweep(project, "status", "experiment.yaml"))
    assert "winner_config_matches_current: true" in status
    flipped = ("--set", "metric.goal=maximize")
    assert "no kept trial would retrain" in _ok(_phasesweep(project, *dry, *flipped))
    reselect = _refused(_phasesweep(project, *from_lr, *flipped))
    assert "'depth' was selected under different reading settings" in reselect
    assert "fix: Run with `--from-phase depth` to re-read" in reselect
    assert journal.read_bytes() == recorded


@pytest.mark.integration
@pytest.mark.parametrize("execution", ["cwd: .", "inherit_env: none"], ids=["set", "unset"])
def test_a_workdir_continued_on_another_parent_and_moved_back_reads_as_the_next_run(
    tmp_path: Path, execution: str
) -> None:
    """A ``./runs`` moved alone to another parent, continued there from the project that ran it and moved back, is judged by every read as the next run judges it; a trainer started elsewhere is still refused with a step that continues when followed, and the run from the project reuses every finished trial, carrying the first phase's winner into the second phase whose budget was raised."""
    project = tmp_path / "p0" / "proj"
    config = _project(project, tmp_path / "gate", execution=execution)
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _ok(_phasesweep(project, "run", str(config)))
    drive = tmp_path / "p1"
    drive.mkdir()
    (project / "runs").rename(drive / "runs")
    raised = _CHILD_PHASE.replace("n_trials: 2", "n_trials: 3")
    config.write_text(_config_text(execution=execution) + raised, encoding="utf-8")
    away = _ok(_phasesweep(project, "run", str(config), "--set", f"workdir={drive / 'runs'}"))
    assert "lr 1 trial to run" in away
    (drive / "runs").rename(project / "runs")

    _reads_agree_with_the_next_run(project)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if execution == "inherit_env: none":
        refused = _refused(_phasesweep(elsewhere, "run", str(config), "--dry-run"))
        assert f"run from {project}, or set" in refused
    else:
        moved = ("run", "experiment.yaml", "--dry-run", "--set")
        refused = _refused(_phasesweep(project, *moved, f"execution.cwd={elsewhere}"))
        assert f"fix: Restore execution.cwd to {project}, or set" in refused
        _ok(_phasesweep(project, *moved, f"execution.cwd={project}"))
    resumed = _ok(_phasesweep(project, "run", "experiment.yaml", "--from-phase", "lr", *_LR_TO_4))

    assert "depth skipped: using its validated earlier winner" in resumed
    assert "1 trial to run" in resumed and "Trainer directory moved" not in resumed


@pytest.mark.integration
def test_a_workdir_moved_into_its_project_from_another_disk_reads_as_the_next_run(
    tmp_path: Path,
) -> None:
    """A sweep whose ``workdir`` lay on another disk, moved into its project and named ``./runs`` there, is judged by every read as the next run judges it, and that run reuses every finished trial."""
    project = tmp_path / "proj"
    disk = tmp_path / "disk" / "runs"
    config = _project(project, tmp_path / "gate", execution="inherit_env: none", workdir=str(disk))
    config.write_text(config.read_text(encoding="utf-8") + _CHILD_PHASE, encoding="utf-8")
    _ok(_phasesweep(project, "run", str(config)))
    disk.rename(project / "runs")
    config.write_text(_config_text(execution="inherit_env: none") + _CHILD_PHASE, encoding="utf-8")

    _reads_agree_with_the_next_run(project)
    resumed = _ok(_phasesweep(project, "run", "experiment.yaml", *_FROM_LR[-2:]))

    assert "lr 1 trial to run" in resumed and "4 from a previous run" in resumed


@pytest.mark.integration
@pytest.mark.parametrize("reuse_old_path", [False, True], ids=["vacant", "reused"])
def test_status_uses_the_trainer_directory_a_confirmed_prune_recorded(
    tmp_path: Path, reuse_old_path: bool
) -> None:
    """Both status formats accept the moved trainer after prune records its new directory."""
    old, new = tmp_path / "old", tmp_path / "new"
    workdir = tmp_path / "data" / "runs"
    config = _project(old, tmp_path / "gate", workdir=str(workdir))
    _ok(_phasesweep(old, "run", str(config)))
    old.rename(new)
    moved_config = str(new / config.name)
    pruned = _ok(_phasesweep(new, "prune", moved_config, "--confirm"))
    assert _trainer_notice(old, new) in pruned
    if reuse_old_path:
        old.mkdir()

    journal = workdir / "t" / "study.journal"
    recorded = journal.read_bytes()
    for options in ((), ("--trials",)):
        explicit = _ok(_phasesweep(tmp_path, "status", moved_config, *options))
        implicit = _ok(
            _phasesweep(new, "status", moved_config, *options, "--set", "execution.cwd=null")
        )
        for output in (explicit, implicit):
            assert "Changed: execution.cwd:" not in output
            assert "Restore execution.cwd" not in output
    assert journal.read_bytes() == recorded


@pytest.mark.integration
def test_a_confirmed_prune_leaves_an_unset_cwd_move_to_the_next_run(tmp_path: Path) -> None:
    """With ``execution.cwd`` unset, prune started elsewhere records no trainer directory, so the next run from the moved project records the move."""
    old = tmp_path / "a" / "proj"
    config = _project(
        old,
        tmp_path / "gate",
        execution="inherit_env: none",
        workdir=str(tmp_path / "data" / "runs"),
    )
    _ok(_phasesweep(old, "run", str(config)))
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)
    moved_config = str(new / config.name)

    pruned = _ok(_phasesweep(tmp_path, "prune", moved_config, "--confirm"))
    assert "delete 1 of 2 trial directories" in pruned and "Trainer directory moved" not in pruned
    first = _ok(_phasesweep(new, "run", moved_config, *_TOP_UP))
    assert first.count(_trainer_notice(old, new)) == 1 and "1 trial to run" in first


@pytest.mark.integration
def test_an_experiment_built_in_python_follows_its_moved_trainer_directory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An Experiment built in Python continues after its trainer directory moved, saying so once."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate", workdir=str(tmp_path / "data" / "runs"))
    run_experiment(Experiment.model_validate(load_experiment(config).model_dump()))
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)
    moved = load_experiment(new / "experiment.yaml").model_dump()
    moved["phases"][0]["n_trials"] = 3
    caplog.set_level(logging.INFO)

    run_experiment(Experiment.model_validate(moved))
    assert caplog.text.count(_trainer_notice(old, new)) == 1
    caplog.clear()
    run_experiment(Experiment.model_validate(moved))
    assert "Trainer directory moved" not in caplog.text


@pytest.mark.integration
def test_a_dry_run_before_a_moved_trainer_directory_is_recorded_adopts_its_trials(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A changed reading adopts the kept trials of a study whose trainer directory moved, before any run records the move."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate", workdir=str(tmp_path / "data" / "runs"))
    run_experiment(load_experiment(config))
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)
    moved = load_experiment(new / "experiment.yaml")
    flipped = moved.model_copy(
        update={"metric": moved.metric.model_copy(update={"goal": "maximize"})}
    )
    caplog.set_level(logging.INFO)

    run_experiment(flipped, dry_run=True)

    assert plan_total(caplog) == "would launch 0 trials across 0 phases"


@pytest.mark.integration
def test_a_trainer_started_beside_its_still_present_directory_is_refused_with_that_directory(
    tmp_path: Path,
) -> None:
    """A recorded trainer directory that still exists is another start, and the fix names it."""
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate", workdir=str(tmp_path / "data" / "runs"))
    _ok(_phasesweep(project, "run", str(config)))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    refused = _refused(
        _phasesweep(project, "run", str(config), "--set", f"execution.cwd={elsewhere}")
    )

    assert "Changed: execution.cwd:" in refused and 'elsewhere".' in refused
    assert f"fix: Restore execution.cwd to {project}, or set a new `experiment` name" in refused


@pytest.mark.integration
def test_a_project_moved_away_from_its_workdir_is_told_to_move_the_workdir_along(
    tmp_path: Path,
) -> None:
    """A project moved away while its ``./runs`` stayed is refused like a trainer started elsewhere, since the directory holding the ``workdir`` still stands, and following the step's last sentence continues the study."""
    project = tmp_path / "proj"
    first = _project(project, tmp_path / "gate", execution="inherit_env: none")
    _ok(_phasesweep(project, "run", str(first)))
    moved = tmp_path / "moved"
    config = _project(
        moved, tmp_path / "gate", execution="inherit_env: none", workdir=str(project / "runs")
    )

    refused = _refused(_phasesweep(moved, "run", str(config), *_TOP_UP))

    assert (
        f"run from {project}, or set execution.cwd to it, or set a new `experiment` name to "
        "start a fresh study. If the project moved away from its `workdir`, move the `workdir` "
        "along with it instead." in refused
    )

    (project / "runs").rename(moved / "runs")
    config.write_text(_config_text(execution="inherit_env: none"), encoding="utf-8")
    resumed = _ok(_phasesweep(moved, "run", str(config), *_TOP_UP))

    assert "1 trial to run" in resumed and "2 already finished" in resumed


@pytest.mark.integration
def test_status_with_an_unavailable_current_trainer_directory_names_the_recorded_one(
    tmp_path: Path,
) -> None:
    """An unavailable configured cwd preserves the recorded-directory diagnostic in both status views."""
    project = tmp_path / "proj"
    workdir = tmp_path / "data" / "runs"
    config = _project(project, tmp_path / "gate", workdir=str(workdir))
    _ok(_phasesweep(project, "run", str(config)))
    journal = workdir / "t" / "study.journal"
    recorded = journal.read_bytes()
    missing = tmp_path / "missing"

    for options in ((), ("--trials",)):
        output = _ok(
            _phasesweep(
                project, "status", str(config), *options, "--set", f"execution.cwd={missing}"
            )
        )
        assert "Changed: execution.cwd:" in output
        assert f"fix: Restore execution.cwd to {project}," in output
        assert journal.read_bytes() == recorded
        assert not missing.exists()


@pytest.mark.integration
def test_recover_run_after_a_move_needs_the_catalog_and_never_touches_the_old_place(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """An interrupted MCP run is refused with a step after a move, recovered with ``--catalog``, and the old path stays absent."""
    gate = tmp_path / "gate"
    old = tmp_path / "a" / "proj"
    config = _project(old, gate)
    _interrupt_trial_1(runs, config, gate)
    (generation,) = (path.name for path in (old / "runs" / "t" / "generations").iterdir())
    _app, registry, store = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": config}))
    stage_dead_run(store, generation, config, "srv", cleanup_uncertain=False)
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)
    catalog = write_mcp_catalog(tmp_path, {"srv": new / "experiment.yaml"}, filename="moved.yaml")

    refused = recover_run_cli(registry.state_dir, generation, confirm=True)
    assert refused.exit_code != 0, refused.output
    text = " ".join(refused.output.split())
    assert f"config {old / 'experiment.yaml'} no longer exists" in text
    assert "--catalog CATALOG" in text
    assert not old.exists()

    recovered = recover_run_cli(registry.state_dir, generation, confirm=True, catalog=catalog)
    assert recovered.exit_code == 0, recovered.output
    assert not old.exists()
    assert store.status_path(generation).exists()


@pytest.mark.integration
def test_recover_run_without_its_catalog_leaves_a_new_project_at_the_old_path_alone(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A new project at a renamed project's old path holds no generation of the run, so recover-run without ``--catalog`` refuses with the step and creates nothing there; with the catalog naming the renamed project it recovers the run."""
    gate = tmp_path / "gate"
    old = tmp_path / "proj"
    config = _project(old, gate)
    _interrupt_trial_1(runs, config, gate)
    (generation,) = (path.name for path in (old / "runs" / "t" / "generations").iterdir())
    _app, registry, store = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": config}))
    stage_dead_run(store, generation, config, "srv", cleanup_uncertain=False)
    renamed = tmp_path / "proj-old"
    old.rename(renamed)
    _project(old, gate)
    before = sorted(old.rglob("*"))
    catalog = write_mcp_catalog(
        tmp_path, {"srv": renamed / "experiment.yaml"}, filename="renamed.yaml"
    )

    refused = recover_run_cli(registry.state_dir, generation, confirm=True)
    after = sorted(old.rglob("*"))
    recovered = recover_run_cli(registry.state_dir, generation, confirm=True, catalog=catalog)

    text = " ".join(refused.output.split())
    assert refused.exit_code != 0, refused.output
    assert f"artifact tree {old / 'runs' / 't'} holds no generation {generation}" in text
    assert "--catalog CATALOG" in text
    assert after == before
    assert recovered.exit_code == 0, recovered.output
    assert store.status_path(generation).exists()


def _stage_killed_run(tmp_path: Path, *, later: bool) -> tuple[Path, Registry, RunStore, RunHandle]:
    """Stage an MCP run of ``proj`` whose runner was killed before its claim.

    :param Path tmp_path: The test's scratch directory; the project is ``proj`` there.
    :param bool later: Run a CLI sweep first, whose generation the run records as current at
        its launch.
    :return tuple[Path, Registry, RunStore, RunHandle]: The config, the project's catalog, its
        store and the run.
    """
    config = _project(tmp_path / "proj", tmp_path / "gate")
    prior = None
    if later:
        _ok(_phasesweep(config.parent, "run", str(config)))
        (prior,) = (path.name for path in (config.parent / "runs" / "t" / "generations").iterdir())
    _app, registry, store = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": config}))
    handle = make_dead_run_handle(
        run_id="srv-killed-before-claim",
        experiment_id="srv",
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        config_path=str(config),
    )
    handle = replace(handle, prior_generation_id=prior)
    store.create(handle)
    store.config_snapshot_path(handle.run_id).write_bytes(config.read_bytes())
    return config, registry, store, handle


@pytest.mark.integration
def test_recover_run_without_its_catalog_recovers_a_runner_killed_before_its_claim_in_place(
    tmp_path: Path,
) -> None:
    """A runner killed before claiming a generation leaves its tree holding the one current at its launch, so recover-run without ``--catalog`` recovers the run in place."""
    _config, registry, store, handle = _stage_killed_run(tmp_path, later=True)

    recovered = recover_run_cli(registry.state_dir, handle.run_id, confirm=True)

    assert recovered.exit_code == 0, recovered.output
    assert store.status_path(handle.run_id).exists()


@pytest.mark.integration
def test_recover_run_through_a_copy_taken_before_the_run_is_refused_once_its_project_is_renamed(
    tmp_path: Path,
) -> None:
    """A copy taken before a run holds the generation current at its launch but not the run's own, so once the project the run claimed in is renamed, recover-run through the copy's catalog is refused and records nothing, and the renamed project's catalog recovers the run."""
    config, registry, store, handle = _stage_killed_run(tmp_path, later=True)
    shutil.copytree(config.parent, tmp_path / "copy")
    claim_run_generation(handle)
    store.mark_cleanup_uncertain(handle)
    renamed = tmp_path / "proj-renamed"
    config.parent.rename(renamed)
    copy = write_mcp_catalog(
        tmp_path, {"srv": tmp_path / "copy" / "experiment.yaml"}, filename="c.yaml"
    )
    catalog = write_mcp_catalog(tmp_path, {"srv": renamed / "experiment.yaml"}, filename="r.yaml")

    refused = recover_run_cli(registry.state_dir, handle.run_id, confirm=True, catalog=copy)
    untouched = store.cleanup_uncertain_path(handle.run_id).exists()
    unrecorded = not store.status_path(handle.run_id).exists()
    recovered = recover_run_cli(registry.state_dir, handle.run_id, confirm=True, catalog=catalog)

    text = " ".join(refused.output.split())
    assert refused.exit_code == 1, text
    assert f"names artifact tree {tmp_path / 'copy' / 'runs' / 't'}, which does not hold" in text
    assert f"Point the entry's config at the project that holds generation {handle.run_id}" in text
    assert untouched and unrecorded
    assert recovered.exit_code == 0, recovered.output
    assert store.status_path(handle.run_id).is_file()


@pytest.mark.integration
@pytest.mark.parametrize("later", [False, True], ids=["first-run", "later-run"])
def test_recover_run_sends_a_run_killed_before_its_claim_back_to_where_it_launched(
    tmp_path: Path, later: bool
) -> None:
    """A run killed before its claim leaves no generation of its own, and the one current at its launch is in every copy taken before it, so a catalog naming a copy, another project or the renamed project is refused with a step that works: rerun without ``--catalog`` while a later run's project stands where it launched, else move the project back and recover it there, where a first run, which left no tree, is recovered once its empty directory says so."""
    config, registry, store, handle = _stage_killed_run(tmp_path, later=later)
    project, renamed = config.parent, tmp_path / "proj-renamed"
    shutil.copytree(project, tmp_path / "copy")
    _project(tmp_path / "other", tmp_path / "gate")
    back = (
        f"move the project back to where the run launched it, with its config at {config}, "
        "and rerun with a catalog whose entry names it there."
    )
    in_place = f"Rerun without `--catalog`: the run's project is still at {project}, where the"
    standing = in_place if later else back
    texts: dict[Path, str] = {}
    for elsewhere in (tmp_path / "copy", tmp_path / "other", renamed):
        if elsewhere == renamed:
            followed = recover_run_cli(registry.state_dir, handle.run_id)
            project.rename(renamed)
        catalog = write_mcp_catalog(
            tmp_path, {"srv": elsewhere / "experiment.yaml"}, filename=f"{elsewhere.name}.yaml"
        )
        refused = recover_run_cli(registry.state_dir, handle.run_id, confirm=True, catalog=catalog)
        assert refused.exit_code == 1, refused.output
        texts[elsewhere] = " ".join(refused.output.split())
    unrecorded = not store.status_path(handle.run_id).exists()
    renamed.rename(project)
    if not later:
        (project / "runs" / "t").mkdir(parents=True)
    recovered = recover_run_cli(
        registry.state_dir, handle.run_id, confirm=True, catalog=registry.catalog_path
    )

    for elsewhere, text in texts.items():
        assert f"{elsewhere / 'runs' / 't'}, which does not hold run {handle.run_id}." in text
        assert (back if elsewhere == renamed else standing) in text, text
    assert (followed.exit_code == 0) is later, followed.output
    assert unrecorded
    assert recovered.exit_code == 0, recovered.output
    assert store.status_path(handle.run_id).is_file()
