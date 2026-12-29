"""A moved or renamed project keeps working: separate ``phasesweep`` processes, the tree moved between them."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment
from phasesweep.mcp.errors import McpToolError
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.tools import PhaseSweepMCP
from tests.conftest import console_script, copy_fake_train, write_trainer
from tests.mcp_helpers import (
    cancel_mcp_run_quietly,
    make_mcp_app,
    patch_popen_capture,
    runner_argv,
    runner_main,
    stage_dead_run,
    wait_for_mcp_terminal,
    write_mcp_catalog,
)
from tests.recovery_helpers import PhasesweepRuns, recover_run_cli

#: Raises the depth phase's budget by one trial over the config's two.
_TOP_UP = ("--set", "phases[depth].n_trials=3")

#: The shipped example's ledger: in the project, beside the tree rather than inside it.
_BESIDE_TREE = "journal:///./runs/phases.journal"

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

_CARRIED = "depth skipped: using its validated earlier winner"


def _config_text(
    *,
    experiment: str = "t",
    storage: str = "auto",
    execution: str = "cwd: .",
    env: str = "",
    workdir: str = "./runs",
) -> str:
    """Spell a config that names its tree, trainer and ledger relative to itself.

    :param str experiment: Experiment name.
    :param str storage: The ``storage`` value as YAML, so ``null`` keeps no ledger.
    :param str execution: The body of the ``execution`` block, one line.
    :param str env: Extra top-level YAML, such as an ``env`` block.
    :param str workdir: The ``workdir`` value, defaults to ``./runs`` beside the config.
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
  - name: depth
    gpu_policy: none
    n_trials: 2
    sampler: {{type: random, seed: 0}}
    search_space:
      model.n_layers: {{type: categorical, choices: [6, 8, 10]}}
"""


def _project(directory: Path, gate: Path, *, child: bool = False, **config: str) -> Path:
    """Write a project whose trainer holds trial N while ``gate/hold-N`` exists.

    :param Path directory: The project directory, created here.
    :param Path gate: Directory of hold files, outside the project.
    :param bool child: Append the second phase, which inherits the first one's winner.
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
    path.write_text(_config_text(**config) + (_CHILD_PHASE if child else ""), encoding="utf-8")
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


def _output(result: subprocess.CompletedProcess[str], *, success: bool = True) -> str:
    """Check the command's outcome and return its output with whitespace collapsed.

    :param subprocess.CompletedProcess[str] result: The finished command.
    :param bool success: Whether the command should exit zero.
    :return str: Its stdout and stderr, each run of whitespace one space.
    """
    output = " ".join((result.stdout + result.stderr).split())
    assert (result.returncode == 0) is success, output
    return output


def _bound_root(project: Path) -> str:
    """Read the artifact root the tree's binding records.

    :param Path project: Project directory holding ``runs``.
    :return str: The recorded root.
    """
    binding = project / "runs" / "t" / "artifact_root_binding.json"
    recorded = json.loads(binding.read_text(encoding="utf-8"))["artifact_root"]
    assert isinstance(recorded, str)
    return recorded


def _notice(old: Path, new: Path) -> str:
    """Spell the one-line notice a write prints after a project moved with its tree."""
    return f"The artifact tree's records now name {new / 'runs' / 't'}, not {old / 'runs' / 't'}."


def _trainer_notice(old: Path, new: Path) -> str:
    """Spell the one-line notice a write prints after the trainer directory moved."""
    return f"The study's records now name the trainer directory {new}, not {old}."


def _trainer_change(recorded: Path, current: Path) -> str:
    """Spell the entry a refused change of trainer directory lists."""
    return f"trainer directory: {recorded} -> {current}"


def _copy_refusal(copy: Path, original: Path, shared: str) -> str:
    """Spell the refusal of a copy that shares ``shared`` with its standing original."""
    return (
        f"Artifact root '{copy / 'runs' / 't'}' is a copy of '{original / 'runs' / 't'}', "
        f"which still stands, and shares its {shared}."
    )


def _wait(condition: Callable[[], bool], what: str) -> None:
    """Poll ``condition`` for up to a minute, failing with ``what`` it waited for."""
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.05)


def _trainer_ending(project: Path) -> dict[str, object]:
    """Wait for the project's one unrecorded trainer to exit and return its lifecycle record."""
    (entry,) = (project / "runs" / "t" / "attempts").glob("*.json")
    lifecycle = (
        project / "runs" / "t" / "depth" / "attempts" / entry.stem / "attempt_lifecycle.json"
    )
    record: dict[str, object] = {}

    def exited() -> bool:
        record.update(json.loads(lifecycle.read_text(encoding="utf-8")))
        return record["state"] == "exited"

    _wait(exited, "the trainer exited")
    return record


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


def _train_trial_1(runs: PhasesweepRuns, config: Path, gate: Path) -> subprocess.Popen[str]:
    """Start ``config`` and return its controller once trial 1 trains, held by ``gate/hold-1``."""
    (gate / "hold-1").touch()
    live = runs.spawn(config)
    _wait(lambda: (gate / "reached-1").exists() or live.poll() is not None, "trial 1 started")
    assert live.poll() is None, runs.log.read_text()
    return live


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

    output = _output(_phasesweep(new, "run", "experiment.yaml"))

    assert "trial 2 RERUN of trial 1" in output and "in trial 1's directory" in output
    (directory,) = (new / "runs" / "t" / "depth").glob("trial_00001__*")
    trainer_input = (directory / "trainer_config.yaml").read_text(encoding="utf-8")
    assert f"output_dir: {directory}/ckpt" in trainer_input
    assert "2 of 2 trials" in _output(_phasesweep(new, "status", "experiment.yaml", "--trials"))


@pytest.mark.integration
def test_reads_after_a_move_write_nothing_and_a_confirmed_prune_records_it(
    tmp_path: Path,
) -> None:
    """``status``, ``show-winners`` and a prune report leave the old root recorded; ``--confirm`` moves it."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate")
    _output(_phasesweep(old, "run", str(config)))
    new = tmp_path / "b"
    old.rename(new)

    status = _output(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    winners = _output(_phasesweep(new, "show-winners", "experiment.yaml"))
    report = _output(_phasesweep(new, "prune", "experiment.yaml"))

    assert "2 of 2 trials" in status
    assert f"# trial_dir: {new / 'runs' / 't' / 'depth'}/trial_0000" in winners
    assert "delete 1 of 2 trial directories" in report
    assert _bound_root(new) == str(old / "runs" / "t")
    assert _notice(old, new) in _output(_phasesweep(new, "prune", "experiment.yaml", "--confirm"))
    assert _bound_root(new) == str(new / "runs" / "t")


@pytest.mark.integration
def test_an_external_ledger_follows_its_moved_tree_and_refuses_a_copy(tmp_path: Path) -> None:
    """A tree renamed, if only in case, away from an unmoved ``storage:`` ledger continues, and a copy taken before the rename is refused."""
    ledger = tmp_path / "ledger" / "studies.journal"
    old = tmp_path / "proj"
    config = _project(old, tmp_path / "gate", storage=f"journal:///{ledger}")
    _output(_phasesweep(old, "run", str(config)))
    copy = tmp_path / "copy"
    shutil.copytree(old, copy)
    new = tmp_path / "Proj"
    old.rename(new)

    moved = _output(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    refused = _output(_phasesweep(copy, "run", "experiment.yaml", *_TOP_UP), success=False)

    assert moved.count(_notice(old, new)) == 1 and "1 trial to run" in moved
    # A case-insensitive filesystem still finds the renamed original at the copy's recorded root.
    if (old / "runs" / "t").exists():
        assert _copy_refusal(copy, old, "journal") in refused
    else:
        assert f"ran in artifact root '{new / 'runs' / 't'}'" in refused
    assert _bound_root(copy) == str(old / "runs" / "t")


@pytest.mark.integration
def test_a_tree_renamed_to_another_experiment_is_refused(tmp_path: Path) -> None:
    """Renaming the experiment's directory and name together does not adopt the tree."""
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate")
    _output(_phasesweep(project, "run", str(config)))
    (project / "runs" / "t").rename(project / "runs" / "u")
    config.write_text(_config_text(experiment="u"), encoding="utf-8")

    refused = _output(_phasesweep(project, "run", "experiment.yaml"), success=False)

    assert "was created for experiment 't', not 'u'" in refused


@pytest.mark.integration
def test_a_copied_tree_with_its_own_journal_continues_as_a_fork(tmp_path: Path) -> None:
    """A copy whose journal is in its tree and the original each continue on their own ledger."""
    original = tmp_path / "proj"
    config = _project(original, tmp_path / "gate")
    _output(_phasesweep(original, "run", str(config)))
    fork = tmp_path / "fork"
    shutil.copytree(original, fork)

    forked = _output(_phasesweep(fork, "run", "experiment.yaml", *_TOP_UP))
    kept = _output(_phasesweep(original, "run", "experiment.yaml", *_TOP_UP))

    assert "1 trial to run" in forked and "1 trial to run" in kept
    assert _bound_root(fork) == str(fork / "runs" / "t")
    assert _bound_root(original) == str(original / "runs" / "t")


@pytest.mark.integration
def test_a_copy_sharing_the_originals_lock_needs_an_independent_copy(tmp_path: Path) -> None:
    """A hard-linked copy is refused, since its writes would land in the original's journal, and a real copy of it continues."""
    original = tmp_path / "proj"
    config = _project(original, tmp_path / "gate")
    _output(_phasesweep(original, "run", str(config)))
    backup = tmp_path / "backup"
    shutil.copytree(original, backup, copy_function=os.link)
    journal = original / "runs" / "t" / "study.journal"
    before = journal.read_bytes()

    refused = _output(_phasesweep(backup, "run", "experiment.yaml", *_TOP_UP), success=False)
    independent = tmp_path / "independent"
    shutil.copytree(backup, independent)

    assert _copy_refusal(backup, original, "experiment lock") in refused
    assert "1 trial to run" in _output(_phasesweep(independent, "run", "experiment.yaml", *_TOP_UP))
    assert journal.read_bytes() == before


@pytest.mark.integration
@pytest.mark.parametrize("linked", [False, True], ids=["renamed", "link-left-behind"])
def test_a_renamed_project_with_its_journal_beside_the_tree_continues(
    tmp_path: Path, runs: PhasesweepRuns, linked: bool
) -> None:
    """A renamed project whose journal sits beside its tree reruns its interrupted trial without retraining a finished one, says so once, and every command reads it, also when a link to the new place stands at the old one."""
    gate = tmp_path / "gate"
    old = tmp_path / "proj"
    config = _project(old, gate, child=True, storage=_BESIDE_TREE)
    _interrupt_trial_1(runs, config, gate)
    new = tmp_path / "renamed"
    old.rename(new)
    if linked:
        old.symlink_to(new)

    first = _output(_phasesweep(new, "run", "experiment.yaml"))
    status = _output(_phasesweep(new, "status", "experiment.yaml", "--trials"))
    winners = _output(_phasesweep(new, "show-winners", "experiment.yaml"))
    report = _output(_phasesweep(new, "prune", "experiment.yaml"))
    resumed = _output(_phasesweep(new, *_FROM_LR))

    assert first.count(_notice(old, new)) == 1
    assert "1 of them a rerun, 1 at a time, 1 already finished" in first
    assert "trial 2 RERUN of trial 1" in first and "depth trial 0 RUNNING" not in first
    assert _bound_root(new) == str(new / "runs" / "t")
    assert "depth: 2 of 2 trials" in status and "lr: 2 of 2 trials" in status
    assert f"# trial_dir: {new / 'runs' / 't' / 'depth'}/trial_0000" in winners
    assert "depth: delete 1 of 2 trial directories" in report
    assert _CARRIED in resumed and "1 trial to run" in resumed
    assert "artifact tree's records now name" not in resumed


@pytest.mark.integration
def test_a_copied_project_with_its_journal_beside_the_tree_reads_and_refuses_every_write(
    tmp_path: Path,
) -> None:
    """A copy whose journal sits beside its tree answers reads from its own records and refuses a dry run, a prune and a run alike, while the original continues."""
    original = tmp_path / "proj"
    config = _project(original, tmp_path / "gate", storage=_BESIDE_TREE)
    _output(_phasesweep(original, "run", str(config)))
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    status = _output(_phasesweep(copy, "status", "experiment.yaml", "--trials"))
    winners = _output(_phasesweep(copy, "show-winners", "experiment.yaml"))
    refusals = [
        _output(_phasesweep(copy, *command), success=False)
        for command in (
            ("run", "experiment.yaml", "--dry-run", *_TOP_UP),
            ("prune", "experiment.yaml", "--confirm"),
            ("run", "experiment.yaml", *_TOP_UP),
        )
    ]
    kept = _output(_phasesweep(original, "run", "experiment.yaml", *_TOP_UP))

    assert "depth: 2 of 2 trials" in status
    assert f"# trial_dir: {copy / 'runs' / 't' / 'depth'}/trial_0000" in winners
    for refused in refusals:
        assert _copy_refusal(copy, original, "journal") in refused
    assert _bound_root(copy) == str(original / "runs" / "t")
    assert "1 trial to run" in kept


@pytest.mark.integration
def test_a_tree_moved_next_to_another_projects_journal_is_refused_without_retraining(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A tree and config moved beside another project's journal are refused by every command, and the ``storage`` value the refusal prints continues the sweep."""
    gate = tmp_path / "gate"
    old = tmp_path / "old"
    config = _project(old, gate, storage=_BESIDE_TREE)
    _interrupt_trial_1(runs, config, gate)
    new = tmp_path / "new"
    _output(
        _phasesweep(new, "run", str(_project(new, gate, experiment="o", storage=_BESIDE_TREE))),
    )
    (old / "runs" / "t").rename(new / "runs" / "t")
    config.rename(new / "t.yaml")
    depth = new / "runs" / "t" / "depth"
    trials = sorted(depth.glob("trial_*"))
    setting = f"journal:///{old / 'runs' / 'phases.journal'}"

    for command in (("status", "t.yaml"), ("run", "t.yaml", "--dry-run"), ("run", "t.yaml")):
        assert f"fix: Set `storage: {setting}`." in _output(
            _phasesweep(new, *command), success=False
        )
    assert sorted(depth.glob("trial_*")) == trials
    resumed = _output(_phasesweep(new, "run", "t.yaml", "--set", f"storage={setting}"))

    assert resumed.count(_notice(old, new)) == 1
    assert "1 of them a rerun, 1 at a time, 1 already finished" in resumed
    assert len(list(depth.glob("trial_00000__*"))) == 1


@pytest.mark.integration
def test_a_copy_of_a_tree_whose_sweep_is_running_is_refused_until_that_sweep_stops(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """While a sweep runs in the original, a copy refuses ``run`` and ``prune --confirm`` without stopping that sweep's trainer or writing its own records, then forks once the sweep ends."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    live = _train_trial_1(runs, _project(original, gate), gate)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    journal = copy / "runs" / "t" / "study.journal"
    before = journal.read_bytes()

    claimed = _output(
        _phasesweep(copy, "run", "experiment.yaml", "--set", "allow_concurrent_sweeps=true"),
        success=False,
    )
    pruned = _output(_phasesweep(copy, "prune", "experiment.yaml", "--confirm"), success=False)
    unchanged = journal.read_bytes() == before
    (gate / "hold-1").unlink()
    assert live.wait(timeout=60) == 0, runs.log.read_text()
    forked = _output(_phasesweep(copy, "run", "experiment.yaml"))

    refusal = _copy_refusal(copy, original, "running trainers")
    assert refusal in claimed and refusal in pruned
    assert unchanged
    assert "INTERRUPTED" not in runs.log.read_text()
    assert "RERUN of trial 1" in forked
    assert _bound_root(copy) == str(copy / "runs" / "t")


@pytest.mark.integration
def test_a_copy_is_refused_while_a_trainer_of_its_killed_original_runs(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A copy taken while only the killed controller's trainer still trains is refused by every command that launches and never signals that trainer; after it finishes the copy forks, and the original records the trial from its own files."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    live = _train_trial_1(runs, _project(original, gate), gate)
    os.kill(live.pid, signal.SIGKILL)
    live.wait(timeout=60)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    status = _output(_phasesweep(copy, "status", "experiment.yaml"))
    previewed = _phasesweep(copy, "run", "experiment.yaml", "--dry-run")
    refused = _phasesweep(copy, "run", "experiment.yaml", "--set", "allow_concurrent_sweeps=true")
    (gate / "hold-1").unlink()
    ended = _trainer_ending(original)
    forked = _output(_phasesweep(copy, "run", "experiment.yaml"))
    resumed = _output(_phasesweep(original, "run", "experiment.yaml"))

    refusal = _copy_refusal(copy, original, "running trainers")
    assert refusal in status
    for result in (previewed, refused):
        # The one refusal of a copy that waiting ends.
        assert result.returncode == 75, result.args
        assert refusal in _output(result, success=False)
    assert (ended["ended_by"], ended["return_code"]) == ("trainer", 0)
    assert "RERUN of trial 1" in forked
    assert "trial 1 COMPLETE" in resumed and "No trial launched" in resumed


@pytest.mark.integration
def test_a_launch_through_a_copys_catalog_gets_the_copy_refusal_while_its_original_runs(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """A launch through the copy's catalog is refused as a copy, with no path, and starts no runner."""
    gate = tmp_path / "gate"
    original = tmp_path / "proj"
    live = _train_trial_1(runs, _project(original, gate), gate)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    app, _, store = make_mcp_app(
        write_mcp_catalog(tmp_path, {"srv": copy / "experiment.yaml"}, allow={"launch": True})
    )

    with pytest.raises(McpToolError, match="copy of another project's") as refused:
        app.launch("srv")
    launched = store.launch_inventory()
    (gate / "hold-1").unlink()

    assert live.wait(timeout=60) == 0, runs.log.read_text()
    assert "running trainers" in str(refused.value)
    assert str(tmp_path) not in str(refused.value)
    assert launched == ([], set())


@pytest.mark.integration
def test_an_unset_cwd_follows_the_moved_project_but_not_another_directory(
    tmp_path: Path,
) -> None:
    """With ``execution.cwd`` unset, a run from the moved project continues; one from outside is refused."""
    old = tmp_path / "a" / "proj"
    config = _project(old, tmp_path / "gate", execution="inherit_env: none")
    _output(_phasesweep(old, "run", str(config)))
    new = tmp_path / "b" / "proj"
    new.parent.mkdir()
    old.rename(new)

    _output(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    refused = _output(
        _phasesweep(tmp_path, "run", str(new / "experiment.yaml"), *_TOP_UP), success=False
    )

    assert _trainer_change(new, tmp_path) in refused


@pytest.mark.integration
def test_moving_an_env_name_to_passthrough_env_keeps_the_study(tmp_path: Path) -> None:
    """A name moved from ``env`` to ``execution.passthrough_env`` is not a changed environment."""
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate", env="env: {MY_TOKEN: abc}\n")
    _output(_phasesweep(project, "run", str(config)))
    config.write_text(
        _config_text(execution="cwd: ., passthrough_env: [MY_TOKEN]"), encoding="utf-8"
    )

    output = _output(
        _phasesweep(project, "run", "experiment.yaml", *_TOP_UP, env={"MY_TOKEN": "abc"}),
    )

    assert "1 trial to run" in output


@pytest.mark.integration
def test_mcp_reads_a_run_whose_project_moved_with_its_catalog_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a move and a catalog edit, the run is the latest and its winners stay visible."""
    old = tmp_path / "a"
    config = _project(old, tmp_path / "gate")
    app, _, store = make_mcp_app(
        write_mcp_catalog(
            tmp_path, {"srv": config}, allow={"launch": True}, visible_params={"srv": "all"}
        )
    )
    with monkeypatch.context() as spawn:
        patch_popen_capture(spawn)
        run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    assert runner_main(runner_argv(store, run_id), cwd=tmp_path) == 0
    new = tmp_path / "b"
    old.rename(new)
    moved, _, _ = make_mcp_app(
        write_mcp_catalog(tmp_path, {"srv": new / "experiment.yaml"}, visible_params={"srv": "all"})
    )

    assert moved.latest_run("srv")["run"]["run_id"] == run_id
    result = moved.winners(run_id)
    assert result["phases"][0]["params"]["model.n_layers"] in (6, 8, 10)
    assert result["published_config_matches_current"] is True


@pytest.mark.integration
def test_an_id_read_of_a_project_renamed_with_its_journal_names_the_cli_read_until_a_new_generation(
    tmp_path: Path,
) -> None:
    """MCP reads by experiment id refuse a CLI sweep renamed with its explicit journal, path-free and naming ``phasesweep status``, until a run trains a trial there."""
    old = tmp_path / "proj"
    config = _project(old, tmp_path / "gate", storage=_BESIDE_TREE)
    _output(_phasesweep(old, "run", str(config)))
    new = tmp_path / "renamed"
    old.rename(new)
    app, _, _ = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": new / "experiment.yaml"}))

    with pytest.raises(McpToolError, match="its project moved after its last sweep") as refused:
        app.status("srv")
    assert "`phasesweep status CONFIG`" in str(refused.value)
    assert str(tmp_path) not in str(refused.value)
    _output(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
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
    _wait((gate / "reached-0").exists, "trial 0 started")
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    copy_catalog = write_mcp_catalog(
        tmp_path, {"srv": copy / "experiment.yaml"}, allow=allow, filename="copy.yaml"
    )
    return app, store, run_id, copy_catalog


@pytest.mark.integration
def test_a_copied_projects_catalog_neither_lists_nor_cancels_the_originals_live_run(
    tmp_path: Path,
) -> None:
    """A copy taken during a live MCP run, served over the same state directory, reads its own tree as its latest and refuses to cancel that run or launch beside it, so the original's trainer finishes."""
    gate = tmp_path / "gate"
    app, _store, run_id, copy_catalog = _copy_during_mcp_run(tmp_path, gate)
    try:
        copy, _, _ = make_mcp_app(copy_catalog)
        latest = copy.latest_run("srv")["run"]
        with pytest.raises(McpToolError, match="belongs to another copy of this project"):
            copy.cancel(run_id)
        with pytest.raises(McpToolError, match=run_id):
            copy.launch("srv")
        (gate / "hold-0").unlink()
        ended = wait_for_mcp_terminal(app, run_id, timeout=60)
    finally:
        cancel_mcp_run_quietly(app, run_id)

    assert isinstance(latest, dict) and latest["run_id"] == "srv"
    assert ended == "succeeded"


@pytest.mark.integration
def test_recover_run_naming_a_copied_projects_catalog_leaves_the_originals_trainer_alone(
    tmp_path: Path,
) -> None:
    """With the original's MCP runner killed and its trainer still training, recover-run naming the copy's catalog is refused and signals nothing, so the trainer finishes its trial."""
    gate = tmp_path / "gate"
    app, store, run_id, copy_catalog = _copy_during_mcp_run(tmp_path, gate)
    try:
        handle = store.get(run_id)
        assert handle is not None and handle.pid is not None
        os.kill(handle.pid, signal.SIGKILL)
        _wait(lambda: app.status(run_id)["run"]["recovery_required"] is True, "the runner died")
        refused = recover_run_cli(
            store.log_path(run_id).parent.parent, run_id, confirm=True, catalog=copy_catalog
        )
        (gate / "hold-0").unlink()
        ending = _trainer_ending(tmp_path / "proj")
    finally:
        cancel_mcp_run_quietly(app, run_id)

    assert refused.exit_code != 0, refused.output
    assert f"a copy of run {run_id}'s tree" in " ".join(refused.output.split())
    assert ending["return_code"] == 0, ending


@pytest.mark.integration
def test_a_project_moved_away_from_its_outside_workdir_continues_and_says_so_once(
    tmp_path: Path,
) -> None:
    """With ``workdir`` outside the project, a project renamed, if only in case, tops up and names both trainer directories once; ``status`` before that writes nothing."""
    old = tmp_path / "proj"
    config = _project(old, tmp_path / "gate", workdir=str(tmp_path / "data" / "runs"))
    _output(_phasesweep(old, "run", str(config)))
    journal = tmp_path / "data" / "runs" / "t" / "study.journal"
    new = tmp_path / "Proj"
    old.rename(new)

    recorded = journal.read_bytes()
    assert "different config" not in _output(_phasesweep(new, "status", "experiment.yaml"))
    assert journal.read_bytes() == recorded
    first = _output(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    assert first.count(_trainer_notice(old, new)) == 1
    assert "1 trial to run" in first and "2 already finished" in first
    again = _output(_phasesweep(new, "run", "experiment.yaml", *_TOP_UP))
    assert "records now name the trainer directory" not in again and "nothing to run" in again


@pytest.mark.integration
def test_a_renamed_project_beside_its_workdir_continues(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """With ``execution.cwd`` unset, a renamed project whose ``workdir`` is its sibling reruns only its interrupted trial and keeps carrying the first phase's winner."""
    gate = tmp_path / "gate"
    old = tmp_path / "projD"
    config = _project(
        old, gate, child=True, execution="inherit_env: none", workdir=str(tmp_path / "runs")
    )
    _interrupt_trial_1(runs, config, gate, cwd=old)
    new = tmp_path / "projE"
    old.rename(new)

    first = _output(_phasesweep(new, "run", "experiment.yaml"))
    resumed = _output(_phasesweep(new, *_FROM_LR))
    again = _output(_phasesweep(new, *_FROM_LR))

    assert first.count(_trainer_notice(old, new)) == 1
    assert "1 of them a rerun, 1 at a time, 1 already finished" in first
    assert _CARRIED in resumed and "1 trial to run" in resumed
    assert _CARRIED in again and "nothing to run" in again


@pytest.mark.integration
def test_a_command_from_another_checkout_leaves_the_one_that_ran_the_sweep_able_to_continue(
    tmp_path: Path,
) -> None:
    """After ``./runs`` moved out alone, another checkout stays refused through a retry and a confirmed prune, and the checkout that ran the sweep continues without retraining."""
    project = tmp_path / "x" / "proj"
    config = _project(project, tmp_path / "gate")
    _output(_phasesweep(project, "run", str(config)))
    elsewhere = tmp_path / "mnt"
    elsewhere.mkdir()
    (project / "runs").rename(elsewhere / "runs")
    config.write_text(_config_text(workdir=str(elsewhere / "runs")), encoding="utf-8")
    other = _project(tmp_path / "x" / "other", tmp_path / "gate", workdir=str(elsewhere / "runs"))

    first = _output(_phasesweep(other.parent, "run", str(other), *_TOP_UP), success=False)
    _phasesweep(other.parent, "prune", str(other), "--confirm")
    again = _output(_phasesweep(other.parent, "run", str(other), *_TOP_UP), success=False)
    resumed = _output(_phasesweep(project, "run", str(config), *_TOP_UP))

    for refused in (first, again):
        assert _trainer_change(project, other.parent) in refused and "COMPLETE" not in refused
    assert "1 trial to run" in resumed and "2 already finished" in resumed


@pytest.mark.integration
def test_commands_left_at_a_moved_workdir_create_nothing_there_so_the_corrected_one_continues(
    tmp_path: Path,
) -> None:
    """With an outside journal, commands still naming the old ``workdir`` after ``./runs`` moved are refused and write nothing, so the run with ``workdir`` corrected continues with every finished trial."""
    journal = tmp_path / "ext" / "phases.journal"
    project = tmp_path / "proj"
    config = _project(project, tmp_path / "gate", child=True, storage=f"journal:///{journal}")
    _output(_phasesweep(project, "run", str(config)))
    drive = tmp_path / "drive"
    drive.mkdir()
    (project / "runs").rename(drive / "runs")
    before = journal.read_bytes()

    for command in (
        ("run", "experiment.yaml", *_TOP_UP),
        _FROM_LR,
        ("run", "--dry-run", "experiment.yaml"),
        ("status", "experiment.yaml"),
    ):
        refused = _output(_phasesweep(project, *command), success=False)
        assert f"Artifact tree {project / 'runs' / 't'} is missing" in refused
    assert not (project / "runs").exists() and journal.read_bytes() == before
    corrected = ("--set", f"workdir={drive / 'runs'}")
    resumed = _output(_phasesweep(project, "run", "experiment.yaml", *_TOP_UP, *corrected))

    assert resumed.count(_notice(project, drive)) == 1
    assert "1 trial to run" in resumed and "2 already finished" in resumed


@pytest.mark.integration
def test_an_in_memory_winner_can_be_carried_after_its_workdir_moves(tmp_path: Path) -> None:
    """With ``storage: null``, a moved ``workdir`` keeps the published parent winner usable instead of training its phase again."""
    project = tmp_path / "project"
    config = _project(project, tmp_path / "gate", child=True, storage="null")
    _output(_phasesweep(project, "run", config.name))
    trials = {path.name for path in (project / "runs" / "t" / "depth").glob("trial_*")}
    assert len(trials) == 2
    (tmp_path / "disk").mkdir()
    moved = (project / "runs").rename(tmp_path / "disk" / "runs")

    relocated = ("run", config.name, "--from-phase", "lr", "--set", "workdir=../disk/runs")
    for command in ((*relocated, "--dry-run"), relocated):
        assert _CARRIED in _output(_phasesweep(project, *command))
    assert {path.name for path in (moved / "t" / "depth").glob("trial_*")} == trials


@pytest.mark.integration
def test_a_workdir_moved_into_its_project_from_another_disk_reads_as_the_next_run(
    tmp_path: Path,
) -> None:
    """A ``workdir`` on another disk, moved into its project as ``./runs``, is judged by every read as the next run judges it, and that run reuses every finished trial."""
    project = tmp_path / "proj"
    disk = tmp_path / "disk" / "runs"
    config = _project(
        project, tmp_path / "gate", child=True, execution="inherit_env: none", workdir=str(disk)
    )
    _output(_phasesweep(project, "run", str(config)))
    disk.rename(project / "runs")
    config.write_text(_config_text(execution="inherit_env: none") + _CHILD_PHASE, encoding="utf-8")
    journal = project / "runs" / "t" / "study.journal"
    recorded = journal.read_bytes()

    dry = ("run", "experiment.yaml", "--dry-run")
    for command in (
        dry,
        (*dry, *_FROM_LR[2:]),
        ("status", "experiment.yaml", "--trials"),
        ("show-winners", "experiment.yaml"),
    ):
        output = _output(_phasesweep(project, *command))
        assert "different config" not in output and "Historical" not in output, command
    status = _output(_phasesweep(project, "status", "experiment.yaml"))
    assert "winner_config_matches_current: true" in status
    flipped = _output(_phasesweep(project, *dry, "--set", "metric.goal=maximize"))
    assert "finished trials as recorded" in flipped
    assert journal.read_bytes() == recorded
    resumed = _output(_phasesweep(project, "run", "experiment.yaml", *_FROM_LR[-2:]))

    assert "lr 1 trial to run" in resumed and "4 from a previous run" in resumed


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
    assert "records now name the trainer directory" not in caplog.text


@pytest.mark.integration
def test_recover_run_without_its_catalog_leaves_a_new_project_at_the_old_path_alone(
    tmp_path: Path, runs: PhasesweepRuns
) -> None:
    """Recover-run without ``--catalog`` refuses and creates nothing in a new project at a renamed project's old path; with the catalog naming the renamed project it recovers the run."""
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

    assert refused.exit_code != 0, refused.output
    assert "Rerun with --catalog" in " ".join(refused.output.split())
    assert after == before
    assert recovered.exit_code == 0, recovered.output
    assert store.status_path(generation).exists()
