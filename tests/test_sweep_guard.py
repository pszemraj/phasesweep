"""One sweep per machine: a running sweep's marker refuses a second sweep unless its config opts in."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import ConcurrentSweepError
from phasesweep.engine.locking import running_sweeps, sweep_marker
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    is_same_live_process,
    read_stale_process_identity,
)
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    phase_trials,
    write_constant_trainer,
    write_experiment_config,
)
from tests.recovery_helpers import RerunHarness


def test_a_second_sweep_is_refused_until_its_config_opts_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run beside another sweep exits 75, names that sweep and starts no study; ``allow_concurrent_sweeps: true`` runs beside it, and is outside the study identity."""
    running = make_experiment(experiment="running", workdir=str(tmp_path / "a"))
    second = make_experiment(
        persistent=tmp_path / "b", trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    config = write_experiment_config(tmp_path / "second.yaml", second)

    with sweep_marker(running, generation_id=None):
        assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 75
    error = capsys.readouterr().err
    assert "'running'" in error and "allow_concurrent_sweeps" in error
    assert not list((tmp_path / "b").glob("*.journal"))

    run_experiment(second)
    raised = second.phases[0].model_copy(update={"n_trials": 2})
    opted_in = second.model_copy(update={"allow_concurrent_sweeps": True, "phases": [raised]})
    with sweep_marker(running, generation_id=None):
        run_experiment(opted_in)
    assert len(phase_trials(opted_in)) == 2


def test_reads_and_previews_are_never_refused_and_previews_name_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status, show-winners and prune run beside a sweep; validate and the dry run say that a launch would be refused."""
    finished = make_experiment(
        persistent=tmp_path / "b", trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    run_experiment(finished)
    config = write_experiment_config(tmp_path / "finished.yaml", finished)
    running = make_experiment(experiment="running", workdir=str(tmp_path / "a"))

    with sweep_marker(running, generation_id=None):
        for command in ("status", "show-winners", "prune"):
            assert invoke_cli_boundary([command, str(config)], monkeypatch) == 0, command
        for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
            result = invoke_cli(argv)
            assert result.exit_code == 0, result.output
            assert "a launch would be refused" in " ".join(result.output.split())


@pytest.mark.integration
def test_a_killed_sweeps_trainer_holds_the_marker_until_it_ends(harness: RerunHarness) -> None:
    """A trainer that outlives its killed sweep and guardian, as after ``pkill -9 -f phasesweep``, refuses another experiment until it ends, and never its own experiment's rerun."""
    phase = Phase(
        name="p",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"model.n_layers": CategoricalParam(type="categorical", choices=[4])},
    )
    killed = harness.experiment("killed", phase)
    other = make_experiment(
        experiment="other",
        persistent=harness.root / "other",
        trainer=write_constant_trainer(harness.root),
        n_trials=1,
    )

    harness.interrupt(harness.config(killed), 0, signal.SIGKILL)
    (record,) = (harness.root / "killed").rglob(PROCESS_IDENTITY_FILE)
    identity = read_stale_process_identity(record.parent, expected_attempt_id=record.parent.name)
    os.kill(identity.guardian_pid, signal.SIGKILL)
    deadline = time.monotonic() + 30.0
    while is_same_live_process(identity.guardian_pid, identity.guardian_starttime):
        assert time.monotonic() < deadline, "the killed guardian is still running"
        time.sleep(0.05)

    with pytest.raises(ConcurrentSweepError) as refused:
        run_experiment(other)
    assert refused.value.experiments == (killed.experiment,)
    assert running_sweeps(killed) == []

    harness.release()
    while running_sweeps(other):
        assert time.monotonic() < deadline, "the finished trainer's marker is still held"
        time.sleep(0.05)
    assert run_experiment(other)["p"].trial_number == 0
