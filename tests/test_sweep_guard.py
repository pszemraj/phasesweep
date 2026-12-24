"""One sweep per machine: a running sweep's marker refuses a second sweep unless its config opts in."""

from __future__ import annotations

import contextlib
import os
import signal
import time
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import ConcurrentSweepError
from phasesweep.engine.locking import held_sweep_marker_fds, running_sweeps, sweep_marker
from phasesweep.engine.state import GENERATION_ID_ATTR
from phasesweep.runtime import files as runtime_files
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    is_same_live_process,
    read_stale_process_identity,
)
from tests.conftest import (
    addressed_phase_study,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    write_constant_trainer,
    write_experiment_config,
)
from tests.mcp_helpers import write_srv_catalog, write_srv_config
from tests.recovery_helpers import RerunHarness


def _markers() -> list[Path]:
    """List the sweep markers in the test's lock directory.

    :return list[Path]: The markers, by name.
    """
    return sorted(runtime_files.lock_dir().glob("sweep-*.lock"))


def test_a_second_sweep_is_refused_by_default_and_names_the_running_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run beside another sweep refuses before any trial, exits 75 and names that sweep and the setting that refuses."""
    trainer = write_constant_trainer(tmp_path)
    running = make_experiment(experiment="running", workdir=str(tmp_path / "a"))
    second = make_experiment(persistent=tmp_path / "b", trainer=trainer, n_trials=1)
    config = write_experiment_config(tmp_path / "second.yaml", second)

    with sweep_marker(running, generation_id=None):
        with pytest.raises(ConcurrentSweepError) as refused:
            run_experiment(second)
        assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 75

    assert str(refused.value) == (
        "Another sweep or its trainer is running on this machine (experiment 'running'), and this "
        "config's allow_concurrent_sweeps is false."
    )
    assert refused.value.remediation is None
    assert str(refused.value) in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "b" / "studies.journal").exists()
    assert _markers() == []


def test_a_config_that_opts_in_starts_beside_a_running_sweep(tmp_path: Path) -> None:
    """Only the starting sweep's setting counts: ``allow_concurrent_sweeps: true`` runs to the end."""
    trainer = write_constant_trainer(tmp_path)
    running = make_experiment(experiment="running", workdir=str(tmp_path / "a"))
    second = make_experiment(persistent=tmp_path / "b", trainer=trainer, n_trials=1).model_copy(
        update={"allow_concurrent_sweeps": True}
    )

    with sweep_marker(running, generation_id=None):
        winners = run_experiment(second)
        assert [sweep.experiment for sweep in running_sweeps(second)] == ["running"]

    assert winners["p"].trial_number == 0
    assert _markers() == []


def test_reads_and_previews_are_never_refused_and_previews_name_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Status, show-winners, prune and the previews run beside a sweep; validate and the dry run say a launch would be refused."""
    trainer = write_constant_trainer(tmp_path)
    finished = make_experiment(persistent=tmp_path / "b", trainer=trainer, n_trials=1)
    run_experiment(finished)
    config = write_experiment_config(tmp_path / "finished.yaml", finished)
    running = make_experiment(experiment="running", workdir=str(tmp_path / "a"))

    with sweep_marker(running, generation_id=None):
        for argv in (
            ["status", str(config)],
            ["show-winners", str(config)],
            ["prune", str(config)],
        ):
            assert invoke_cli_boundary(argv, monkeypatch) == 0, argv
        capsys.readouterr()
        for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
            result = invoke_cli(argv)
            assert result.exit_code == 0, result.output
            text = " ".join(result.output.split())
            assert "a launch would be refused: Another sweep or its trainer is running" in text
            assert "this config's allow_concurrent_sweeps is false" in text
        opted_in = write_experiment_config(
            tmp_path / "opted.yaml", finished.model_copy(update={"allow_concurrent_sweeps": True})
        )
        assert "would be refused" not in invoke_cli(["validate", str(opted_in)]).output


def test_probers_never_take_each_other_for_a_sweep_and_a_dead_sweeps_marker_is_stale(
    tmp_path: Path,
) -> None:
    """A marker another prober holds shared is not a sweep, and a sweep removes a marker nobody holds."""
    directory = runtime_files.lock_dir()
    probed = directory / "sweep-0000000000000000.lock"
    probed.write_text('{"experiment": "gone", "generation_id": null}\n')
    starting = make_experiment(workdir=str(tmp_path / "runs"))
    with probed.open() as other_prober:
        assert runtime_files.try_flock(other_prober, shared=True)
        assert running_sweeps(starting) == []
    assert probed.exists()

    with sweep_marker(starting, generation_id="gen"):
        assert not probed.exists()
        (marker,) = _markers()
        assert '"generation_id": "gen"' in marker.read_text()
    assert _markers() == []


def test_another_tools_sweep_lock_is_never_probed_or_removed(tmp_path: Path) -> None:
    """A ``sweep-*.lock`` not named ``sweep-<16 lowercase hex>.lock`` neither refuses a launch while held nor is removed once free."""
    foreign = runtime_files.lock_dir() / "sweep-checkpoints.lock"
    foreign.write_text("")
    starting = make_experiment(workdir=str(tmp_path / "runs"))
    with foreign.open() as holder:
        assert runtime_files.try_flock(holder)
        assert running_sweeps(starting) == []
    with sweep_marker(starting, generation_id=None):
        pass
    assert foreign.exists()


def test_a_marker_remains_held_after_the_controller_closes_its_copy(tmp_path: Path) -> None:
    """A guardian keeps its own sweep's marker and leaves an overlapping sweep's marker alone."""
    first = make_experiment(experiment="first", workdir=tmp_path / "first")
    other = make_experiment(experiment="other", workdir=tmp_path / "other")
    overlapping = other.model_copy(update={"allow_concurrent_sweeps": True})

    with contextlib.ExitStack() as guardian:
        with sweep_marker(first, generation_id=None):
            (marker,) = _markers()
            with sweep_marker(overlapping, generation_id=None):
                assert [sweep.experiment for sweep in running_sweeps(first)] == ["other"]
                (marker_fd,) = held_sweep_marker_fds(first)
                guardian.callback(os.close, os.dup(marker_fd))

        assert [sweep.experiment for sweep in running_sweeps(other)] == ["first"]
        with sweep_marker(first, generation_id=None):
            assert running_sweeps(first) == []
        with (
            pytest.raises(ConcurrentSweepError, match="first"),
            sweep_marker(other, generation_id=None),
        ):
            pass
        assert _markers() == [marker]

    assert running_sweeps(other) == []
    assert _markers() == [marker]
    with sweep_marker(other, generation_id=None):
        assert not marker.exists()
    assert _markers() == []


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
    assert _markers() == []


def test_a_relocated_lock_directory_is_named_with_what_it_hides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With ``PHASESWEEP_LOCK_DIR`` set, the previews and a real run say which sweeps they cannot see; unset, they say nothing."""
    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(persistent=tmp_path / "b", trainer=trainer, n_trials=1)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    locks = os.environ["PHASESWEEP_LOCK_DIR"]
    hides = "sweeps and GPU leases under another lock directory are not seen"

    for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
        text = " ".join(invoke_cli(argv).output.split())
        assert f"lock dir {locks} {hides}" in text, argv
    catalog = write_srv_catalog(tmp_path, write_srv_config(tmp_path))
    checked = invoke_cli(["mcp", "check", "--catalog", str(catalog)]).output.splitlines()
    notice = checked.index("lock dir:")
    assert checked[notice + 1] == f"  {locks}"
    assert " ".join(" ".join(checked[notice + 2 :]).split()) == hides
    with caplog.at_level("INFO", logger="phasesweep.engine.run"):
        run_experiment(experiment)
    assert f"Run uses lock directory {locks}; {hides}" in caplog.text

    monkeypatch.delenv("PHASESWEEP_LOCK_DIR")
    assert runtime_files.lock_dir_override_notice() is None


def test_toggling_the_opt_in_continues_the_same_study(tmp_path: Path) -> None:
    """``allow_concurrent_sweeps`` is outside the study identity, so a resume with it changed keeps the trials."""
    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=1)
    run_experiment(experiment)
    toggled = experiment.model_copy(update={"allow_concurrent_sweeps": True})
    raised = toggled.model_copy(
        update={"phases": [toggled.phases[0].model_copy(update={"n_trials": 2})]}
    )

    run_experiment(raised)

    trials = addressed_phase_study(raised).get_trials(deepcopy=False)
    assert len(trials) == 2
    assert len({trial.user_attrs[GENERATION_ID_ATTR] for trial in trials}) == 2
