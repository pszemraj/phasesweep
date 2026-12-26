"""Recovery of what a dead run left: its trainers are stopped before anything launches, and only its own trials are settled."""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import optuna
import pytest

import phasesweep.engine.attempts as attempts_module
from phasesweep.config.models import Experiment
from phasesweep.config.search import Sampler
from phasesweep.engine.attempts import _preflight_active_attempts, _PreflightCleanupReport
from phasesweep.engine.errors import ActiveAttemptPersistenceError, ArtifactRootConflictError
from phasesweep.engine.fingerprints import _stamp_identity
from phasesweep.engine.paths import _attempts_dir, _experiment_dir
from phasesweep.engine.run import run_experiment
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from phasesweep.runtime import reaper
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.runtime.reaper import read_proc_starttime
from tests.conftest import (
    fresh_identity,
    make_experiment,
    write_constant_trainer,
    write_trainer,
)
from tests.ledger_fixtures import write_fixture_config
from tests.mcp_helpers import stage_dead_run, write_mcp_catalog
from tests.recovery_helpers import (
    fabricate_registered_attempt,
    fabricate_stale_trial,
    write_trial_identity,
)

#: Ignores SIGTERM and says when it does.
_STUBBORN = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print('ready', flush=True); time.sleep(60)"
)


@pytest.mark.integration
def test_renamed_phase_cannot_hide_stale_trainer_from_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead run's trainer that ignores SIGTERM is killed before the next run launches one, even when the config no longer has its phase."""
    monkeypatch.setattr(reaper, "_KILL_GRACE_SECONDS", 0.5)
    trainer = write_trainer(
        tmp_path,
        """
        import os
        from pathlib import Path
        try:
            os.kill(int(Path(__file__).with_name("stale_pid").read_text()), 0)
        except ProcessLookupError:
            print("x=1.0")
        """,
    )

    def named(phase_name: str) -> Experiment:
        return make_experiment(persistent=tmp_path, trainer=trainer, name=phase_name, n_trials=1)

    abandoned = fabricate_registered_attempt(named("old"), "old", attempt_id="renamed-attempt")
    stale = subprocess.Popen(
        [sys.executable, "-c", _STUBBORN], start_new_session=True, stdout=subprocess.PIPE
    )
    try:
        assert stale.stdout is not None and stale.stdout.readline() == b"ready\n"
        # Reaped as it dies, so its PID is gone once it is.
        threading.Thread(target=stale.wait, daemon=True).start()
        (tmp_path / "stale_pid").write_text(str(stale.pid))
        write_trial_identity(
            abandoned.attempt_dir,
            attempt_id="renamed-attempt",
            pid=stale.pid,
            starttime=read_proc_starttime(stale.pid),
        )

        # The trainer scores only when it finds the stale one gone.
        assert run_experiment(named("new"))["new"].metric == 1.0

        assert stale.wait(timeout=5) == -signal.SIGKILL
    finally:
        if stale.poll() is None:
            os.killpg(stale.pid, signal.SIGKILL)
        stale.wait(timeout=5)
        assert stale.stdout is not None
        stale.stdout.close()
    trials = abandoned.study.get_trials(deepcopy=False)
    assert trials[abandoned.number].state == optuna.trial.TrialState.FAIL
    assert not list(_attempts_dir(named("new")).glob("*.json"))


@pytest.mark.integration
def test_registry_repairs_partial_allocation_before_attempt_attr(tmp_path: Path) -> None:
    """A run killed between registering an attempt and recording it on its trial leaves a study the next run finishes."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        sampler=Sampler(type="random", seed=1),
    )
    stale = fabricate_registered_attempt(
        experiment,
        "p",
        attempt_id="partial-attempt",
        persist_trial_attempt_id=False,
        persist_trial_generation_id=False,
    )
    _stamp_identity(stale.study, fresh_identity(experiment, experiment.phases[0], {}))
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="partial-attempt", state="allocated")

    assert "p" in run_experiment(experiment)

    trials = stale.study.get_trials(deepcopy=False)
    assert trials[stale.number].state == optuna.trial.TrialState.FAIL
    assert not list(_attempts_dir(experiment).glob("*.json"))


def test_recovery_refuses_a_study_bound_to_another_artifact_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovering a run refused for sharing another workdir's journal never settles that workdir's trials."""
    ledger_dir = tmp_path / "shared-ledger"
    ledger_dir.mkdir()
    owner = write_fixture_config(tmp_path / "b.yaml", ledger_dir=ledger_dir, workdir=tmp_path / "b")
    config_a = tmp_path / "a.yaml"
    recovering = write_fixture_config(config_a, ledger_dir=ledger_dir, workdir=tmp_path / "a")
    stale = fabricate_stale_trial(owner, "p", attempt_id="b-attempt")
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="b-attempt", state="allocated")
    ledger_file = ledger_dir / "study.journal"
    before = ledger_file.read_bytes()

    catalog = write_mcp_catalog(tmp_path, {recovering.experiment: config_a})
    state_dir = tmp_path / "state"
    stage_dead_run(
        RunStore(state_dir), "refused", config_a, recovering.experiment, cleanup_uncertain=True
    )
    monkeypatch.setattr("phasesweep.mcp.recovery.kill_stale_group", lambda *_a, **_k: True)

    with pytest.raises(RunRecoveryError) as excinfo:
        recover_run(state_dir, "refused", confirm=True, emit=lambda _message: None, catalog=catalog)

    assert isinstance(excinfo.value.__cause__, ArtifactRootConflictError)
    assert str(_experiment_dir(owner)) in str(excinfo.value)
    assert ledger_file.read_bytes() == before


def test_a_run_naming_another_journal_is_refused_before_the_registry_settles_anything(
    tmp_path: Path,
) -> None:
    """A run whose ``storage`` names another journal than the tree's leaves the tree's stale trial and its registry entry for recovery under the right config, and creates no journal."""
    bound = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    stale = fabricate_registered_attempt(bound, "p", attempt_id="moved-attempt")
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="moved-attempt", state="allocated")
    entry = _attempts_dir(bound) / "moved-attempt.json"
    other_journal = tmp_path / "other.journal"

    with pytest.raises(ArtifactRootConflictError, match="different storage ledger"):
        run_experiment(bound.model_copy(update={"storage": f"journal:///{other_journal}"}))

    def state() -> optuna.trial.TrialState:
        return stale.study.get_trials(deepcopy=False)[stale.number].state

    assert state() == optuna.trial.TrialState.RUNNING
    assert entry.is_file() and not other_journal.exists()
    _preflight_active_attempts(bound, _PreflightCleanupReport(), confirm=True)
    assert state() == optuna.trial.TrialState.FAIL
    assert not entry.exists()


@pytest.mark.integration
def test_unpersistable_attempt_refuses_to_launch_its_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer whose registry entry cannot be written never starts, and a raised target continues once it can."""
    launched = tmp_path / "trainer_ran"
    trainer = write_trainer(
        tmp_path,
        f"""
        import pathlib
        pathlib.Path({str(launched)!r}).touch()
        print("x=0.5")
        """,
    )

    def with_target(n_trials: int) -> Experiment:
        return make_experiment(persistent=tmp_path, trainer=trainer, n_trials=n_trials)

    attempts_dir = _attempts_dir(with_target(1))
    write_text = attempts_module.private_atomic_write_text

    def refuse_registry_writes(path: Path, text: str) -> None:
        if path.parent == attempts_dir:
            raise OSError(errno.EACCES, "injected registry write failure")
        write_text(path, text)

    with monkeypatch.context() as refused:
        refused.setattr(attempts_module, "private_atomic_write_text", refuse_registry_writes)
        with pytest.raises(ActiveAttemptPersistenceError, match="No trainer was started"):
            run_experiment(with_target(1))
    assert not launched.exists()

    assert run_experiment(with_target(2))["p"].metric == 0.5
    assert launched.exists()
