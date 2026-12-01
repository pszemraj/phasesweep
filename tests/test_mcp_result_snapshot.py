"""Terminal result snapshots: how the runner captures, finalizes, and freezes a run's results."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import optuna
import pytest
import yaml
from pydantic import ValidationError

import phasesweep.mcp.recovery as mcp_recovery
from phasesweep.config.io import load_experiment
from phasesweep.config.models import Experiment, Metric, Phase, Repeats
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_path,
    _generation_summary_path,
    _generation_winner_path,
    _generations_dir,
    _last_successful_generation_path,
)
from phasesweep.engine.repeats import RepeatMember, spread
from phasesweep.engine.run import TerminalReport, run_experiment
from phasesweep.engine.selection import NoFeasibleTrialError
from phasesweep.engine.state import (
    CLEANUP_RECOVERED_TRIALS_ATTR,
    TRIAL_OUTCOME_ATTR,
    TrialStateName,
    Winner,
    WinnerSource,
)
from phasesweep.evidence.models import JsonExtractor
from phasesweep.mcp import runner as mcp_runner
from phasesweep.mcp.redaction import winners_payload
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunStore
from phasesweep.mcp.snapshots import (
    RunningAttemptSnapshot,
    RunResultSnapshot,
    capture_pre_generation_result_snapshot,
    capture_result_snapshot,
)
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.json import JsonObject, json_object, json_path
from tests.conftest import (
    addressed_phase_study,
    fail_pointer_commit,
    make_experiment,
    mark_current_format,
    new_phase_study,
    phase_study,
    single_trial_confound,
    trial_outcome,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)
from tests.experiments import write_experiment
from tests.ledger_fixtures import published_generation_id
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    SEEDED_RANDOM,
    assert_no_sensitive,
    fail_prepared_snapshot_reads,
    make_mcp_app,
    run_claimed_runner,
    stage_dead_run,
    stage_live_run,
    write_run_status,
    write_slow_mcp_config,
    write_srv_catalog,
    write_srv_config,
)
from tests.recovery_helpers import write_launched_stale_trial


def test_snapshot_requires_its_record_schema_version(tmp_path: Path) -> None:
    """A frozen result without its own schema marker is refused."""
    snapshot = capture_pre_generation_result_snapshot(make_experiment(workdir=tmp_path))
    payload = snapshot.model_dump(mode="json")
    payload.pop("schema_version")
    with pytest.raises(ValidationError, match="schema_version"):
        RunResultSnapshot.model_validate(payload)


def _snapshot_phases(snapshot: Mapping[str, object]) -> list[JsonObject]:
    """Return the ``status.phases`` records of a captured result snapshot."""
    phases = json_path(snapshot, "status", "phases")
    assert isinstance(phases, list)
    return [json_object(phase) for phase in phases]


def _frozen_result_payload(snapshot: RunResultSnapshot) -> dict[str, object]:
    """Render a validated frozen snapshot through the result boundary."""
    return winners_payload(
        "t",
        snapshot.winners,
        metric=snapshot.status.metric,
        declared_phases=snapshot.status.result_phase_plan,
        result_source="frozen_run_snapshot",
        publication_integrity=snapshot.status.publication_integrity,
        current_generation_id=snapshot.status.current_generation_id,
    )


def test_runner_persists_terminal_evidence_before_snapshot_finalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status_path = tmp_path / "status.json"
    observed: dict[str, object] = {}

    def fail_finalization(*_args: object, **_kwargs: object) -> dict[str, object]:
        observed.update(json.loads(status_path.read_text()))
        raise RuntimeError("snapshot serialization failed")

    monkeypatch.setattr(mcp_runner, "finalize_result_snapshot", fail_finalization)
    mcp_runner._write_status(
        status_path,
        {
            "run_id": "r0",
            "returncode": 143,
            "error_class": "cancelled",
            "cleanup_confirmed": True,
        },
        result_snapshot={},
        result_snapshot_error=None,
    )

    assert observed["error_class"] == "cancelled"
    assert observed["cleanup_confirmed"] is True
    assert "ended_at" in observed
    assert observed["result_snapshot_state"] == "pending"
    assert observed["result_snapshot"] == {}
    final = json.loads(status_path.read_text())
    assert final["result_snapshot_state"] == "failed"
    assert final["result_snapshot_error"] == "RuntimeError"
    assert "result_snapshot" not in final


@pytest.mark.integration
def test_runner_defers_shutdown_until_snapshot_finalization_is_durable(tmp_path: Path) -> None:
    status_path = tmp_path / "status.json"
    child_code = """
import sys
import time
from pathlib import Path

import phasesweep.mcp.runner as runner

runner.install_signal_handlers()

def slow_finalization(snapshot):
    time.sleep(0.5)
    return snapshot

runner.finalize_result_snapshot = slow_finalization
runner._write_status(
    Path(sys.argv[1]),
    {
        "run_id": "r-signal",
        "returncode": 0,
        "error_class": None,
        "cleanup_confirmed": True,
    },
    result_snapshot={"captured": True},
    result_snapshot_error=None,
)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, str(status_path)],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if status_path.is_file():
                status = json.loads(status_path.read_text())
                if status.get("result_snapshot_state") == "pending":
                    break
            if proc.poll() is not None:
                raise AssertionError(f"finalizer exited early with {proc.returncode}")
            time.sleep(0.01)
        else:
            raise AssertionError("runner did not persist the pending snapshot state")

        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)

    assert proc.returncode == 143
    final = json.loads(status_path.read_text())
    assert final["result_snapshot_state"] == "complete"
    assert final["result_snapshot"] == {"captured": True}


def test_runner_finalizes_pre_captured_terminal_snapshot(tmp_path: Path) -> None:
    config = write_slow_mcp_config(tmp_path)
    status_path = tmp_path / "status.json"
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    snapshot = mcp_runner.capture_result_snapshot(experiment)

    mcp_runner._write_status(
        status_path,
        {
            "run_id": "r0",
            "returncode": 0,
            "error_class": None,
            "cleanup_confirmed": True,
        },
        result_snapshot=snapshot,
        result_snapshot_error=None,
    )

    final = json.loads(status_path.read_text())
    assert final["result_snapshot_state"] == "complete"
    assert final["result_snapshot"]["status"]["phases"][0]["phase"] == "p"


@pytest.mark.integration
def test_terminal_snapshot_is_captured_before_experiment_lock_release(tmp_path: Path) -> None:
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    captured: dict[str, object] = {}

    def capture_locked(report: TerminalReport) -> None:
        assert report.primary_error is None
        with (
            pytest.raises(RuntimeError, match="Another phasesweep process"),
            _experiment_lock(experiment),
        ):
            pass
        captured.update(
            mcp_runner.capture_result_snapshot(
                experiment,
                generation_id=report.generation_id,
            )
        )

    run_experiment(experiment, terminal_callback=capture_locked)

    top_up = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    run_experiment(top_up)

    captured_phase = _snapshot_phases(captured)[0]
    assert captured_phase["n_trials"] == 1
    assert captured_phase["trials"] == {"COMPLETE": 1}
    assert captured_phase["generation_trials"] == {"COMPLETE": 1}
    current_phase = mcp_runner.capture_result_snapshot(top_up)["status"]["phases"][0]
    assert current_phase["n_trials"] == 2
    assert current_phase["trials"] == {"COMPLETE": 2}
    assert current_phase["generation_trials"] == {"COMPLETE": 1}


@pytest.mark.integration
def test_terminal_snapshot_reads_partial_winners_from_failed_generation(tmp_path: Path) -> None:
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        import sys

        if os.environ["PHASESWEEP_PHASE"] == "a":
            print("x=0.5")
        else:
            sys.exit(2)
        """,
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'studies.journal'}",
        trial_command=f"{sys.executable} {trainer} {{overrides}}",
        phases=[
            Phase(name="a", n_trials=1, sampler=SEEDED_RANDOM, search_space={}),
            Phase(
                name="b",
                n_trials=1,
                max_consecutive_failures=1,
                sampler=SEEDED_RANDOM,
                search_space={},
            ),
        ],
    )
    captured: dict[str, object] = {}

    def capture_failed(report: TerminalReport) -> None:
        assert isinstance(report.primary_error, NoFeasibleTrialError)
        captured.update(
            mcp_runner.capture_result_snapshot(
                experiment,
                generation_id=report.generation_id,
            )
        )

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment, terminal_callback=capture_failed)

    phases = _snapshot_phases(captured)
    assert phases[0]["winner_present"] is True
    assert phases[1]["winner_present"] is False
    winners = captured["winners"]
    assert isinstance(winners, list)
    (winner,) = [json_object(item) for item in winners]
    assert winner["phase"] == "a"
    assert winner["source"] == {
        "kind": "phase_trial",
        "phase": "a",
        "trial_number": winner["trial_number"],
        "generation_id": winner["generation_id"],
        "attempt_id": winner["attempt_id"],
    }


def test_terminal_snapshot_tolerates_missing_lifecycle_record(tmp_path: Path) -> None:
    """A missing per-generation record must not fail the snapshot capture.

    The engine writes that record as an optional post-commit diagnostic; a
    capture that hard-required it would contradict engine-defined success
    whenever the best-effort write had failed.
    """
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1)
    mark_current_format(experiment)
    generation_path = _generation_path(experiment)
    generation_path.parent.mkdir(parents=True, exist_ok=True)
    generation_path.write_text("generation_id: prior-generation\n")

    snapshot = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id="pinned-generation",
    )

    assert snapshot["status"]["represented_generation_id"] == "pinned-generation"
    assert snapshot["status"]["is_published"] is False


def test_snapshot_finalization_keeps_prior_attempt_out_of_generation_counts(
    tmp_path: Path,
) -> None:
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'studies.journal'}",
        phases=[Phase(name="p", n_trials=1, sampler=SEEDED_RANDOM, search_space={})],
    )
    study = new_phase_study(experiment, "p")
    trial = study.ask()
    trial.set_user_attr("phasesweep_generation_id", "old-generation")
    trial.set_user_attr("phasesweep_attempt_id", "old-attempt")

    captured = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id="current-generation",
    )
    unowned = mcp_runner.finalize_result_snapshot(captured)

    assert unowned == captured
    assert unowned["status"]["phases"][0]["trials"]["RUNNING"] == 1

    finalized = mcp_runner.finalize_result_snapshot(
        captured,
        confirmed_attempt_ids={"old-attempt"},
    )

    phase = finalized["status"]["phases"][0]
    assert phase["trials"]["RUNNING"] == 0
    assert phase["trials"]["INTERRUPTED"] == 1
    assert phase["generation_trials"] == {}
    assert study.get_trials(deepcopy=False)[0].state == optuna.trial.TrialState.RUNNING


@pytest.mark.parametrize("storage_kind", ["none", "corrupt-journal"])
def test_terminal_snapshot_freezes_unavailable_trial_data_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage_kind: str,
) -> None:
    """A storage-less experiment freezes explicit flags without a redundant study read.

    ``running_attempts`` is ``None`` rather than ``[]`` here: nothing was read,
    so an empty list would claim there are no RUNNING rows. A corrupt journal
    raises instead of freezing.
    """
    storage = None
    if storage_kind == "corrupt-journal":
        ledger = tmp_path / "studies.journal"
        # A bad line that another line follows is corruption, not a final record.
        ledger.write_bytes(b"not a journal record\n" * 2)
        storage = f"journal:///{ledger}"
    experiment = make_experiment(workdir=tmp_path / "runs", storage=storage, n_trials=1)

    def fail_redundant_read(*args: object, **kwargs: object) -> None:
        raise OSError("storage remains unavailable")

    # Patched on Optuna itself, so the guard holds no matter how PhaseSweep
    # imports its own study helpers: any study load at all fails the capture.
    monkeypatch.setattr(optuna, "load_study", fail_redundant_read)

    if storage_kind == "corrupt-journal":
        with pytest.raises(StudyStorageUnavailableError, match="could not be completely read"):
            mcp_runner.capture_result_snapshot(experiment)
        assert not _experiment_dir(experiment).exists()
        return

    snapshot = mcp_runner.capture_result_snapshot(experiment)

    phase = snapshot["status"]["phases"][0]
    assert phase["trial_data_available"] is False
    assert phase["running_attempts"] is None


@pytest.mark.parametrize("pointer_commits", [True, False], ids=["commit", "abort"])
@pytest.mark.integration
def test_publication_snapshot_rebinds_unavailable_trial_data_only_after_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pointer_commits: bool,
) -> None:
    """A pre-commit storage failure describes the new publication only after commit."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'studies.journal'}",
        trial_command="echo x=0.5 {overrides}",
        n_trials=1,
    )
    generation_id = f"storage-unavailable-{'commit' if pointer_commits else 'abort'}"
    capture_reads = fail_prepared_snapshot_reads(monkeypatch, generation_id)
    if not pointer_commits:
        fail_pointer_commit(monkeypatch, experiment, OSError("simulated publication abort"))

    hook = mcp_runner._RunnerPublicationHook(
        tmp_path / "status.json",
        {
            "run_id": generation_id,
            "returncode": 0,
            "error_class": None,
            "cleanup_confirmed": True,
            "failure": None,
        },
    )
    if pointer_commits:
        run_experiment(experiment, generation_id=generation_id, publication_hook=hook)
    else:
        with pytest.raises(OSError, match="simulated publication abort"):
            run_experiment(experiment, generation_id=generation_id, publication_hook=hook)

    assert len(capture_reads) == 1
    assert hook.snapshot is not None
    phase = hook.snapshot["status"]["phases"][0]
    assert phase["trial_data_available"] is False
    assert phase["running_attempts"] is None
    assert phase["published_study_unavailable"] is pointer_commits
    assert hook.snapshot["status"]["is_published"] is pointer_commits


def test_published_snapshot_rebinds_selected_phase_flags_from_summary(tmp_path: Path) -> None:
    """Commit covers winners, carried flags, and omitted phases."""
    phase_names = ("carried", "new", "old-only")
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        phases=[
            Phase(name=name, n_trials=1, sampler=SEEDED_RANDOM, search_space={})
            for name in phase_names
        ],
    )
    generation_id = "candidate-generation"
    mark_current_format(experiment)
    published_summary = {
        "experiment": experiment.experiment,
        "generation_id": generation_id,
        "phases": [
            {
                "name": "carried",
                "trial_number": 2,
                "generation_id": "prior-generation",
                "attempt_id": "carried-attempt",
            },
            {
                "name": "new",
                "trial_number": 0,
                "generation_id": generation_id,
                "attempt_id": "new-attempt",
            },
        ],
    }
    summary_path = _generation_summary_path(experiment, generation_id)
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text(yaml.safe_dump(published_summary))
    snapshot = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id=generation_id,
        engine_winners={},
    )
    phases = {phase["phase"]: phase for phase in snapshot["status"]["phases"]}
    phases["carried"]["trial_data_available"] = True
    phases["carried"]["running_attempts"] = []
    phases["carried"]["published_study_unavailable"] = True
    phases["old-only"]["published_study_unavailable"] = True
    committed = mcp_runner.mark_result_snapshot_published(
        snapshot,
        generation_id=generation_id,
        published_summary=published_summary,
    )

    committed_phases = {phase["phase"]: phase for phase in committed["status"]["phases"]}
    assert committed_phases["new"]["published_study_unavailable"] is True
    assert committed_phases["carried"]["published_study_unavailable"] is True
    assert committed_phases["old-only"]["published_study_unavailable"] is False


@pytest.mark.integration
def test_terminal_snapshot_survives_a_post_engine_study_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful run's result is frozen even if studies became unloadable.

    The tolerant status read replays a journal snapshot through ``optuna.load_study``, so
    exactly one load succeeds and any reload after it fails: the read of the winner's trials
    for the advice recomputed at read, which is then unavailable instead of failing capture.
    """
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    reports: list[TerminalReport] = []

    run_experiment(experiment, terminal_callback=reports.append)

    (report,) = reports
    assert report.primary_error is None
    assert report.winners

    loads = 0
    real_load_study = optuna.load_study

    def fail_on_reload(*args: object, **kwargs: object) -> optuna.Study:
        nonlocal loads
        loads += 1
        if loads > 1:
            raise StudyStorageUnavailableError("database is locked")
        return real_load_study(*args, **kwargs)

    # Patched on Optuna itself rather than on a PhaseSweep helper, so no
    # import binding can hide a study reload from this test. The status read
    # and the winner's trial read are the only storage reads.
    monkeypatch.setattr(optuna, "load_study", fail_on_reload)

    snapshot = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id=report.generation_id,
        engine_winners=report.winners,
    )

    assert loads == 2
    phase = snapshot["status"]["phases"][0]
    assert phase["trial_data_available"] is True
    assert phase["running_attempts"] == []
    assert phase["trials"] == {"COMPLETE": 1}
    (frozen,) = snapshot["winners"]
    assert frozen["phase"] == "p"
    assert frozen["metric"] == report.winners["p"].metric
    assert frozen["trial_number"] == report.winners["p"].trial_number
    assert (frozen["edge_advisory"], frozen["edge_advisory_status"]) == (None, "unavailable")

    status_path = tmp_path / "status.json"
    mcp_runner._write_status(
        status_path,
        {"run_id": "r0", "returncode": 0, "error_class": None, "cleanup_confirmed": True},
        result_snapshot=snapshot,
        result_snapshot_error=None,
    )

    assert json.loads(status_path.read_text())["result_snapshot_state"] == "complete"


def test_terminal_snapshot_reports_running_attempts_from_the_status_read(
    tmp_path: Path,
) -> None:
    """RUNNING identities come from the one tolerant read, unchanged in shape."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'studies.journal'}",
        phases=[
            Phase(
                name="p",
                n_trials=2,
                sampler=SEEDED_RANDOM,
                search_space={"x": {"type": "int", "low": 0, "high": 9}},
            )
        ],
    )
    study = new_phase_study(experiment, "p")
    identified = study.ask()
    identified.set_user_attr("phasesweep_generation_id", "current-generation")
    identified.set_user_attr("phasesweep_attempt_id", "current-attempt")
    # Its objective recorded a failure before the orchestrator died, so recovery keeps it.
    identified.set_user_attr(
        TRIAL_OUTCOME_ATTR,
        trial_outcome(1, "failure"),
    )
    # A RUNNING row with no attempt identity: reported with null identity, never
    # dropped, so the counts and the list agree. It recorded nothing, so recovery
    # records it as interrupted.
    study.ask()

    snapshot = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id="current-generation",
    )

    phase = snapshot["status"]["phases"][0]
    assert phase["trials"]["RUNNING"] == 2
    assert phase["trial_data_available"] is True
    assert phase["running_attempts"] == [
        {
            "trial_number": 0,
            "generation_id": "current-generation",
            "attempt_id": "current-attempt",
            "recovers_as": "FAIL",
        },
        {
            "trial_number": 1,
            "generation_id": None,
            "attempt_id": None,
            "recovers_as": "INTERRUPTED",
        },
    ]

    finalized = mcp_runner.finalize_result_snapshot(
        snapshot,
        confirmed_attempt_ids={"current-attempt"},
    )

    finalized_phase = finalized["status"]["phases"][0]
    assert finalized_phase["trials"] == {"RUNNING": 1, "FAIL": 1}
    assert finalized_phase["generation_trials"] == {"RUNNING": 0, "FAIL": 1}
    assert finalized_phase["running_attempts"] == [
        {"trial_number": 1, "generation_id": None, "attempt_id": None, "recovers_as": "INTERRUPTED"}
    ]

    fully_finalized = mcp_runner.finalize_result_snapshot(
        snapshot,
        confirmed_attempt_ids={"current-attempt", "allocated-attempt"},
        confirmed_attempt_locations={
            "allocated-attempt": ("p", 1, "prior-generation"),
        },
    )

    fully_finalized_phase = fully_finalized["status"]["phases"][0]
    assert fully_finalized_phase["trials"] == {"RUNNING": 0, "FAIL": 1, "INTERRUPTED": 1}
    assert fully_finalized_phase["generation_trials"] == {"RUNNING": 0, "FAIL": 1}
    assert fully_finalized_phase["running_attempts"] == []


def _engine_winner(
    trial_number: int, *, metric: float = 0.25, attempt_id: str = "engine-attempt"
) -> Winner:
    """Build a phase winner with the trial identity retained by snapshot tests."""
    return Winner(
        trial_number=trial_number,
        params={"x": 3},
        effective_overrides={"x": 3},
        metric=metric,
        completion={"incomplete": False},
        generation_id="engine-generation",
        attempt_id=attempt_id,
        source=WinnerSource(
            kind="phase_trial",
            phase="p",
            trial_number=trial_number,
            generation_id="engine-generation",
            attempt_id=attempt_id,
        ),
        confound=single_trial_confound(trial_number),
    )


def test_snapshot_refuses_an_engine_winner_without_confound_verdicts(tmp_path: Path) -> None:
    """A winner that carries no confound block cannot be frozen, so no verdict is invented."""
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1)
    winner = _engine_winner(1)
    winner.confound = None

    with pytest.raises(RuntimeError, match="missing confound verdicts"):
        mcp_runner.capture_result_snapshot(
            experiment, generation_id="engine-generation", engine_winners={"p": winner}
        )


def test_snapshot_freezes_engine_winners_without_rereading_files(tmp_path: Path) -> None:
    """Engine winners freeze without rereading files; observed values survive the stored view."""
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1)
    winner = _engine_winner(4)
    winner.gates = [{"type": "g", "passed": True}]
    winner.observed = {"peak": 7.5, "steps": 3.0}

    snapshot = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id="engine-generation",
        engine_winners={"p": winner},
    )

    # No winner file exists anywhere on disk; the frozen winner is exactly
    # the engine's own in-memory outcome, and the status agrees it is present.
    assert [phase["winner_present"] for phase in snapshot["status"]["phases"]] == [True]
    (frozen,) = snapshot["winners"]
    assert frozen["phase"] == "p"
    assert frozen["trial_number"] == 4
    assert frozen["metric"] == 0.25
    assert frozen["gates_passed"] is True
    assert frozen["incomplete"] is False
    assert frozen["generation_id"] == "engine-generation"
    assert frozen["source"] == {
        "kind": "phase_trial",
        "phase": "p",
        "trial_number": 4,
        "generation_id": "engine-generation",
        "attempt_id": "engine-attempt",
    }
    assert frozen["observed"] == {"peak": 7.5, "steps": 3.0}
    assert frozen["repeats"] is None
    stored = RunResultSnapshot.model_validate(snapshot)
    (phase,) = _frozen_result_payload(stored)["phases"]
    assert phase["observed"] == {"peak": 7.5, "steps": 3.0}


def test_snapshot_freezes_the_repeats_summary_without_config_strings(tmp_path: Path) -> None:
    """A group winner's spread is frozen; the repeat key and member identities are not."""
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1)

    def member(number: int, seed: int, metric: float) -> RepeatMember:
        return {
            "trial_number": number,
            "repeat": seed,
            "metric": metric,
            "generation_id": "engine-generation",
            "attempt_id": f"attempt-{number}",
            "objective_provenance": {"schema_version": 1},
            "trainer_input": {"schema_version": 1},
            "constraints": {},
            "observed": {},
        }

    winner = _engine_winner(5, metric=0.3, attempt_id="attempt-5")
    winner.repeats = {
        "key": "trainer.secret_seed_name",
        "reduce": "median",
        "spread": spread([0.2, 0.3, 0.7]),
        "members": [member(3, 0, 0.2), member(4, 1, 0.3), member(5, 2, 0.7)],
    }

    snapshot = mcp_runner.capture_result_snapshot(
        experiment,
        generation_id="engine-generation",
        engine_winners={"p": winner},
    )

    (frozen,) = snapshot["winners"]
    expected = {
        "reduce": "median",
        "n": 3,
        "mean": pytest.approx(0.4),
        "sd": pytest.approx(statistics.stdev([0.2, 0.3, 0.7])),
        "min": 0.2,
        "max": 0.7,
        "member_trials": [3, 4, 5],
    }
    assert frozen["repeats"] == expected
    assert "secret_seed_name" not in json.dumps(snapshot)
    (phase,) = _frozen_result_payload(RunResultSnapshot.model_validate(snapshot))["phases"]
    assert phase["repeats"] == expected


def test_snapshot_carries_the_pooled_noise_band_of_a_group_tie(tmp_path: Path) -> None:
    """An agent reads the band a within-noise count was judged against: pooled sd and its df."""
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1)
    winner = _engine_winner(1)
    winner.confound = {
        **single_trial_confound(1),
        "ranked_trials": [0, 1, 2, 3],
        "ranked_groups": [[0, 1], [2, 3]],
        "checks": {
            **single_trial_confound(1)["checks"],
            "tie": {
                "verdict": "heterogeneous",
                "detail": {"tied_trials": [], "within_noise": [3], "pooled_sd": 0.05, "df": 2},
            },
        },
    }

    snapshot = mcp_runner.capture_result_snapshot(
        experiment, generation_id="engine-generation", engine_winners={"p": winner}
    )

    (frozen,) = snapshot["winners"]
    assert frozen["confound"]["tie"] == {
        "verdict": "heterogeneous",
        "remedy": None,
        "tied_trials": 0,
        "within_noise": 1,
        "pooled_sd": 0.05,
        "df": 2,
    }
    stored = RunResultSnapshot.model_validate(snapshot)
    assert stored.winners[0].confound.tie.df == 2


@pytest.mark.parametrize("from_phase", [None, "b"])
@pytest.mark.integration
def test_failed_fingerprint_preflight_preserves_published_results(
    tmp_path: Path,
    from_phase: str | None,
) -> None:
    """A refused resume writes no generation and leaves pointers and published artifacts alone.

    Its terminal snapshot represents the refused run's own id, which names no
    generation, and reports the prior publication unchanged.
    """
    phases = [
        Phase(
            name="a", n_trials=1, fixed_overrides={"k": 1}, sampler=SEEDED_RANDOM, search_space={}
        ),
        Phase(name="b", n_trials=1, inherits=["a"], sampler=SEEDED_RANDOM, search_space={}),
    ]
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), phases=phases
    )
    run_experiment(experiment)
    first_generation = published_generation_id(experiment)
    assert first_generation is not None

    protected_paths = [
        _generation_path(experiment),
        _last_successful_generation_path(experiment),
        _generation_summary_path(experiment, first_generation),
        *(_generation_winner_path(experiment, first_generation, phase.name) for phase in phases),
    ]
    before = {path: path.read_bytes() for path in protected_paths}
    generations_before = set(_generations_dir(_experiment_dir(experiment)).iterdir())
    changed = experiment.model_copy(
        update={
            "phases": [
                phases[0].model_copy(update={"fixed_overrides": {"k": 2}}),
                phases[1],
            ]
        }
    )
    callback_generations: list[str] = []
    captured: list[dict[str, object]] = []

    def capture_failed_resume(report: TerminalReport) -> None:
        assert isinstance(report.primary_error, RuntimeError)
        callback_generations.append(report.generation_id)
        captured.append(
            mcp_runner.capture_result_snapshot(
                changed,
                generation_id=report.generation_id,
            )
        )

    with pytest.raises(RuntimeError, match="different config"):
        run_experiment(
            changed,
            from_phase=from_phase,
            terminal_callback=capture_failed_resume,
        )

    [refused_generation] = callback_generations
    [snapshot] = captured
    status = snapshot["status"]
    assert isinstance(status, dict)
    assert status["current_generation_id"] == first_generation
    assert status["published_generation_id"] == first_generation
    assert status["represented_generation_id"] == refused_generation
    assert status["is_published"] is False
    assert status["summary_present"] is False
    assert all(phase["generation_trials"] == {} for phase in status["phases"])
    assert snapshot["winners"] == []
    assert {path: path.read_bytes() for path in protected_paths} == before
    assert published_generation_id(experiment) == first_generation
    assert set(_generations_dir(_experiment_dir(experiment)).iterdir()) == generations_before


@pytest.mark.parametrize("terminal_state", ["COMPLETE", "INFEASIBLE", "FAIL", "INTERRUPTED"])
def test_pending_snapshot_uses_actual_recovered_state_without_changing_frozen_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_state: TrialStateName
) -> None:
    """Recovered pending evidence updates only its frozen row, including a finalization retry."""
    run_id = "srv-pending-result"
    config = write_srv_config(tmp_path)
    if terminal_state == "INFEASIBLE":
        # The trial below measures 1.0, outside this bound.
        fields = yaml.safe_load(config.read_text())
        fields["metric"]["max"] = 0.5
        config.write_text(yaml.safe_dump(fields))
    number = write_launched_stale_trial(config, cleanup_confirmed=False, generation_id=run_id)
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)
    _app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    stage_dead_run(store, run_id, config, registry.get("srv").id, cleanup_uncertain=True)
    raw = mcp_runner.capture_result_snapshot(experiment, generation_id=run_id)
    frozen = RunResultSnapshot.model_validate(raw)
    phase = frozen.status.phases[0]
    assert phase.running_attempts is not None
    attempt_id = phase.running_attempts[0].attempt_id
    assert attempt_id is not None
    phase.running_attempts[0].recovers_as = "EVIDENCE_PENDING"
    phase.trials["FAIL"] = 4
    raw = frozen.model_dump(mode="json")
    with pytest.raises(RuntimeError, match="lacks the terminal state"):
        mcp_runner.finalize_result_snapshot(raw, confirmed_attempt_ids={attempt_id})
    write_run_status(
        store,
        run_id,
        returncode=1,
        error_class="UnsafeProcessCleanupError",
        cleanup_confirmed=False,
        result_snapshot_state="complete",
        result_snapshot=raw,
    )
    study = phase_study(experiment)
    pending = study.get_trials()[number]
    active = optuna.Trial(study, pending._trial_id)
    active.set_user_attr(
        TRIAL_OUTCOME_ATTR,
        trial_outcome(
            1,
            "interrupted"
            if terminal_state == "INTERRUPTED"
            else "failure"
            if terminal_state in {"INFEASIBLE", "FAIL"}
            else "success",
        ),
    )
    if terminal_state in {"COMPLETE", "INFEASIBLE"}:
        study.tell(number, 1.0)
    else:
        study.tell(number, state=optuna.trial.TrialState.FAIL)
    study.set_user_attr(CLEANUP_RECOVERED_TRIALS_ATTR, [number])
    monkeypatch.setattr(mcp_recovery, "kill_stale_group", lambda *_args, **_kwargs: True)

    def interrupted_finalization(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise OSError("interrupted snapshot persistence")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(mcp_recovery, "finalize_result_snapshot", interrupted_finalization)
        with pytest.raises(mcp_recovery.RunRecoveryError, match="failed to finalize"):
            mcp_recovery.recover_run(registry.state_dir, run_id, confirm=True, emit=lambda _: None)
    # A later measured trial must not replace the captured counts on retry.
    study.add_trial(optuna.trial.create_trial(value=2.0))
    mcp_recovery.recover_run(registry.state_dir, run_id, confirm=True, emit=lambda _: None)
    status = json.loads(store.status_path(run_id).read_text())
    recovered = status["result_snapshot"]["status"]["phases"][0]
    expected = {"RUNNING": 0, "FAIL": 4}
    expected[terminal_state] = expected.get(terminal_state, 0) + 1
    assert recovered["trials"] == expected
    assert recovered["generation_trials"] == {"RUNNING": 0, terminal_state: 1}
    assert recovered["running_attempts"] == []
    assert "EVIDENCE_PENDING" not in recovered["trials"]
    assert status["result_snapshot_state"] == "complete"
    assert len(study.get_trials()) == 2


@pytest.mark.integration
def test_recover_run_keeps_the_producing_verdict_after_a_reread(tmp_path: Path) -> None:
    """A frozen pending trial takes its verdict from the study that launched it."""
    metric = Metric(extractor=JsonExtractor(type="json", path="r.json", key="x"))
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        metric=metric,
        phases=[Phase(name="p", n_trials=1, gpu_policy="none")],
    )
    config = write_experiment_config(tmp_path / "srv.yaml", experiment)
    winner = run_experiment(experiment)["p"]
    run_id = winner.generation_id
    assert run_id is not None and winner.attempt_id is not None

    original = phase_study(experiment)
    original.set_user_attr(CLEANUP_RECOVERED_TRIALS_ATTR, [winner.trial_number])
    _app, registry, store = make_mcp_app(
        write_srv_catalog(tmp_path, config, allow=ALLOW_SIDE_EFFECTS)
    )
    stage_dead_run(store, run_id, config, registry.get("srv").id, cleanup_uncertain=True)
    snapshot = RunResultSnapshot.model_validate(
        capture_result_snapshot(experiment, generation_id=run_id)
    )
    [phase] = snapshot.status.phases
    phase.trials = {"RUNNING": 1}
    phase.generation_trials = {"RUNNING": 1}
    phase.running_attempts = [
        RunningAttemptSnapshot(
            trial_number=winner.trial_number,
            generation_id=run_id,
            attempt_id=winner.attempt_id,
            recovers_as="EVIDENCE_PENDING",
        )
    ]
    write_run_status(
        store,
        run_id,
        returncode=1,
        error_class="UnsafeProcessCleanupError",
        cleanup_confirmed=False,
        result_snapshot_state="complete",
        result_snapshot=snapshot.model_dump(mode="json"),
    )
    reread = experiment.model_copy(
        update={
            "metric": Metric(extractor=JsonExtractor(type="json", path="r.json", key="missing")),
        }
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(reread)
    study = addressed_phase_study(reread, "p")
    [copy] = study.get_trials()
    assert copy.state == optuna.trial.TrialState.FAIL
    assert original.get_trials()[winner.trial_number].state == optuna.trial.TrialState.COMPLETE

    mcp_recovery.recover_run(registry.state_dir, run_id, confirm=True, emit=lambda _: None)
    outcome = json.loads(store.status_path(run_id).read_text())
    [phase_result] = outcome["result_snapshot"]["status"]["phases"]
    assert phase_result["trials"] == {"RUNNING": 0, "COMPLETE": 1}
    assert phase_result["generation_trials"] == {"RUNNING": 0, "COMPLETE": 1}


def test_run_results_say_whether_the_run_wrote_its_generation(tmp_path: Path) -> None:
    """get_run_results reports run_wrote_generation as get_run_status does: false for a replay whose winners are the earlier generation's."""
    config = write_experiment(
        tmp_path / "srv.yaml",
        experiment="srv",
        trial_command="echo x=0.5 {overrides}",
        metric={"extractor": {"type": "log_regex", "pattern": r"x=(?P<value>[0-9.eE+-]+)"}},
        storage="auto",
        workdir=str(tmp_path / "runs"),
        provenance={"revision": "rev-1"},
        phases=[
            {
                "name": "p",
                "n_trials": 2,
                "sampler": {"type": "random", "seed": 0},
                "search_space": {"x": {"type": "int", "low": 0, "high": 10}},
            }
        ],
    )
    app, _registry, store = make_mcp_app(write_srv_catalog(tmp_path, config))
    assert run_claimed_runner(store, "srv-first", config) == 0
    assert run_claimed_runner(store, "srv-replay", config) == 0

    first, replay = app.winners("srv-first"), app.winners("srv-replay")

    assert (first["run_wrote_generation"], replay["run_wrote_generation"]) == (True, False)
    for run_id, results in (("srv-first", first), ("srv-replay", replay)):
        assert results["run_wrote_generation"] == app.status(run_id)["run_wrote_generation"]
    assert replay["represented_generation_id"] == "srv-first"
    assert [phase["winner_generation"] for phase in replay["phases"]] == ["represented_generation"]


def _repeats_run_read_live_then_frozen(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, object], Path, Path, RunStore, str]:
    """Read one repeats run's winners while it runs, then after its snapshot is frozen.

    Its two grid cells tie within noise, so the winner carries a tie group whose params
    include the configuration-only value ``SECRET_ARCH``.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--epochs', type=int)
        parser.add_argument('--seed', type=int)
        args, _ = parser.parse_known_args()
        print(f'x={(0.48 if args.seed == 1 else 0.52) + (0.005 if args.epochs == 8 else 0)}')
        """,
    )
    phase = Phase(
        name="epochs",
        n_trials=4,
        gpu_policy="none",
        repeats=Repeats(key="seed", values=[1, 2]),
        sampler=Sampler(type="grid", seed=0),
        search_space={
            "epochs": CategoricalParam(type="categorical", choices=[8, 16]),
            "arch": CategoricalParam(type="categorical", choices=["SECRET_ARCH"]),
        },
    )
    config = tmp_path / "srv.yaml"
    write_experiment_config(
        config, make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    )
    catalog = write_srv_catalog(tmp_path, config, visible_params="all")
    registry = Registry.load(catalog)
    # The run executes the catalog's own config, so the catalog matches what it produced.
    experiment = registry.get("srv").experiment
    store = RunStore(registry.state_dir)
    run_id = "srv-repeats"
    stage_live_run(store, run_id, config, "srv", visible_params_at_launch="all")
    run_experiment(experiment, generation_id=run_id)
    app = PhaseSweepMCP(registry, store)
    live = app.winners(run_id)
    write_run_status(
        store,
        run_id,
        returncode=0,
        error_class=None,
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(experiment, generation_id=run_id),
    )
    return live, app.winners(run_id), catalog, config, store, run_id


@pytest.mark.integration
def test_live_and_frozen_results_of_one_run_are_the_same_payload(tmp_path: Path) -> None:
    """get_run_results gives the same winners, advice and tie groups live as frozen; only result_source differs."""
    live, frozen, *_ = _repeats_run_read_live_then_frozen(tmp_path)

    assert (live["result_source"], frozen["result_source"]) == (
        "current_shared_study",
        "frozen_run_snapshot",
    )
    assert frozen["published_config_matches_current"] is True
    (phase,) = frozen["phases"]
    assert phase["tie_groups"][0]["params"] == {"epochs": 8, "arch": "SECRET_ARCH"}
    assert {key: value for key, value in live.items() if key != "result_source"} == {
        key: value for key, value in frozen.items() if key != "result_source"
    }


@pytest.mark.integration
def test_catalog_edit_leaves_a_live_read_describing_the_run_as_frozen(tmp_path: Path) -> None:
    """After launch, adding a phase that inherits the winner's changes no remedy, live or frozen."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys
        parser = argparse.ArgumentParser()
        parser.add_argument('--x', type=int)
        args, _ = parser.parse_known_args()
        if args.x == 3:
            sys.exit(1)
        print(f'x={args.x}')
        """,
    )
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 3])},
    )
    launched = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    config = write_experiment_config(tmp_path / "srv.yaml", launched)
    catalog = write_srv_catalog(tmp_path, config, visible_params="all")
    registry = Registry.load(catalog)
    store = RunStore(registry.state_dir)
    run_id = "srv-edited"
    stage_live_run(store, run_id, config, "srv", visible_params_at_launch="all")
    run_experiment(registry.get("srv").experiment, generation_id=run_id)
    write_experiment_config(
        config,
        launched.model_copy(
            update={
                "phases": [
                    phase,
                    Phase(name="q", n_trials=1, inherits=["p"], sampler=SEEDED_RANDOM),
                ]
            }
        ),
    )
    app = PhaseSweepMCP(Registry.load(catalog), store)
    live = app.winners(run_id)
    write_run_status(
        store,
        run_id,
        returncode=0,
        error_class=None,
        result_snapshot_state="complete",
        result_snapshot=capture_result_snapshot(
            registry.get("srv").experiment, generation_id=run_id
        ),
    )
    frozen = app.winners(run_id)

    assert (live["result_source"], frozen["result_source"]) == (
        "current_shared_study",
        "frozen_run_snapshot",
    )
    (live_phase,), (frozen_phase,) = live["phases"], frozen["phases"]
    assert frozen_phase["confound"]["survivorship"]["verdict"] == "heterogeneous"
    assert live_phase["confound"] == frozen_phase["confound"]


@pytest.mark.integration
def test_frozen_tie_groups_follow_a_narrowed_catalog_policy(tmp_path: Path) -> None:
    """A frozen run's tie-group params are redacted by the current catalog when it narrows visible_params."""
    _live, _frozen, catalog, config, store, run_id = _repeats_run_read_live_then_frozen(tmp_path)

    write_srv_catalog(tmp_path, config, visible_params=["epochs"])
    payload = PhaseSweepMCP(Registry.load(catalog), store).winners(run_id)

    assert payload["result_source"] == "frozen_run_snapshot"
    (phase,) = payload["phases"]
    assert phase["params_redacted"] is True
    assert phase["tie_groups"][0]["params"] == {"epochs": 8, "arch": "<redacted>"}
    assert_no_sensitive(payload, ["SECRET_ARCH"])
