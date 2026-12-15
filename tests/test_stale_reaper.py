"""Stale trial reaper: detect RUNNING Optuna trials whose orchestrator died, kill any leaked process group (PID-reuse-safe via starttime check), and mark the trial FAIL. Fail-closed throughout — never silently advance the study while a leaked process may be live."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Container, Mapping
from pathlib import Path
from types import MappingProxyType

import optuna
import pytest

import phasesweep.engine.ledger as engine_ledger
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _register_active_attempt,
)
from phasesweep.engine.cleanup import _recover_study_trials
from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    ArtifactRootConflictError,
    PhaseAbortRefusedError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.fingerprints import _stamp_identity
from phasesweep.engine.guards import _preflight_existing_studies
from phasesweep.engine.paths import _attempt_dir, _attempts_dir, _experiment_dir, _phase_dir
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    CLEANUP_RECOVERED_TRIALS_ATTR,
    GENERATION_ID_ATTR,
    STUDY_SCHEMA_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
)
from phasesweep.engine.study_policy import _record_allocation_context
from phasesweep.errors import OperatorAction, ProcessCleanupUncertainError
from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION, STUDY_SCHEMA_VERSION
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    StaleProcessIdentity,
    cleanup_stale_trial_process,
    kill_stale_group,
    read_proc_starttime,
    read_stale_process_identity,
    stale_trial_process_decision,
)
from tests.conftest import (
    addressed_phase_study,
    cli_refusal_text,
    fresh_identity,
    make_experiment,
    new_phase_study,
    patch_rejected_trial_user_attr,
    reaped_pid,
    study_name,
    write_trainer,
)
from tests.ledger_fixtures import append_journal_tail, write_fixture_config
from tests.mcp_helpers import stage_dead_run
from tests.recovery_helpers import (
    fabricate_registered_attempt,
    fabricate_stale_trial,
    make_stale_trial_dirs,
    write_trial_identity,
)

#: A PID namespace recorded with a fabricated identity whose cleanup is stubbed or settled by boot.
_RECORDED_NAMESPACE = "pid:[4026539001]@100"


def _claimed_over(
    experiment: Experiment, studies: Mapping[str, object]
) -> engine_ledger.ClaimedLedger:
    """Hand preflight a claimed handle over exactly the given studies.

    Preflight only ever inspects the studies its handle carries, so tests of
    its error handling stand in for :func:`claim_ledger`'s discovery with
    hand-built (or deliberately broken) study objects instead of running it.

    :param Experiment experiment: Experiment the handle is claimed for.
    :param Mapping[str, object] studies: One study stand-in per phase name.
    :return engine_ledger.ClaimedLedger: Handle whose ``studies`` are ``studies``.
    """
    validated = engine_ledger.validate_ledger(experiment)
    return engine_ledger.ClaimedLedger(
        experiment=experiment,
        storage_url=validated.storage_url,
        artifact_root=validated.artifact_root,
        recorded_root=validated.artifact_root,
        format_scan_failure=None,
        journal=None,
        studies=MappingProxyType({name: (study,) for name, study in studies.items()}),
        memory_storage=None,
    )


@pytest.mark.integration
@pytest.mark.skipif(
    sys.platform != "linux", reason="trainer observes its orphan through Linux procfs"
)
def test_run_reaps_later_phase_orphan_before_first_phase_launch(tmp_path: Path) -> None:
    """A new generation starts only after every existing phase is recovered."""
    trainer = write_trainer(
        tmp_path,
        """
        import os
        from pathlib import Path

        stat_path = Path("/proc") / os.environ["STALE_PID"] / "stat"
        if stat_path.exists():
            state = stat_path.read_text().rsplit(")", 1)[1].strip().split()[0]
            alive = state != "Z"
        else:
            alive = False
        Path(os.environ["PHASESWEEP_TRIAL_DIR"], "orphan_alive.txt").write_text(str(alive))
        print("x=1.0")
        """,
    )
    experiment = make_experiment(
        experiment="cross_phase_orphan",
        persistent=tmp_path,
        trainer=trainer,
        phases=[
            Phase(name="a", n_trials=1, sampler=Sampler(type="random", seed=0), search_space={}),
            Phase(
                name="b",
                n_trials=2,
                sampler=Sampler(type="random", seed=0),
                search_space={"x": IntParam(type="int", low=0, high=10)},
            ),
        ],
    )
    stale = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        starttime = read_proc_starttime(stale.pid)
        assert starttime is not None
        # The env names the orphan before the trial is fabricated, so its
        # recorded trainer-env identity matches the run that must reap it.
        experiment = experiment.model_copy(update={"env": {"STALE_PID": str(stale.pid)}})
        study, _trial_dir, stale_number, attempt_dir = fabricate_stale_trial(
            experiment, "b", attempt_id="old-attempt"
        )
        write_trial_identity(
            attempt_dir,
            attempt_id="old-attempt",
            pid=stale.pid,
            pgid=os.getpgid(stale.pid),
            starttime=starttime,
        )
        _stamp_identity(study, fresh_identity(experiment, experiment.phases[1], {}))
        run_experiment(experiment)

        marker = next(
            (tmp_path / "runs" / experiment.experiment / "a").glob("trial_*/orphan_alive.txt")
        )
        assert marker.read_text() == "False"
        assert stale.poll() == -signal.SIGTERM
        assert study.get_trials(deepcopy=False)[stale_number].state == optuna.trial.TrialState.FAIL
    finally:
        if stale.poll() is None:
            os.killpg(stale.pid, signal.SIGKILL)
        stale.wait(timeout=5)


def test_mixed_preflight_errors_keep_cleanup_uncertainty_actionable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        phases=[
            Phase(name="a", n_trials=1, search_space={}),
            Phase(name="b", n_trials=1, search_space={}),
        ],
    )
    studies = {
        phase.name: optuna.create_study(study_name=phase.name, direction="minimize")
        for phase in experiment.phases
    }

    def reap(
        _study: optuna.Study, _experiment: Experiment, phase_name: str, **_kwargs
    ) -> tuple[int, int]:
        if phase_name == "a":
            raise ProcessCleanupUncertainError("cleanup uncertain")
        return 0, 0

    monkeypatch.setattr("phasesweep.engine.cleanup._recover_study_trials", reap)
    monkeypatch.setattr(
        "phasesweep.engine.guards._validate_study_schema",
        lambda _study, **_kwargs: (_ for _ in ()).throw(RuntimeError("schema read failed")),
    )

    with pytest.raises(ProcessCleanupUncertainError, match="multiple unsafe studies") as exc_info:
        _preflight_existing_studies(_claimed_over(experiment, studies))
    # The unexpected error names no remedy, so the aggregate borrows none from the refusal.
    assert exc_info.value.action is OperatorAction.INSPECT_LOGS


def test_preflight_keeps_attempts_reaped_before_a_later_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attempts recovery settled before a later trial refuses stay in the cleanup report."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    phase_name = experiment.phases[0].name
    studies = {phase_name: optuna.create_study(study_name=phase_name, direction="minimize")}

    def reap_one_then_refuse(
        _study: optuna.Study,
        _experiment: Experiment,
        name: str,
        *,
        recovered_attempts: dict[str, _AttemptRecord],
        **_kwargs: object,
    ) -> tuple[int, int]:
        recovered_attempts["reaped"] = _AttemptRecord(
            attempt_id="reaped",
            attempt_dir=Path("."),
            trial_dir=Path("."),
            generation_id="gen-reaped",
            phase_name=name,
            trial_number=0,
        )
        recovered_attempts["no-generation"] = _AttemptRecord(
            attempt_id="no-generation",
            attempt_dir=Path("."),
            trial_dir=Path("."),
            generation_id=None,
            phase_name=name,
            trial_number=1,
        )
        raise ProcessCleanupUncertainError("a later trial's cleanup is uncertain")

    monkeypatch.setattr("phasesweep.engine.cleanup._recover_study_trials", reap_one_then_refuse)
    report = _PreflightCleanupReport()

    with pytest.raises(ProcessCleanupUncertainError, match="cleanup is uncertain"):
        _preflight_existing_studies(_claimed_over(experiment, studies), cleanup_report=report)

    assert report.recovered_attempt_ids == {"reaped", "no-generation"}
    assert report.recovered_attempt_generations == {"reaped": "gen-reaped"}
    assert report.cleanup_confirmed is False


def test_registry_storage_failure_marks_cleanup_report_uncertain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An aborted registry scan cannot report cleanup as confirmed."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    failure = StudyStorageUnavailableError("registry storage unavailable")
    monkeypatch.setattr(
        "phasesweep.engine.cleanup._preflight_active_attempts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
    )
    report = _PreflightCleanupReport()

    with pytest.raises(StudyStorageUnavailableError, match="registry storage unavailable"):
        _preflight_existing_studies(_claimed_over(experiment, {}), cleanup_report=report)

    assert report.cleanup_confirmed is False
    assert report.error is failure


@pytest.mark.integration
def test_kill_stale_group_escalates_to_sigkill():
    """A child that ignores SIGTERM must still be killed within the grace window."""
    # Spawn a child that ignores SIGTERM and only dies on SIGKILL.
    proc = subprocess.Popen(
        [
            "python3",
            "-c",
            ("import signal, time;signal.signal(signal.SIGTERM, signal.SIG_IGN);time.sleep(60)"),
        ],
        start_new_session=True,
    )
    try:
        # Give it a moment to install the handler.
        time.sleep(0.3)
        st = read_proc_starttime(proc.pid)
        assert st is not None

        sent = kill_stale_group(proc.pid, st, grace_seconds=1.5)
        assert sent is True

        # After kill_stale_group returns, the process must actually be dead within
        # a brief follow-up window (SIGKILL is asynchronous from the kernel side).
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        assert proc.poll() is not None, "Child survived kill_stale_group despite SIGKILL escalation"
    finally:
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=2)


def test_process_cleanup_logs_an_exited_group_as_info_and_a_refusal_as_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A recorded group found gone needs nothing from the reader; one cleanup cannot confirm does."""
    caplog.set_level(logging.INFO, logger="phasesweep.runtime.process")
    exited = reaped_pid()

    assert kill_stale_group(exited, 1, pgid=exited) is True
    # A live PID without its saved birth time is never signalled.
    assert kill_stale_group(os.getpid(), None) is False

    assert [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("Process cleanup:")
    ] == [
        (logging.INFO, "Process cleanup: the recorded process group has exited."),
        (
            logging.WARNING,
            "Process cleanup: saved process start time is unavailable; nothing will be signalled.",
        ),
    ]


def test_cleanup_stale_trial_process_accepts_prior_boot_without_signalling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = StaleProcessIdentity(
        schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
        attempt_id="old-boot-attempt",
        pid=12345,
        pgid=12345,
        proc_starttime=111,
        boot_id="old-boot",
        pid_namespace=_RECORDED_NAMESPACE,
        guardian_pid=reaped_pid(),
        guardian_starttime=1,
    )
    monkeypatch.setattr("phasesweep.runtime.reaper.read_boot_id", lambda: "current-boot")
    monkeypatch.setattr(
        "phasesweep.runtime.reaper.kill_stale_group",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("a prior-boot identity must never signal current processes")
        ),
    )

    assert cleanup_stale_trial_process(identity) is True


@pytest.mark.parametrize(
    ("recorded_boot", "current_boot"),
    [("recorded-boot", None), (None, "current-boot")],
    ids=["current-boot-unknown", "recorded-boot-unknown"],
)
def test_cleanup_stale_trial_process_never_signals_when_the_boot_cannot_be_told(
    monkeypatch: pytest.MonkeyPatch, recorded_boot: str | None, current_boot: str | None
) -> None:
    """A complete identity whose boot cannot be compared is refused, since its PIDs may be reused."""
    identity = StaleProcessIdentity(
        schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
        attempt_id="unknown-boot-attempt",
        pid=12345,
        pgid=12345,
        proc_starttime=111,
        boot_id=recorded_boot,
        pid_namespace=_RECORDED_NAMESPACE,
        guardian_pid=reaped_pid(),
        guardian_starttime=1,
    )
    monkeypatch.setattr("phasesweep.runtime.reaper.read_boot_id", lambda: current_boot)
    monkeypatch.setattr("phasesweep.runtime.reaper.read_pid_namespace", lambda: _RECORDED_NAMESPACE)
    monkeypatch.setattr(
        "phasesweep.runtime.reaper._stale_group_decision",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("an identity from an unknown boot must never reach the group check")
        ),
    )

    assert stale_trial_process_decision(identity).action == "refuse"
    assert cleanup_stale_trial_process(identity) is False


_MISSING = object()


@pytest.mark.integration
def test_allocation_context_covers_first_environment_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed first environment write does not poison abort recovery."""

    trainer = write_trainer(tmp_path, "print('x=1.0')")
    exp = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'first-write.journal'}",
        trainer=trainer,
        n_trials=1,
        sampler=Sampler(type="random", seed=1),
    )

    real_set_user_attr = optuna.Trial.set_user_attr
    failed = False

    def fail_first_environment_write(self: optuna.Trial, key: str, value: object) -> None:
        nonlocal failed
        if key == TRAINER_ENV_DIGEST_ATTR and not failed:
            failed = True
            raise OSError("first environment write failed")
        real_set_user_attr(self, key, value)

    monkeypatch.setattr(optuna.Trial, "set_user_attr", fail_first_environment_write)

    with pytest.raises(OSError, match="first environment write failed"):
        run_experiment(exp)

    resumed = exp.model_copy(update={"phases": [exp.phases[0].model_copy(update={"n_trials": 2})]})
    winners = run_experiment(resumed)

    assert winners["p"].metric == pytest.approx(1.0)
    study = addressed_phase_study(exp)
    trials = study.get_trials(deepcopy=False)
    assert [trial.state for trial in trials] == [
        optuna.trial.TrialState.FAIL,
        optuna.trial.TrialState.COMPLETE,
    ]
    assert TRAINER_ENV_DIGEST_ATTR not in trials[0].user_attrs
    assert run_experiment(resumed)["p"].metric == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("failure_site", "match"),
    [
        pytest.param("outcome", "could not record its interrupted outcome", id="outcome"),
        pytest.param("outcome-read", "could not read its recorded outcome", id="outcome-read"),
        pytest.param("policy-read", "could not record its interrupted outcome", id="policy-read"),
        pytest.param("ledger", "could not record its confirmed cleanup", id="ledger"),
        pytest.param("ledger-read", "could not record its confirmed cleanup", id="ledger-read"),
        pytest.param("tell", "could not make it terminal", id="tell"),
    ],
)
def test_reaper_reports_storage_failures_after_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_site: str,
    match: str,
) -> None:
    """Every failed durable recovery read or write is an operator-facing storage outage."""
    exp = make_experiment(workdir=tmp_path / "runs")
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    trial.set_user_attr(ATTEMPT_ID_ATTR, "tell-failure-attempt")
    trial.set_user_attr(TRIAL_DIR_ATTR, str(tmp_path / "runs" / "t" / "p" / "trial_00000"))

    def fake_identity(*_args: object, **_kwargs: object) -> StaleProcessIdentity:
        return StaleProcessIdentity(
            schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
            attempt_id="tell-failure-attempt",
            pid=99999,
            pgid=99999,
            proc_starttime=12345,
            boot_id="test-boot",
            pid_namespace=_RECORDED_NAMESPACE,
            guardian_pid=reaped_pid(),
            guardian_starttime=1,
        )

    monkeypatch.setattr("phasesweep.engine.attempts.read_stale_process_identity", fake_identity)
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process", lambda _, **_kwargs: True
    )

    if failure_site == "outcome-read":
        original_get_trials = study.get_trials
        reads = 0

        def read_trials(
            *,
            deepcopy: bool = True,
            states: Container[optuna.trial.TrialState] | None = None,
        ) -> list[optuna.trial.FrozenTrial]:
            """Fail the outcome-state read after the initial stale-trial capture."""
            nonlocal reads
            reads += 1
            if reads == 2:
                raise OSError("storage read failed")
            return original_get_trials(deepcopy=deepcopy, states=states)

        monkeypatch.setattr(study, "get_trials", read_trials)
    elif failure_site in {"policy-read", "ledger-read"}:
        original_get_attrs = study._storage.get_study_user_attrs
        reads = 0
        failed_read = 1 if failure_site == "policy-read" else 2

        def read_study_attrs(study_id: int) -> JsonObject:
            """Fail while loading the phase policy or the subsequent cleanup ledger."""
            nonlocal reads
            reads += 1
            if reads == failed_read:
                raise OSError("storage read failed")
            return original_get_attrs(study_id)

        monkeypatch.setattr(study._storage, "get_study_user_attrs", read_study_attrs)
    elif failure_site == "outcome":
        patch_rejected_trial_user_attr(
            monkeypatch,
            TRIAL_OUTCOME_ATTR,
            "storage write failed",
        )
    elif failure_site == "ledger":
        monkeypatch.setattr(
            study,
            "set_user_attr",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("storage write failed")),
        )
    else:
        monkeypatch.setattr(
            study,
            "tell",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("storage write failed")),
        )

    with pytest.raises(StudyStorageUnavailableError, match=match):
        _recover_study_trials(study, exp, exp.phases[0].name, confirm=True)

    assert study.trials[trial.number].state == optuna.trial.TrialState.RUNNING


def test_reaper_keeps_uncertain_cleanup_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unconfirmed cleanup retains the trial and names process inspection before recovery."""
    experiment = make_experiment(
        workdir=tmp_path / "runs", storage=f"journal:///{tmp_path / 'study.journal'}"
    )
    stale = fabricate_stale_trial(experiment, "p", attempt_id="uncertain-attempt")
    write_trial_identity(
        stale.attempt_dir, attempt_id="uncertain-attempt", pid=99999, pgid=99998, starttime=12345
    )
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process", lambda _, **_kwargs: False
    )
    report = _PreflightCleanupReport()

    with pytest.raises(ProcessCleanupUncertainError) as excinfo:
        _recover_study_trials(stale.study, experiment, "p", confirm=True, report=report)

    text = cli_refusal_text(excinfo.value)
    assert "pid=99999 pgid=99998" in text
    assert "List the group's members with `pgrep -a -g 99998`, then retry recovery" in text
    assert text.index("`pgrep") < text.index("fix:")
    assert "recover-run" in text
    assert report.uncertain_attempt_ids == {"uncertain-attempt"}
    assert stale.study.trials[stale.number].state == optuna.trial.TrialState.RUNNING
    assert CLEANUP_RECOVERED_TRIALS_ATTR not in stale.study.user_attrs


def test_recovery_refuses_a_study_bound_to_another_artifact_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovering one workdir never reaps trials another workdir's run owns.

    Workdir B's run bound ``t::p`` to root B and left a reapable RUNNING trial. A run
    from workdir A on the same ledger was refused at claim, so tree A is still unbound
    and its format checks pass. Recovering that run opens ``t::p`` live; without the
    per-study ownership check ``claim_ledger`` applies, it would reap B's trial. It must
    refuse in the engine's own words instead, leaving the shared ledger untouched.
    """
    ledger_dir = tmp_path / "shared-ledger"
    ledger_dir.mkdir()
    owner = write_fixture_config(tmp_path / "b.yaml", ledger_dir=ledger_dir, workdir=tmp_path / "b")
    config_a = tmp_path / "a.yaml"
    recovering = write_fixture_config(config_a, ledger_dir=ledger_dir, workdir=tmp_path / "a")
    study, _, owned_number, attempt_dir = fabricate_stale_trial(owner, "p", attempt_id="b-attempt")
    write_attempt_lifecycle(attempt_dir, attempt_id="b-attempt", state="allocated")
    ledger_file = ledger_dir / "study.journal"
    before = ledger_file.read_bytes()

    state_dir = tmp_path / "mcp-state"
    run_id = "a-refused-run"
    stage_dead_run(
        RunStore(state_dir), run_id, config_a, recovering.experiment, cleanup_uncertain=True
    )
    monkeypatch.setattr("phasesweep.mcp.recovery.kill_stale_group", lambda *_a, **_k: True)

    with pytest.raises(RunRecoveryError) as excinfo:
        recover_run(state_dir, run_id, confirm=True, emit=lambda _message: None)

    states = {trial.number: trial.state for trial in study.get_trials(deepcopy=False)}
    assert states[owned_number] == optuna.trial.TrialState.RUNNING
    assert ledger_file.read_bytes() == before
    assert isinstance(excinfo.value.__cause__, ArtifactRootConflictError)
    assert str(excinfo.value) == str(excinfo.value.__cause__)
    assert f"publishes into artifact root {str(_experiment_dir(owner))!r}" in str(excinfo.value)


def _fabricate_registered_journal_attempt(
    tmp_path: Path,
    *,
    attempt_id: str,
) -> tuple[Experiment, Path, Path]:
    """Create an allocated registry entry backed by a journal study."""
    ledger = tmp_path / "attempts.journal"
    experiment = make_experiment(
        experiment="journal-attempt",
        workdir=tmp_path / "runs",
        storage=f"journal:///{ledger}",
    )
    study = new_phase_study(experiment, "p")
    trial = study.ask()
    trial_dir, attempt_dir = make_stale_trial_dirs(experiment, "p", trial.number, attempt_id)
    _register_active_attempt(
        experiment,
        attempt_id=attempt_id,
        phase_name="p",
        study_name=study.study_name,
        trial_number=trial.number,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        generation_id="old-generation",
    )
    write_attempt_lifecycle(attempt_dir, attempt_id=attempt_id, state="allocated")
    return experiment, ledger, _attempts_dir(experiment) / f"{attempt_id}.json"


@pytest.mark.parametrize("tail", [b"{}\n", b"not-json\n{}\n"])
def test_registry_retains_attempt_when_journal_snapshot_is_unreadable(
    tmp_path: Path, tail: bytes
) -> None:
    """A journal that stays unreadable cannot discard a stale-attempt recovery record."""
    experiment, ledger, entry_path = _fabricate_registered_journal_attempt(
        tmp_path, attempt_id="journal-attempt"
    )
    ledger.write_bytes(ledger.read_bytes() + tail)
    ledger_before = ledger.read_bytes()
    entry_before = entry_path.read_bytes()

    _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

    assert ledger.read_bytes() == ledger_before
    assert entry_path.read_bytes() == entry_before


@pytest.mark.parametrize("tail", [b"not-json\n", b"not-json", b'{"unterminated"'])
def test_registry_reads_its_attempt_after_repairing_a_partial_journal_record(
    tmp_path: Path, tail: bytes
) -> None:
    """A partial final record is cut first, so the attempt is read as on a healthy journal."""
    (tmp_path / "healthy").mkdir()
    (tmp_path / "torn").mkdir()
    healthy_experiment, _, healthy_entry = _fabricate_registered_journal_attempt(
        tmp_path / "healthy", attempt_id="journal-attempt"
    )
    _preflight_active_attempts(healthy_experiment, _PreflightCleanupReport(), confirm=True)
    experiment, ledger, entry_path = _fabricate_registered_journal_attempt(
        tmp_path / "torn", attempt_id="journal-attempt"
    )
    complete, _ = append_journal_tail(ledger, tail)

    _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

    assert ledger.read_bytes().startswith(complete)
    assert not entry_path.exists()
    assert not healthy_entry.exists()

    def trial_states(experiment: Experiment) -> list[optuna.trial.TrialState]:
        study = addressed_phase_study(experiment)
        return [trial.state for trial in study.get_trials(deepcopy=False)]

    assert trial_states(experiment) == trial_states(healthy_experiment)


def test_registry_discards_attempt_whose_journal_ledger_is_gone_without_recreating_it(
    tmp_path: Path,
) -> None:
    """A deleted journal locator is confirmed absent, and inspecting it creates nothing.

    ``open_registry_study`` documents this directly: Optuna's own loader would
    create the missing file before reporting the study absent from it, leaving
    an empty ledger at a locator recovery was only inspecting; a missing file
    already proves the study is gone, and the journal snapshot reader never
    constructs anything that could bring it into existence.
    """

    def _exp(db_name: str) -> Experiment:
        return make_experiment(
            experiment="gone-ledger",
            workdir=tmp_path / "runs",
            storage=f"journal:///{tmp_path / db_name}",
            n_trials=1,
        )

    gone = tmp_path / "gone.journal"
    _study, _trial_dir, _number, attempt_dir = fabricate_registered_attempt(
        _exp("gone.journal"), "p", attempt_id="gone-attempt"
    )
    write_attempt_lifecycle(attempt_dir, attempt_id="gone-attempt", state="allocated")
    entry_path = _attempts_dir(_exp("gone.journal")) / "gone-attempt.json"
    gone.unlink()

    report = _PreflightCleanupReport()
    _preflight_active_attempts(_exp("current.journal"), report, confirm=True)

    assert not entry_path.exists()
    assert not gone.exists()
    assert report.cleanup_confirmed is True
    assert report.recovered_attempt_ids == set()


@pytest.mark.parametrize(
    "identity_change",
    [None, "attempt", "generation", "missing-attempt", "missing-generation", "exited-lifecycle"],
)
def test_registry_terminal_cleanup_requires_matching_attempt_identity(
    tmp_path: Path, identity_change: str | None
) -> None:
    """A stale registry entry cannot consume a replacement trial's cleanup evidence, nor take a lifecycle claim of exit over the unconfirmed cleanup its terminal trial recorded."""
    experiment = make_experiment(
        experiment="terminal-identity",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'ledger.journal'}",
    )
    old_dir = _phase_dir(experiment, "p") / "trial_00000__old-attempt"
    old_dir.mkdir(parents=True)
    old_attempt_dir = _attempt_dir(_phase_dir(experiment, "p"), "old-attempt")
    old_attempt_dir.mkdir(parents=True)
    if identity_change == "exited-lifecycle":
        write_attempt_lifecycle(
            old_attempt_dir,
            attempt_id="old-attempt",
            state="exited",
            ended_by="trainer",
            return_code=0,
            cleanup_confirmed=True,
        )
    else:
        write_attempt_lifecycle(old_attempt_dir, attempt_id="old-attempt", state="allocated")
    _register_active_attempt(
        experiment,
        attempt_id="old-attempt",
        phase_name="p",
        study_name=study_name(experiment),
        trial_number=0,
        trial_dir=old_dir,
        attempt_dir=old_attempt_dir,
        generation_id="old-generation",
    )
    # A restored divergent ledger can reuse the number without preserving
    # the registry entry's attempt. Recovery must inspect that trial itself.
    storage = engine_ledger._resolve_storage(experiment.resolved_storage)
    study = optuna.create_study(study_name=study_name(experiment), storage=storage)
    study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    trial = study.ask()
    new_dir = tmp_path / "ledger-attempt"
    new_dir.mkdir()
    if identity_change != "missing-attempt":
        trial.set_user_attr(
            ATTEMPT_ID_ATTR, "new-attempt" if identity_change == "attempt" else "old-attempt"
        )
    if identity_change != "missing-generation":
        trial.set_user_attr(
            GENERATION_ID_ATTR,
            "new-generation" if identity_change == "generation" else "old-generation",
        )
    trial.set_user_attr(TRIAL_DIR_ATTR, str(new_dir))
    trial.set_user_attr(CLEANUP_CONFIRMED_ATTR, False)
    study.tell(trial, state=optuna.trial.TrialState.FAIL)

    # Registry recovery must keep working when this phase is no longer
    # declared; there may be no later per-phase scan to catch missing identity.
    experiment = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"name": "renamed"})]}
    )
    report = _PreflightCleanupReport()
    if identity_change == "generation":
        with pytest.raises(StudySchemaMismatchError, match="identifies generation"):
            _preflight_active_attempts(experiment, report, confirm=True)
    elif identity_change in {"missing-attempt", "missing-generation"}:
        with pytest.raises(ProcessCleanupUncertainError, match="identity is missing") as exc_info:
            _preflight_active_attempts(experiment, report, confirm=True)
        assert exc_info.value.action == OperatorAction.RESTORE_LEDGER
        assert report.uncertain_attempt_ids == {"old-attempt"}
    elif identity_change == "exited-lifecycle":
        with pytest.raises(ProcessCleanupUncertainError, match="process identity is missing"):
            _preflight_active_attempts(experiment, report, confirm=True)
        assert report.uncertain_attempt_ids == {"old-attempt"}
    else:
        _preflight_active_attempts(experiment, report, confirm=True)

    if identity_change is None:
        assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [0]
        assert report.recovered_attempt_ids == {"old-attempt"}
        inspection = _PreflightCleanupReport()
        _recover_study_trials(
            study, experiment, experiment.phases[0].name, confirm=False, report=inspection
        )
        assert inspection.cleanup_recovered_trials == inspection.reaped_running_trials == 0
    else:
        assert CLEANUP_RECOVERED_TRIALS_ATTR not in study.user_attrs
        assert report.recovered_attempt_ids == set()
        with pytest.raises(ProcessCleanupUncertainError) as exc_info:
            _recover_study_trials(study, experiment, experiment.phases[0].name, confirm=False)
        assert exc_info.value.action is (
            OperatorAction.RESTORE_LEDGER
            if identity_change == "missing-attempt"
            else OperatorAction.INSPECT_LOGS
        )
    assert bool(list(_attempts_dir(experiment).glob("*.json"))) == (
        identity_change
        in {"generation", "missing-attempt", "missing-generation", "exited-lifecycle"}
    )


def test_study_scan_confirms_a_terminal_trial_whose_launch_withheld_its_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal trial whose launch failed before any payload crossed settles from its lifecycle record in the study scan as in the registry scan, also after an interrupted ledger write."""
    experiment = make_experiment(
        experiment="withheld-payload",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'ledger.journal'}",
    )
    stale = fabricate_stale_trial(experiment, "p", attempt_id="withheld")
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="withheld", state="launching")
    [frozen] = stale.study.get_trials(deepcopy=False)
    optuna.Trial(stale.study, frozen._trial_id).set_user_attr(CLEANUP_CONFIRMED_ATTR, False)
    stale.study.tell(stale.number, state=optuna.trial.TrialState.FAIL)
    with monkeypatch.context() as interrupted:
        real_set_user_attr = optuna.Study.set_user_attr

        def stop_at_ledger(study: optuna.Study, key: str, value: object) -> None:
            if key == CLEANUP_RECOVERED_TRIALS_ATTR:
                raise RuntimeError("ledger write stopped")
            real_set_user_attr(study, key, value)

        interrupted.setattr(optuna.Study, "set_user_attr", stop_at_ledger)
        with pytest.raises(StudyStorageUnavailableError, match="ledger write stopped"):
            _recover_study_trials(stale.study, experiment, "p", confirm=True)
    assert CLEANUP_RECOVERED_TRIALS_ATTR not in stale.study.user_attrs

    report = _PreflightCleanupReport()
    _recover_study_trials(stale.study, experiment, "p", confirm=True, report=report)

    assert stale.study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [stale.number]
    assert report.cleanup_recovered_trials == 1
    assert report.process_actions == {
        _AttemptRecord(
            "withheld", stale.attempt_dir, stale.trial_dir, "old-generation", "p", stale.number
        ): False
    }


def test_registry_settlement_keeps_the_allocation_environment_across_an_interrupted_outcome_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered RUNNING trial that recorded no environment takes its allocation's digest before its outcome, as the study scan's does, so an interrupted settlement leaves it for the retry."""
    experiment = make_experiment(
        experiment="registry-environment",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'ledger.journal'}",
    )
    study = new_phase_study(experiment, "p")
    _record_allocation_context(study, generation_id="old-generation", trainer_environment="e" * 64)
    trial = study.ask()
    trial_dir, attempt_dir = make_stale_trial_dirs(experiment, "p", trial.number, "env-attempt")
    write_attempt_lifecycle(attempt_dir, attempt_id="env-attempt", state="allocated")
    _register_active_attempt(
        experiment,
        attempt_id="env-attempt",
        phase_name="p",
        study_name=study.study_name,
        trial_number=trial.number,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        generation_id="old-generation",
    )
    with monkeypatch.context() as interrupted:
        patch_rejected_trial_user_attr(interrupted, TRIAL_OUTCOME_ATTR, "outcome write stopped")
        with pytest.raises(StudyStorageUnavailableError, match="outcome write stopped"):
            _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)
    [stored] = study.get_trials(deepcopy=False)
    assert stored.state == optuna.trial.TrialState.RUNNING
    assert stored.user_attrs[TRAINER_ENV_DIGEST_ATTR] == "e" * 64

    report = _PreflightCleanupReport()
    _preflight_active_attempts(experiment, report, confirm=True)

    [stored] = study.get_trials(deepcopy=False)
    assert stored.state == optuna.trial.TrialState.FAIL
    assert stored.user_attrs[TRAINER_ENV_DIGEST_ATTR] == "e" * 64
    assert report.recovered_attempt_ids == {"env-attempt"}


def test_relative_registry_storage_recovers_from_the_registration_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing cwd cannot redirect stale-trial repair into a new database."""
    registration_cwd = tmp_path / "registration"
    recovery_cwd = tmp_path / "recovery"
    registration_cwd.mkdir()
    recovery_cwd.mkdir()
    monkeypatch.chdir(registration_cwd)
    experiment = make_experiment(
        experiment="relative-registry",
        workdir=tmp_path / "runs",
        storage="journal:///studies.journal",
        n_trials=1,
    )
    _study, _, stale_number, attempt_dir = fabricate_registered_attempt(
        experiment, "p", attempt_id="relative-attempt"
    )
    write_attempt_lifecycle(attempt_dir, attempt_id="relative-attempt", state="allocated")

    monkeypatch.chdir(recovery_cwd)
    report = _PreflightCleanupReport()
    _preflight_active_attempts(experiment, report, confirm=True)

    # The journal backend reopens its file on every read, so a handle built on
    # the relative URL would now follow the new cwd; read the original ledger
    # through its absolute path instead.
    registered_ledger = f"journal:///{registration_cwd / 'studies.journal'}"
    study = optuna.load_study(
        study_name=study_name(experiment),
        storage=engine_ledger._resolve_storage(registered_ledger),
    )
    assert study.get_trials(deepcopy=False)[stale_number].state == optuna.trial.TrialState.FAIL
    assert report.recovered_attempt_ids == {"relative-attempt"}
    assert not (recovery_cwd / "studies.journal").exists()
    assert not list(_attempts_dir(experiment).glob("*.json"))


@pytest.mark.integration
def test_registry_repairs_partial_allocation_before_attempt_attr(tmp_path: Path) -> None:
    """A registry entry survives an Optuna failure before the first trial attr."""
    trainer = write_trainer(tmp_path, "print('x=1.0')")
    experiment = make_experiment(
        experiment="partial-registration",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'partial.journal'}",
        trainer=trainer,
        n_trials=2,
        sampler=Sampler(type="random", seed=1),
    )
    study, _trial_dir, stale_number, attempt_dir = fabricate_registered_attempt(
        experiment,
        "p",
        attempt_id="partial-attempt",
        persist_trial_attempt_id=False,
        persist_trial_generation_id=False,
    )
    _stamp_identity(study, fresh_identity(experiment, experiment.phases[0], {}))
    write_attempt_lifecycle(attempt_dir, attempt_id="partial-attempt", state="allocated")

    winners = run_experiment(experiment)

    assert "p" in winners
    trials = {trial.number: trial for trial in study.get_trials(deepcopy=False)}
    states = {number: trial.state for number, trial in trials.items()}
    assert states[stale_number] == optuna.trial.TrialState.FAIL
    assert optuna.trial.TrialState.COMPLETE in states.values()
    assert trials[stale_number].user_attrs[ATTEMPT_ID_ATTR] == "partial-attempt"
    assert trials[stale_number].user_attrs[GENERATION_ID_ATTR] == "old-generation"
    assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [stale_number]
    assert not list(_attempts_dir(experiment).glob("*.json"))


@pytest.mark.integration
def test_renamed_phase_cannot_hide_stale_trainer_from_recovery(tmp_path: Path) -> None:
    """The attempt registry finds stale work whose phase left the config.

    Kill the orchestrator while a trainer is alive, rename the phase in the
    YAML, run again. Recovery must not walk only the *current* phase list, or
    the old trainer would stay alive and overlap the new sweep. The registry
    scan is phase-graph-independent.
    """
    trainer = write_trainer(tmp_path, "print('x=1.0')")
    storage = f"journal:///{tmp_path / 'r.journal'}"

    def _exp(phase_name: str) -> Experiment:
        return make_experiment(
            experiment="rename",
            workdir=tmp_path / "runs",
            storage=storage,
            trainer=trainer,
            name=phase_name,
            n_trials=1,
        )

    old_exp = _exp("old_phase")
    old_study, _trial_dir, stale_number, attempt_dir = fabricate_registered_attempt(
        old_exp, "old_phase", attempt_id="renamed-attempt"
    )
    stale = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        starttime = read_proc_starttime(stale.pid)
        assert starttime is not None
        write_trial_identity(
            attempt_dir,
            attempt_id="renamed-attempt",
            pid=stale.pid,
            pgid=os.getpgid(stale.pid),
            starttime=starttime,
        )

        winners = run_experiment(_exp("new_phase"))

        assert "new_phase" in winners
        assert stale.poll() is not None, "the renamed phase's trainer must be reaped"
        assert (
            old_study.get_trials(deepcopy=False)[stale_number].state == optuna.trial.TrialState.FAIL
        )
        assert not list((tmp_path / "runs" / "rename" / "attempts").glob("*.json"))
    finally:
        if stale.poll() is None:
            os.killpg(stale.pid, signal.SIGKILL)
        stale.wait(timeout=5)


@pytest.mark.integration
def test_wandb_worker_parent_death_is_recovered_after_phase_removal(
    tmp_path, monkeypatch, wandb_worker_sdk
):
    """The existing registry owns the polling worker after the trainer exits."""
    old = make_experiment(
        workdir=tmp_path / "runs", storage=f"journal:///{tmp_path / 'study.journal'}", n_trials=1
    )
    study, _trial_dir, number, attempt_dir = fabricate_registered_attempt(
        old, "p", attempt_id="remote-attempt"
    )
    started = tmp_path / "worker-started"
    wandb_worker_sdk(f"""
        import time
        from pathlib import Path
        class Api:
            def __init__(self, **kwargs):
                Path({str(started)!r}).write_text("started")
                time.sleep(60)
    """)
    parent_code = f"""
from pathlib import Path
from phasesweep.evidence.wandb import poll_wandb_summary
poll_wandb_summary(base_url="https://example.test", entity="e", project="p",
    run_id="remote-attempt", attempt_id="remote-attempt", attempt_dir=Path({str(attempt_dir)!r}),
    poll_seconds=0.01, timeout_seconds=120)
"""
    parent = subprocess.Popen([sys.executable, "-c", parent_code])
    identity = None
    try:
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            assert parent.poll() is None
            time.sleep(0.02)
        assert started.exists()
        identity = read_stale_process_identity(attempt_dir, expected_attempt_id="remote-attempt")
        parent.kill()
        parent.wait(timeout=5)
        monkeypatch.setitem(sys.modules, "wandb", None)
        removed = old.model_copy(
            update={
                "phases": [
                    Phase(name="replacement", n_trials=1, sampler=Sampler(type="random", seed=0))
                ]
            }
        )
        report = _PreflightCleanupReport()
        _preflight_active_attempts(removed, report, confirm=True)
        assert report.cleanup_confirmed
        assert report.recovered_attempt_ids == {"remote-attempt"}
        assert study.get_trials()[number].state == optuna.trial.TrialState.FAIL
        assert not list(_attempts_dir(old).glob("*.json"))
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if identity is not None:
            cleanup_stale_trial_process(identity)


def test_storage_change_cannot_hide_stale_attempt_from_recovery(tmp_path: Path) -> None:
    """A registered attempt is repaired through its *recorded* storage URL.

    The current config points at a different storage; the registry entry keeps
    the producing study reachable so its RUNNING trial is still failed.
    """
    trainer = write_trainer(tmp_path, "print('x=1.0')")

    def _exp(db_name: str) -> Experiment:
        return make_experiment(
            experiment="movedstorage",
            workdir=tmp_path / "runs",
            storage=f"journal:///{tmp_path / db_name}",
            trainer=trainer,
            n_trials=1,
        )

    old_exp = _exp("old.journal")
    old_study, _trial_dir, stale_number, attempt_dir = fabricate_registered_attempt(
        old_exp, "p", attempt_id="moved-attempt"
    )
    write_attempt_lifecycle(attempt_dir, attempt_id="moved-attempt", state="allocated")

    report = _PreflightCleanupReport()
    _preflight_active_attempts(_exp("new.journal"), report, confirm=True)

    assert old_study.get_trials(deepcopy=False)[stale_number].state == optuna.trial.TrialState.FAIL
    assert not list((tmp_path / "runs" / "movedstorage" / "attempts").glob("*.json"))
    with pytest.raises(ArtifactRootConflictError, match="different storage ledger"):
        run_experiment(_exp("new.journal"))


@pytest.mark.parametrize("failure_site", ["lifecycle", "registry"])
@pytest.mark.integration
def test_unpersistable_attempt_refuses_to_launch_its_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_site: str,
) -> None:
    """Lifecycle and registry writes are pre-launch durability requirements.

    Losing the registry makes a trainer undiscoverable after a phase rename;
    losing the allocated lifecycle marker makes a queued pre-launch crash
    indistinguishable from a torn process-identity write. Both failures must
    stop before the GPU lease and subprocess.
    """
    launched = tmp_path / "trainer_ran"
    trainer = write_trainer(
        tmp_path,
        f"""
        import pathlib
        pathlib.Path({str(launched)!r}).touch()
        print("x=0.5")
        """,
    )
    storage = f"journal:///{tmp_path / 'registry.journal'}"

    def _exp(n_trials: int) -> Experiment:
        return make_experiment(
            experiment="unregistrable",
            workdir=tmp_path / "runs",
            storage=storage,
            trainer=trainer,
            n_trials=n_trials,
        )

    attempts_dir = tmp_path / "runs" / "unregistrable" / "attempts"
    import phasesweep.engine.attempts as attempts_mod
    import phasesweep.engine.phase as phase_mod

    real_atomic_write_text = attempts_mod.private_atomic_write_text
    real_write_attempt_lifecycle = phase_mod.write_attempt_lifecycle
    if failure_site == "registry":

        def refuse_registry_writes(path: Path, text: str) -> None:
            if path.parent == attempts_dir:
                raise OSError(errno.EACCES, "injected registry write failure")
            real_atomic_write_text(path, text)

        monkeypatch.setattr(attempts_mod, "private_atomic_write_text", refuse_registry_writes)
    else:

        def refuse_lifecycle_write(*_args: object, **_kwargs: object) -> None:
            raise OSError(errno.EACCES, "injected lifecycle write failure")

        monkeypatch.setattr(phase_mod, "write_attempt_lifecycle", refuse_lifecycle_write)
    with pytest.raises(ActiveAttemptPersistenceError) as excinfo:
        run_experiment(_exp(2))

    message = str(excinfo.value)
    if failure_site == "registry":
        assert str(attempts_dir) in message
    else:
        assert "allocated lifecycle marker" in message
    assert "No trainer was started" in message
    # Nothing was launched: no marker, and no durable process identity.
    assert not launched.exists()
    phase_dir = tmp_path / "runs" / "unregistrable" / "p"
    assert not list(phase_dir.glob(f"attempts/*/{PROCESS_IDENTITY_FILE}"))

    # The failure is a visible, valid terminal row - not an invisible RUNNING one.
    study = optuna.load_study(
        study_name=study_name(_exp(1)), storage=engine_ledger._resolve_storage(storage)
    )
    (trial,) = study.get_trials(deepcopy=False)
    assert trial.state == optuna.trial.TrialState.FAIL
    assert trial.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "fatal"
    assert message in trial.user_attrs[TRIAL_OUTCOME_ATTR]["cause"]
    assert trial.user_attrs[TRIAL_OUTCOME_ATTR][TRIAL_OUTCOME_ABORT_KEY]["policy"] == (
        "active_attempt_persistence"
    )

    # Restoring writes does not erase the abort; a higher target explicitly recovers it.
    monkeypatch.setattr(attempts_mod, "private_atomic_write_text", real_atomic_write_text)
    monkeypatch.setattr(phase_mod, "write_attempt_lifecycle", real_write_attempt_lifecycle)
    with pytest.raises(PhaseAbortRefusedError, match="previously aborted") as refused:
        run_experiment(_exp(2))
    assert "phases[p].n_trials above 2" in cli_refusal_text(refused.value)
    assert not launched.exists()

    winners = run_experiment(_exp(3))

    assert winners["p"].metric == pytest.approx(0.5)
    assert launched.exists()
    assert not list(attempts_dir.glob("*.json"))
